"""
Self-RAG 自反思模块

实现三个反思节点：
1. should_retrieve  - 检索决策（规则优先，绝大多数情况都需要检索）
2. assess_relevance - 相关性评估（驱动重检索）
3. assess_support   - 支撑性评估（驱动 route-aware 重生成）

对食谱场景的两点关键适配：
- 父文档 ~700 字，直接整篇喂给 judge，不再做 200/500 字截断
- 默认 fallback 都倾向"接受现有结果"，避免 JSON 抖动触发无意义重试
"""

import json
import logging
from typing import List, Dict, Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


class SelfReflectionModule:
    """Self-RAG 自反思模块"""

    # 不需要检索的明显模式（规则快速路径，避免每次 should_retrieve 都跑一次 LLM）
    SKIP_RETRIEVAL_PATTERNS = (
        "你好", "您好", "hi", "hello", "再见", "拜拜",
        "谢谢", "你是谁", "你能做什么", "你叫什么",
    )

    def __init__(self, llm):
        """
        Args:
            llm: LangChain ChatOpenAI 实例（复用 GenerationIntegrationModule 的 llm）
        """
        self.llm = llm

    # ==========================================================================
    # 1. 检索决策
    # ==========================================================================
    def should_retrieve(self, query: str) -> bool:
        """
        判断是否需要检索知识库。

        策略：规则优先 + 默认检索。
        - 命中明显的寒暄/元问题模式 → 不检索
        - 其余一律检索（食谱 RAG 场景下检索决策几乎恒为 True，
          没必要每次都付一次 LLM 调用）

        Args:
            query: 用户查询

        Returns:
            是否需要检索
        """
        q_lower = query.strip().lower()

        for pattern in self.SKIP_RETRIEVAL_PATTERNS:
            if pattern in q_lower:
                logger.info(f"检索决策: '{query}' → 无需检索（规则命中: '{pattern}'）")
                return False

        logger.info(f"检索决策: '{query}' → 需要检索（默认）")
        return True

    # ==========================================================================
    # 2. 相关性评估
    # ==========================================================================
    def assess_relevance(
        self, query: str, documents: List[Document]
    ) -> Dict[str, Any]:
        """
        相关性评估：检索到的文档是否能帮助回答查询。

        关键点：
        - 接收的应为 **父文档**（完整菜谱），而非子块
        - 直接给 judge 看完整内容（700 字级别，能放下）
        - 不相关时给出 rewrite_query，供 main 流程驱动重检索

        Args:
            query: 用户查询
            documents: 检索到的文档列表（建议传父文档）

        Returns:
            {"is_relevant": bool, "reason": str, "rewrite_query": str}
        """
        if not documents:
            return {
                "is_relevant": False,
                "reason": "未检索到任何文档",
                "rewrite_query": query,
            }

        # 父文档完整内容（不再截断）
        doc_blocks = []
        for i, doc in enumerate(documents[:5], 1):
            dish_name = doc.metadata.get("dish_name", "未知菜品")
            category = doc.metadata.get("category", "")
            content = doc.page_content.strip()
            header = f"[文档{i}] 菜品: {dish_name}"
            if category:
                header += f" | 分类: {category}"
            doc_blocks.append(f"{header}\n{content}")

        docs_text = "\n\n---\n\n".join(doc_blocks)

        prompt = ChatPromptTemplate.from_template(
            "你是检索质量评估员。判断检索到的食谱文档是否能帮助回答用户问题。\n"
            "\n"
            "宽松原则：只要任何一篇文档与用户问题在主题上相关（涉及问题中的菜品、食材、"
            "分类、技巧等），就视为相关。仅当所有文档都明显跑题时才判定不相关。\n"
            "\n"
            "判断示例：\n"
            "- 问'宫保鸡丁怎么做'，文档是宫保鸡丁菜谱 → 相关\n"
            "- 问'有哪些素菜'，文档包含多道素菜 → 相关\n"
            "- 问'糖醋排骨步骤'，文档全是甜品 → 不相关，可改写为'糖醋排骨 红烧排骨'\n"
            "- 问'佛跳墙怎么做'，文档全是普通家常菜 → 不相关，可改写为'高档炖菜 海鲜炖菜'\n"
            "\n"
            "用户问题: {query}\n"
            "\n"
            "检索到的文档:\n"
            "{documents}\n"
            "\n"
            "请严格按以下 JSON 格式回答（不要包含 markdown 代码块标记，不要有任何额外文字）:\n"
            '{{"is_relevant": true 或 false, "reason": "简短理由", '
            '"rewrite_query": "若不相关则给出改进后的查询；相关则为空字符串"}}'
        )

        chain = (
            {"query": RunnablePassthrough(), "documents": lambda _: docs_text}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        result = chain.invoke(query)
        # fallback 改为 is_relevant=True：解析失败时倾向于沿用现有结果，
        # 避免一次 JSON 抖动就触发无意义重检索
        parsed = self._parse_json(
            result,
            {
                "is_relevant": True,
                "reason": "JSON 解析失败，沿用现有检索结果",
                "rewrite_query": "",
            },
        )

        logger.info(
            f"相关性评估: is_relevant={parsed['is_relevant']}, "
            f"reason={parsed.get('reason', '')}"
        )
        return parsed

    # ==========================================================================
    # 3. 支撑性评估
    # ==========================================================================
    def assess_support(
        self, query: str, answer: str, documents: List[Document]
    ) -> Dict[str, Any]:
        """
        支撑性评估：回答中的事实声明是否都能从文档中找到依据。

        关键改动：
        - 喂完整父文档（不再 500 字截断），避免 judge 看不到证据却下判决
        - 加 few-shot 区分"合理归纳"和"编造细节"，降低误判率
        - fallback 默认 is_supported=True，避免解析失败误触发重生成

        Args:
            query: 用户查询
            answer: 生成的回答
            documents: 源文档列表（应为父文档）

        Returns:
            {"is_supported": bool, "unsupported_claims": list[str]}
        """
        # 完整父文档
        doc_blocks = []
        for i, doc in enumerate(documents[:5], 1):
            dish_name = doc.metadata.get("dish_name", "未知菜品")
            doc_blocks.append(f"[食谱{i}] {dish_name}:\n{doc.page_content}")
        docs_text = "\n\n---\n\n".join(doc_blocks)

        prompt = ChatPromptTemplate.from_template(
            "你是事实核查员。判断回答中的事实性声明是否都能从源文档中找到依据。\n"
            "\n"
            "【核查规则】\n"
            "1. 具体数字（用量/温度/时间）必须与源文档完全一致，否则视为无支撑\n"
            "2. 食材名称必须出现在源文档中，编造的食材视为无支撑\n"
            "3. 核心步骤必须有依据，但合理的措辞改写不算无支撑\n"
            "4. 以下情况视为有支撑（不要误报）：\n"
            "   - 合理归纳总结（如'这道菜适合新手'对应文档中的低难度标记）\n"
            "   - 对步骤的精简整理（不改变事实）\n"
            "   - 通用烹饪常识补充（如'切丝要均匀'）\n"
            "   - 格式化语言/过渡句（如'下面介绍做法'）\n"
            "\n"
            "【判断示例】\n"
            "- 文档'盐3g'，回答'盐3g' → 有支撑\n"
            "- 文档'盐3g'，回答'盐5g' → 无支撑（数字不一致）\n"
            "- 文档标★★，回答'这道菜简单易做' → 有支撑（合理归纳）\n"
            "- 文档没提到孜然，回答'撒孜然' → 无支撑（编造食材）\n"
            "- 文档'炒2分钟'，回答'翻炒至断生' → 有支撑（合理改写）\n"
            "\n"
            "用户问题: {query}\n"
            "\n"
            "源文档:\n"
            "{documents}\n"
            "\n"
            "生成的回答:\n"
            "{answer}\n"
            "\n"
            "请严格按以下 JSON 格式回答（不要包含 markdown 代码块标记）:\n"
            '{{"is_supported": true 或 false, '
            '"unsupported_claims": ["无支撑的具体声明1", "..."]}}'
        )

        chain = (
            {
                "query": RunnablePassthrough(),
                "documents": lambda _: docs_text,
                "answer": lambda _: answer,
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )

        result = chain.invoke(query)
        parsed = self._parse_json(
            result,
            {"is_supported": True, "unsupported_claims": []},
        )

        # 规范化字段
        if not isinstance(parsed.get("unsupported_claims"), list):
            parsed["unsupported_claims"] = []

        unsupported_count = len(parsed["unsupported_claims"])
        if not parsed["is_supported"] and unsupported_count > 0:
            logger.warning(
                f"支撑性评估: 发现 {unsupported_count} 条无支撑声明: "
                f"{parsed['unsupported_claims']}"
            )
        else:
            logger.info("支撑性评估: 通过")

        return parsed

    # ==========================================================================
    # 工具方法
    # ==========================================================================
    @staticmethod
    def _parse_json(text: str, fallback: dict) -> dict:
        """
        鲁棒的 JSON 解析。

        处理三类常见输出：
        1. 直接合法 JSON
        2. 包裹在 ```json ... ``` 中
        3. 前后有解释文字、中间夹着 JSON
        """
        text = text.strip()

        # 去除 markdown 代码块标记
        if text.startswith("```"):
            lines = [l for l in text.split("\n") if not l.strip().startswith("```")]
            text = "\n".join(lines).strip()

        # 直接尝试
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 提取首个 {...}
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass

        logger.warning(f"JSON 解析失败，使用 fallback。原始输出: {text[:200]}")
        return fallback