"""
生成集成模块
"""

import os
import re
import logging
from typing import List

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


class GenerationIntegrationModule:
    """生成集成模块 - 负责 LLM 集成和回答生成"""

    # ==========================================================================
    # 路由规则快速路径
    # ==========================================================================
    # 命中即判定为 general（短答场景，避免 detail 模板的冗长结构）
    GENERAL_PATTERNS = (
        "为什么", "为啥", "为何",
        "有什么技巧", "有哪些技巧", "什么技巧",
        "有什么诀窍", "什么诀窍",
        "什么窍门", "有什么窍门",
        "原理是", "什么原理",
    )

    # 命中即判定为 list（避免 LLM 误判推荐为 detail）
    LIST_PATTERNS = (
        "推荐几", "推荐一", "推荐个", "推荐一些",
        "介绍几", "介绍一些",
        "列出", "列举",
    )

    # 命中即判定为 general（事实查询，需要简短直接的回答）
    FACTUAL_REGEX = re.compile(r"(是多少|是什么|是几|用量|多少克|多少毫升|多少分钟)")

    def __init__(self, model_name: str = "deepseek-chat",
                 temperature: float = 0.1, max_tokens: int = 2048):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.llm = None
        self.setup_llm()

    def setup_llm(self):
        logger.info(f"正在初始化 LLM: {self.model_name}")
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")
        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            api_key=api_key,
            base_url="https://api.deepseek.com",
        )
        logger.info("LLM 初始化完成")

    # ==========================================================================
    # 普通生成
    # ==========================================================================
    def generate_basic_answer(self, query: str, context_docs: List[Document]) -> str:
        """生成基础回答 —— 直接、简洁、不堆结构"""
        context = self._build_context(context_docs)

        prompt = ChatPromptTemplate.from_template("""你是一位专业的烹饪助手。请根据食谱信息精准回答用户的问题。

【回答要求】
1. **直接回答用户问题**，不要扩展、不要离题、不要堆砌无关结构
2. **简洁优先**：
   - 事实查询（如"难度是多少"、"用量是多少"）→ 1-2 句直接答出
   - 原理/为什么类 → 用 1-3 句概括核心原因，不要分小标题
   - 技巧/窍门类 → 直接列要点，不需要分章节
3. 如果食谱中包含 ★ 符号，那就是难度（★越多越难）
4. 信息不足时，明确说明缺失部分，不要编造
5. 引用食谱信息时使用 [食谱1]、[食谱2] 标注来源

用户问题: {question}

相关食谱信息:
{context}

回答（保持简洁，直击问题）:""")

        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain.invoke(query)

    def generate_step_by_step_answer(self, query: str, context_docs: List[Document]) -> str:
        """生成分步骤回答（detail 路由专用）"""
        context = self._build_context(context_docs)

        prompt = ChatPromptTemplate.from_template("""你是一位专业的烹饪导师。请根据食谱信息为用户提供详细的分步骤指导。

请按以下结构组织回答（根据实际内容灵活调整，可省略未提及的章节）：

## 🥘 菜品介绍
[简要介绍菜品特点和难度]

## 🛒 所需食材
[列出主要食材和用量]

## 👨‍🍳 制作步骤
[详细的分步骤说明]

## 💡 制作技巧
[仅在食谱明确提到技巧时写]

注意：
- 不要强行填充无关内容
- 引用食谱时使用 [食谱1]、[食谱2] 标注

用户问题: {question}

相关食谱信息:
{context}

回答:""")

        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain.invoke(query)

    def generate_list_answer(self, query: str, context_docs: List[Document]) -> str:
        """生成列表式回答 - 适用于推荐类查询"""
        if not context_docs:
            return "抱歉，没有找到相关的菜品信息。"

        dish_names = []
        for doc in context_docs:
            dish_name = doc.metadata.get("dish_name", "未知菜品")
            if dish_name not in dish_names:
                dish_names.append(dish_name)

        if len(dish_names) == 1:
            return f"为您推荐：{dish_names[0]}"
        elif len(dish_names) <= 3:
            return "为您推荐以下菜品：\n" + "\n".join(
                f"{i+1}. {name}" for i, name in enumerate(dish_names)
            )
        else:
            head = "\n".join(f"{i+1}. {name}" for i, name in enumerate(dish_names[:3]))
            return (
                f"为您推荐以下菜品：\n{head}\n\n"
                f"还有其他 {len(dish_names)-3} 道菜品可供选择。"
            )

    # ==========================================================================
    # 流式生成
    # ==========================================================================
    def generate_basic_answer_stream(self, query: str, context_docs: List[Document]):
        context = self._build_context(context_docs)
        prompt = ChatPromptTemplate.from_template("""你是一位专业的烹饪助手。请根据食谱信息精准回答用户的问题。

【回答要求】
1. 直接回答，简洁优先，不堆砌无关结构
2. 事实查询直接给答案，原理/技巧类给核心要点
3. 食谱中的 ★ 符号代表难度（★越多越难）
4. 引用食谱时使用 [食谱1]、[食谱2] 标注

用户问题: {question}

相关食谱信息:
{context}

回答:""")
        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        for chunk in chain.stream(query):
            yield chunk

    def generate_step_by_step_answer_stream(self, query: str, context_docs: List[Document]):
        context = self._build_context(context_docs)
        prompt = ChatPromptTemplate.from_template("""你是一位专业的烹饪导师。请根据食谱信息为用户提供详细的分步骤指导。

按以下结构组织（可灵活调整）：

## 🥘 菜品介绍
## 🛒 所需食材
## 👨‍🍳 制作步骤
## 💡 制作技巧

引用食谱时使用 [食谱1]、[食谱2] 标注。

用户问题: {question}

相关食谱信息:
{context}

回答:""")
        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        for chunk in chain.stream(query):
            yield chunk

    # ==========================================================================
    # 强约束生成（route-aware）
    # ==========================================================================
    def generate_with_strict_grounding(
        self,
        query: str,
        context_docs: List[Document],
        route_type: str = "general",
    ) -> str:
        """强约束生成 - 按 route 选择对应的严格 prompt"""
        if route_type == "list":
            return self.generate_list_answer(query, context_docs)
        elif route_type == "detail":
            return self._strict_step_by_step(query, context_docs)
        else:
            return self._strict_basic(query, context_docs)

    def _strict_basic(self, query: str, context_docs: List[Document]) -> str:
        context = self._build_context(context_docs)
        prompt = ChatPromptTemplate.from_template("""你是一位严谨的烹饪助手。请**仅根据**以下食谱信息回答用户的问题。

【严格约束】
1. **不得编造**食谱中未提到的食材、用量、步骤、时间
2. **具体数字**（用量、温度、时间）必须与食谱原文完全一致
3. 食谱中包含 ★ 符号即代表难度（★越多越难）
4. 如果食谱信息不足以回答，明确说明"食谱中未提及"，不要猜测
5. **保持简洁**：直接回答问题，不要扩展不相关内容
6. 引用食谱信息时使用 [食谱1]、[食谱2] 标注来源

用户问题: {question}

食谱信息:
{context}

回答:""")
        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain.invoke(query)

    def _strict_step_by_step(self, query: str, context_docs: List[Document]) -> str:
        context = self._build_context(context_docs)
        prompt = ChatPromptTemplate.from_template("""你是一位严谨的烹饪导师。请**仅根据**以下食谱信息，按结构化模板提供指导。

【严格约束】
1. **不得编造**食谱中未提到的食材、用量、步骤、时间
2. **具体数字**（用量、温度、时间）必须与食谱原文完全一致
3. 若某部分食谱未提及，保留章节标题但写"食谱中未提及"，不要虚构
4. 引用食谱信息时使用 [食谱1]、[食谱2] 标注

【输出结构】（可省略食谱未提及的章节）

## 🥘 菜品介绍
## 🛒 所需食材
## 👨‍🍳 制作步骤
## 💡 制作技巧

用户问题: {question}

食谱信息:
{context}

回答:""")
        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain.invoke(query)

    # ==========================================================================
    # 路由与重写
    # ==========================================================================
    def query_router(self, query: str) -> str:
        """查询路由 —— 规则优先 + LLM 兜底

        规则优先路径处理几个明确的失败模式：
        - "为什么/为啥/为何/原理" → general（避免被 detail 模板包裹）
        - "技巧/诀窍/窍门" → general（避免被 detail 模板包裹）
        - 事实查询（"是多少/用量"等）→ general（避免拖长答案）
        - "推荐几个/列出/介绍一些" → list

        其余情况交给 LLM 判断。
        """
        # ── 规则路径 ───────────────────────────────────────────────────────
        for pattern in self.GENERAL_PATTERNS:
            if pattern in query:
                logger.info(f"路由规则命中(general): '{pattern}'")
                return "general"

        if self.FACTUAL_REGEX.search(query):
            logger.info(f"路由规则命中(general,factual): {self.FACTUAL_REGEX.search(query).group()}")
            return "general"

        for pattern in self.LIST_PATTERNS:
            if pattern in query:
                logger.info(f"路由规则命中(list): '{pattern}'")
                return "list"

        # ── LLM 兜底 ───────────────────────────────────────────────────────
        prompt = ChatPromptTemplate.from_template("""根据用户的问题，将其分类为以下三种类型之一：

1. 'list' - 用户想要获取菜品列表或推荐，只需要菜名
   例如：推荐几个素菜、有什么川菜、给我3个简单的菜

2. 'detail' - 用户想要某个具体菜品的完整制作步骤
   例如：宫保鸡丁怎么做、详细的制作步骤、需要哪些食材
   注意：只有完整制作流程才用 detail，单纯问技巧/原理/为什么用 general

3. 'general' - 一般性问题、事实查询、原理解释
   例如：什么是川菜、X是多少、为什么要先腌制

请只返回分类结果：list、detail 或 general

用户问题: {query}

分类结果:""")
        chain = (
            {"query": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        result = chain.invoke(query).strip().lower()
        if result not in ("list", "detail", "general"):
            result = "general"
        logger.info(f"路由LLM判定: {result}")
        return result

    def query_rewrite(self, query: str) -> str:
        """智能查询重写"""
        prompt = PromptTemplate(
            template="""你是一个智能查询分析助手。请分析用户的查询，判断是否需要重写以提高食谱搜索效果。

原始查询: {query}

分析规则：
1. **具体明确的查询**（直接返回原查询）：
   - 包含具体菜品名称：如"宫保鸡丁怎么做"、"红烧肉的制作方法"
   - 明确的制作询问：如"蛋炒饭需要什么食材"、"糖醋排骨的步骤"
   - 具体的烹饪技巧：如"如何炒菜不粘锅"

2. **模糊不清的查询**（需要重写）：
   - 过于宽泛：如"做菜"、"有什么好吃的"
   - 缺乏具体信息：如"川菜"、"素菜"
   - 口语化表达：如"想吃点什么"

重写原则：
- 保持原意不变
- 增加相关烹饪术语
- 保持简洁

示例：
- "做菜" → "简单易做的家常菜谱"
- "推荐个菜" → "简单家常菜推荐"
- "宫保鸡丁怎么做" → "宫保鸡丁怎么做"（保持原查询）

请输出最终查询（如果不需要重写就返回原查询）:""",
            input_variables=["query"],
        )
        chain = (
            {"query": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        response = chain.invoke(query).strip()

        if response != query:
            logger.info(f"查询已重写: '{query}' → '{response}'")
        else:
            logger.info(f"查询无需重写: '{query}'")
        return response

    # ==========================================================================
    # 兜底
    # ==========================================================================
    def generate_without_retrieval(self, query: str) -> str:
        prompt = ChatPromptTemplate.from_template("""你是一位专业的烹饪助手。请根据你的烹饪知识回答用户的问题。
如果问题涉及具体菜品的做法、食材用量等细节，请建议用户提供更具体的问题。

用户问题: {question}

回答:""")
        chain = (
            {"question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain.invoke(query)

    # ==========================================================================
    # 工具方法
    # ==========================================================================
    def _build_context(self, docs: List[Document], max_length: int = 2000) -> str:
        if not docs:
            return "暂无相关食谱信息。"

        context_parts = []
        current_length = 0
        for i, doc in enumerate(docs, 1):
            metadata_info = f"[食谱{i}]"
            if "dish_name" in doc.metadata:
                metadata_info += f" {doc.metadata['dish_name']}"
            if "category" in doc.metadata:
                metadata_info += f" | 分类: {doc.metadata['category']}"
            if "difficulty" in doc.metadata:
                metadata_info += f" | 难度: {doc.metadata['difficulty']}"

            doc_text = f"{metadata_info}\n{doc.page_content}\n"
            if current_length + len(doc_text) > max_length:
                break
            context_parts.append(doc_text)
            current_length += len(doc_text)

        return "\n" + "=" * 50 + "\n".join(context_parts)