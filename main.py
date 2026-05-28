"""
RAG系统主程序

Self-RAG 流程：

    用户问题
       ↓
   [SHOULD-RETRIEVE]
       │
       ├─ 不检索 → 直接生成
       │
       └─ 检索 ↓
              ↓
       [ROUTE & REWRITE]
              ↓
       [RETRIEVE 第1次]
              ↓
       [ISREL 相关性评估]
              │
              ├─ 相关 → 继续
              │
              └─ 不相关 → 用 rewrite_query 重检索（最多1次）
              ↓
       [GENERATE] 按 route_type 选择模板
              │
              ├─ list   → 直接返回
              ├─ stream → 流式返回
              └─ 其他 ↓
                      ↓
                  [ISSUP 支撑性评估]
                      │
                      ├─ 通过 → 返回
                      └─ 不通过(≥阈值) → [STRICT REGEN] route-aware 重生成
"""

import os
import sys
import logging
from pathlib import Path
from typing import List

sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
from config import DEFAULT_CONFIG, RAGConfig
from rag_modules import (
    DataPreparationModule,
    IndexConstructionModule,
    RetrievalOptimizationModule,
    GenerationIntegrationModule,
    SelfReflectionModule,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class RecipeRAGSystem:
    """食谱RAG系统主类"""

    # ==========================================================================
    # Self-RAG 调参常量
    # ==========================================================================
    MAX_RETRIEVAL_RETRIES = 1
    SUPPORT_FAILURE_THRESHOLD = 2  # 设为 999 可临时关闭支撑性重生成

    # ==========================================================================
    # 元数据过滤同义词
    # ==========================================================================
    # ★ 模式 + 数字星 + 中文星 → difficulty
    STAR_TO_DIFFICULTY = {
        "★★★★★": "非常困难", "五星": "非常困难", "5星": "非常困难",
        "★★★★":  "困难",     "四星": "困难",     "4星": "困难",
        "★★★":   "中等",     "三星": "中等",     "3星": "中等",
        "★★":    "简单",     "二星": "简单",     "2星": "简单", "两星": "简单",
        "★":     "非常简单", "一星": "非常简单", "1星": "非常简单",
    }

    # 分类同义词（避免歧义短词如单"汤"、"鱼"）
    CATEGORY_SYNONYMS = {
        "荤菜": ["荤菜", "肉菜", "肉类菜"],
        "素菜": ["素菜", "蔬菜", "青菜", "素食"],
        "汤品": ["汤品", "汤类", "汤菜"],
        "甜品": ["甜品", "甜点", "点心", "甜食"],
        "早餐": ["早餐", "早饭", "早点"],
        "主食": ["主食", "面食"],
        "水产": ["水产", "海鲜"],
        "调料": ["调料", "酱料", "调味料"],
        "饮品": ["饮品", "饮料", "茶饮"],
    }

    def __init__(self, config: RAGConfig = None):
        self.config = config or DEFAULT_CONFIG
        self.data_module = None
        self.index_module = None
        self.retrieval_module = None
        self.generation_module = None
        self.self_reflection = None

        if not Path(self.config.data_path).exists():
            raise FileNotFoundError(f"数据路径不存在: {self.config.data_path}")
        if not os.getenv("DEEPSEEK_API_KEY"):
            raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")

    # ==========================================================================
    # 初始化
    # ==========================================================================
    def initialize_system(self):
        print("🚀 正在初始化RAG系统...")
        self.data_module = DataPreparationModule(self.config.data_path)
        self.index_module = IndexConstructionModule(
            model_name=self.config.embedding_model,
            index_save_path=self.config.index_save_path,
        )
        self.generation_module = GenerationIntegrationModule(
            model_name=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        self.self_reflection = SelfReflectionModule(self.generation_module.llm)
        print("✅ 系统初始化完成！")

    def build_knowledge_base(self):
        print("\n正在构建知识库...")
        vectorstore = self.index_module.load_index()

        if vectorstore is not None:
            print("✅ 成功加载已保存的向量索引！")
            self.data_module.load_documents()
            chunks = self.data_module.chunk_documents()
        else:
            print("未找到已保存的索引，开始构建新索引...")
            self.data_module.load_documents()
            chunks = self.data_module.chunk_documents()
            vectorstore = self.index_module.build_vector_index(chunks)
            self.index_module.save_index()

        self.retrieval_module = RetrievalOptimizationModule(vectorstore, chunks)

        stats = self.data_module.get_statistics()
        print(f"\n📊 知识库统计:")
        print(f"   文档总数: {stats['total_documents']}")
        print(f"   文本块数: {stats['total_chunks']}")
        print(f"   菜品分类: {list(stats['categories'].keys())}")
        print(f"   难度分布: {stats['difficulties']}")
        print("✅ 知识库构建完成！")

    # ==========================================================================
    # 主入口：Self-RAG 问答
    # ==========================================================================
    def ask_question(self, question: str, stream: bool = False):
        if not all([self.retrieval_module, self.generation_module, self.self_reflection]):
            raise ValueError("请先构建知识库")

        print(f"\n❓ 用户问题: {question}")

        # [1] SHOULD-RETRIEVE
        print("🤔 [SHOULD-RETRIEVE]")
        if not self.self_reflection.should_retrieve(question):
            print("📝 无需检索，直接生成")
            if stream:
                return {
                    "answer": self.generation_module.generate_basic_answer_stream(question, []),
                    "contexts": [],
                }
            return {
                "answer": self.generation_module.generate_without_retrieval(question),
                "contexts": [],
            }

        # [2] ROUTE & REWRITE
        route_type = self.generation_module.query_router(question)
        print(f"🎯 查询类型: {route_type}")

        if route_type == "list":
            search_query = question
            print("📝 列表查询保持原样")
        else:
            print("🤖 智能分析查询...")
            search_query = self.generation_module.query_rewrite(question)

        # [3] RETRIEVE + [4] ISREL
        parent_docs = self._retrieve_with_relevance_check(
            original_query=question,
            search_query=search_query,
        )

        if not parent_docs:
            return {
                "answer": "抱歉，没有找到相关的食谱信息。请尝试其他菜品名称或关键词。",
                "contexts": [],
            }

        contexts = [d.page_content for d in parent_docs]

        # [5] GENERATE
        if route_type == "list":
            print("📋 生成菜品列表...")
            answer = self.generation_module.generate_list_answer(question, parent_docs)
            return {"answer": answer, "contexts": contexts}

        if stream:
            print(f"✍️ 生成回答 (route={route_type}, stream=True)...")
            if route_type == "detail":
                gen = self.generation_module.generate_step_by_step_answer_stream(question, parent_docs)
            else:
                gen = self.generation_module.generate_basic_answer_stream(question, parent_docs)
            return {"answer": gen, "contexts": contexts}

        print(f"✍️ 生成回答 (route={route_type})...")
        if route_type == "detail":
            answer = self.generation_module.generate_step_by_step_answer(question, parent_docs)
        else:
            answer = self.generation_module.generate_basic_answer(question, parent_docs)

        # [6] ISSUP → STRICT REGEN
        answer = self._support_check_and_regen(
            question=question,
            answer=answer,
            parent_docs=parent_docs,
            route_type=route_type,
        )

        return {"answer": answer, "contexts": contexts}

    # ==========================================================================
    # Self-RAG 子流程
    # ==========================================================================
    def _retrieve_with_relevance_check(self, original_query, search_query):
        filters = self._extract_filters_from_query(original_query)

        print("🔍 [RETRIEVE] 初次检索...")
        chunks = self._do_retrieve(search_query, filters)
        self._print_chunks_info(chunks)

        if not chunks:
            return []

        parent_docs = self.data_module.get_parent_documents(chunks)

        print("📊 [ISREL] 相关性评估...")
        relevance = self.self_reflection.assess_relevance(original_query, parent_docs)

        if relevance["is_relevant"]:
            print("✅ 文档相关")
            return parent_docs

        print(f"⚠️ 相关性不足: {relevance.get('reason', '')}")

        new_query = (relevance.get("rewrite_query") or "").strip()
        if not new_query or new_query == search_query:
            print("⏭️ 无可用的重写查询，沿用现有结果")
            return parent_docs

        for retry_idx in range(self.MAX_RETRIEVAL_RETRIES):
            print(f"🔄 [RETRIEVE 重试 {retry_idx+1}] 使用重写查询: '{new_query}'")
            retry_chunks = self._do_retrieve(new_query, filters)
            self._print_chunks_info(retry_chunks)

            if retry_chunks:
                retry_parents = self.data_module.get_parent_documents(retry_chunks)
                print("✅ 使用重检索结果")
                return retry_parents

        print("⚠️ 重检索结果为空，回退到首次结果")
        return parent_docs

    def _do_retrieve(self, query: str, filters: dict):
        if filters:
            print(f"   应用过滤条件: {filters}")
            return self.retrieval_module.metadata_filtered_search(
                query, filters, top_k=self.config.top_k
            )
        return self.retrieval_module.hybrid_search(query, top_k=self.config.top_k)

    def _support_check_and_regen(self, question, answer, parent_docs, route_type):
        print("🔍 [ISSUP] 支撑性检查...")
        support_result = self.self_reflection.assess_support(question, answer, parent_docs)
        unsupported_count = len(support_result.get("unsupported_claims", []))

        if support_result["is_supported"]:
            print("✅ 支撑性检查通过")
            return answer

        if unsupported_count < self.SUPPORT_FAILURE_THRESHOLD:
            print(
                f"⚠️ 发现 {unsupported_count} 条疑似无支撑声明，"
                f"未达阈值 {self.SUPPORT_FAILURE_THRESHOLD}，保留原回答"
            )
            return answer

        print(
            f"⚠️ 发现 {unsupported_count} 条无支撑声明: {support_result['unsupported_claims']}\n"
            f"🔄 [STRICT REGEN] route-aware 强约束模式重生成 (route={route_type})..."
        )
        return self.generation_module.generate_with_strict_grounding(
            question, parent_docs, route_type=route_type
        )

    # ==========================================================================
    # 辅助方法
    # ==========================================================================
    def _extract_filters_from_query(self, query: str) -> dict:
        """从用户问题中提取元数据过滤条件（带同义词扩展）

        修复点：
        - 难度：识别 ★ 符号 + 数字星 + 中文星 + 原始标签
        - 分类：识别"肉菜"/"蔬菜"/"海鲜"等口语化说法
        """
        filters = {}

        # ── 难度过滤 ─────────────────────────────────────────────────────
        difficulty_patterns = []
        for pattern, standard_diff in self.STAR_TO_DIFFICULTY.items():
            difficulty_patterns.append((pattern, standard_diff))
        for diff in DataPreparationModule.get_supported_difficulties():
            difficulty_patterns.append((diff, diff))

        # 按 pattern 长度降序，避免短模式抢先（"★" 抢在 "★★★★" 前面）
        for pattern, standard_diff in sorted(difficulty_patterns, key=lambda x: -len(x[0])):
            if pattern in query:
                filters["difficulty"] = standard_diff
                break

        # ── 分类过滤 ─────────────────────────────────────────────────────
        for category, synonyms in self.CATEGORY_SYNONYMS.items():
            if any(syn in query for syn in synonyms):
                filters["category"] = category
                break

        return filters

    def _print_chunks_info(self, chunks: list):
        if not chunks:
            print("   未找到相关文档块")
            return
        chunk_info = []
        for chunk in chunks:
            dish_name = chunk.metadata.get("dish_name", "未知菜品")
            content_preview = chunk.page_content[:100].strip()
            if content_preview.startswith("#"):
                title_end = content_preview.find("\n") if "\n" in content_preview else len(content_preview)
                section_title = content_preview[:title_end].replace("#", "").strip()
                chunk_info.append(f"{dish_name}({section_title})")
            else:
                chunk_info.append(f"{dish_name}(内容片段)")
        print(f"   找到 {len(chunks)} 个相关文档块: {', '.join(chunk_info)}")

    # ==========================================================================
    # 兼容性辅助接口
    # ==========================================================================
    def search_by_category(self, category: str, query: str = "") -> List[str]:
        if not self.retrieval_module:
            raise ValueError("请先构建知识库")
        search_query = query if query else category
        filters = {"category": category}
        docs = self.retrieval_module.metadata_filtered_search(search_query, filters, top_k=10)
        dish_names = []
        for doc in docs:
            dish_name = doc.metadata.get("dish_name", "未知菜品")
            if dish_name not in dish_names:
                dish_names.append(dish_name)
        return dish_names

    def get_ingredients_list(self, dish_name: str) -> str:
        if not all([self.retrieval_module, self.generation_module]):
            raise ValueError("请先构建知识库")
        docs = self.retrieval_module.hybrid_search(dish_name, top_k=3)
        return self.generation_module.generate_basic_answer(
            f"{dish_name}需要什么食材？", docs
        )

    # ==========================================================================
    # 交互式
    # ==========================================================================
    def run_interactive(self):
        print("=" * 60)
        print("🍽️  尝尝咸淡RAG系统 - 交互式问答  🍽️")
        print("=" * 60)
        self.initialize_system()
        self.build_knowledge_base()

        print("\n交互式问答 (输入'退出'结束):")
        while True:
            try:
                user_input = input("\n您的问题: ").strip()
                if user_input.lower() in ["退出", "quit", "exit", ""]:
                    break

                stream_choice = input("是否使用流式输出? (y/n, 默认y): ").strip().lower()
                use_stream = stream_choice != "n"

                print("\n回答:")
                result = self.ask_question(user_input, stream=use_stream)
                if use_stream:
                    for chunk in result["answer"]:
                        print(chunk, end="", flush=True)
                    print("\n")
                else:
                    print(f"{result['answer']}\n")
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"处理问题时出错: {e}")

        print("\n感谢使用尝尝咸淡RAG系统！")


def main():
    try:
        rag_system = RecipeRAGSystem()
        rag_system.run_interactive()
    except Exception as e:
        logger.error(f"系统运行出错: {e}")
        print(f"系统错误: {e}")


if __name__ == "__main__":
    main()