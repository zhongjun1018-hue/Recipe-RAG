"""
检索优化模块
"""

import logging
from typing import List, Dict, Any

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class RetrievalOptimizationModule:
    """检索优化模块 - 负责混合检索和过滤"""
    
    def __init__(self, vectorstore: FAISS, chunks: List[Document]):
        """
        初始化检索优化模块
        
        Args:
            vectorstore: FAISS向量存储
            chunks: 文档块列表，用于BM25检索
        """
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.setup_retrievers()

    def setup_retrievers(self):
        """设置向量检索器和BM25检索器"""
        logger.info("正在设置检索器...")

        self._vector_k = 5
        self._bm25_k = 5

        # 向量检索器
        self.vector_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self._vector_k}
        )

        # BM25检索器
        self.bm25_retriever = BM25Retriever.from_documents(
            self.chunks,
            k=self._bm25_k
        )

        logger.info("检索器设置完成")
    
    def hybrid_search(self, query: str, top_k: int = 3, filters: Dict[str, Any] = None) -> List[Document]:
        """
        混合检索 - 结合向量检索和BM25检索，使用RRF重排

        Args:
            query: 查询文本
            top_k: 返回结果数量
            filters: 可选的元数据过滤条件，在检索前先过滤候选集

        Returns:
            检索到的文档列表
        """
        if filters:
            # 第一步：先按元数据过滤出候选子集
            filtered_chunks = [
                doc for doc in self.chunks if self._matches_filters(doc, filters)
            ]

            if not filtered_chunks:
                logger.info("元数据过滤后无匹配文档")
                return []

            logger.info(f"元数据过滤: {len(self.chunks)} → {len(filtered_chunks)} 个候选文档")

            # 第二步：在过滤后的子集上做混合检索
            # 向量检索：使用FAISS内置filter，仅搜索匹配文档
            faiss_filter = self._to_faiss_filter(filters)
            vector_docs = self.vectorstore.similarity_search(
                query, k=min(self._vector_k, len(filtered_chunks)),
                filter=faiss_filter
            )

            # BM25检索：在预过滤子集上构建临时检索器
            bm25_retriever = BM25Retriever.from_documents(
                filtered_chunks,
                k=min(self._bm25_k, len(filtered_chunks))
            )
            bm25_docs = bm25_retriever.invoke(query)
        else:
            # 无过滤条件：使用完整检索器
            vector_docs = self.vector_retriever.invoke(query)
            bm25_docs = self.bm25_retriever.invoke(query)

        # 第三步：RRF融合重排
        reranked_docs = self._rrf_rerank(vector_docs, bm25_docs)
        return reranked_docs[:top_k]
    
    def metadata_filtered_search(self, query: str, filters: Dict[str, Any], top_k: int = 5) -> List[Document]:
        """
        带元数据过滤的检索（过滤在检索阶段即生效）

        Args:
            query: 查询文本
            filters: 元数据过滤条件
            top_k: 返回结果数量

        Returns:
            过滤后的文档列表
        """
        return self.hybrid_search(query, top_k=top_k, filters=filters)

    @staticmethod
    def _matches_filters(doc: Document, filters: Dict[str, Any]) -> bool:
        """检查文档是否匹配过滤条件"""
        for key, value in filters.items():
            if key not in doc.metadata:
                return False
            if isinstance(value, list):
                if doc.metadata[key] not in value:
                    return False
            else:
                if doc.metadata[key] != value:
                    return False
        return True

    @staticmethod
    def _to_faiss_filter(filters: Dict[str, Any]) -> Dict[str, Any]:
        """将通用过滤条件转换为FAISS filter格式"""
        faiss_filter = {}
        for key, value in filters.items():
            if isinstance(value, list):
                faiss_filter[key] = {"$in": value}
            else:
                faiss_filter[key] = value
        return faiss_filter

    def _rrf_rerank(self, vector_docs: List[Document], bm25_docs: List[Document], k: int = 60) -> List[Document]:
        """
        使用RRF (Reciprocal Rank Fusion) 算法重排文档

        Args:
            vector_docs: 向量检索结果
            bm25_docs: BM25检索结果
            k: RRF参数，用于平滑排名

        Returns:
            重排后的文档列表
        """
        doc_scores = {}
        doc_objects = {}

        # 计算向量检索结果的RRF分数
        for rank, doc in enumerate(vector_docs):
            # 使用文档内容的哈希作为唯一标识
            doc_id = hash(doc.page_content)
            doc_objects[doc_id] = doc

            # RRF公式: 1 / (k + rank)
            rrf_score = 1.0 / (k + rank + 1)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score

            logger.debug(f"向量检索 - 文档{rank+1}: RRF分数 = {rrf_score:.4f}")

        # 计算BM25检索结果的RRF分数
        for rank, doc in enumerate(bm25_docs):
            doc_id = hash(doc.page_content)
            doc_objects[doc_id] = doc

            rrf_score = 1.0 / (k + rank + 1)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score

            logger.debug(f"BM25检索 - 文档{rank+1}: RRF分数 = {rrf_score:.4f}")

        # 按最终RRF分数排序
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        # 构建最终结果
        reranked_docs = []
        for doc_id, final_score in sorted_docs:
            if doc_id in doc_objects:
                doc = doc_objects[doc_id]
                # 将RRF分数添加到文档元数据中
                doc.metadata['rrf_score'] = final_score
                reranked_docs.append(doc)
                logger.debug(f"最终排序 - 文档: {doc.page_content[:50]}... 最终RRF分数: {final_score:.4f}")

        logger.info(f"RRF重排完成: 向量检索{len(vector_docs)}个文档, BM25检索{len(bm25_docs)}个文档, 合并后{len(reranked_docs)}个文档")

        return reranked_docs


