from typing import Any, Dict, Optional
from embeddings.models.base_embedding import BaseEmbedding
from retrievers.base_retriever import BaseRetriever
from vector_stores.base_store import BaseVectorStore


class DenseRetriever(BaseRetriever):
    """
    Dense Retriever 밀집 벡터 검색기
    - 임베딩 벡터를 사용한 의미론적 검색
    """

    def __init__(self, vector_store: BaseVectorStore, embedding_model: BaseEmbedding):
        """
        Args:
            vector_store: 벡터스토어 (MilvusClient, ChromClient 등)
            embedding_model: 임베딩 모델
        """
        self.vector_store = vector_store
        self.embedding_model = embedding_model

    def retrieve(self, query: str, top_k: int = 5, filters: Optional[Dict[str, Any]] = None, **kwargs):
        """
        쿼리로 관련 문서 검색

        Args:
            query: 검색 쿼리
            top_k: 반환 결과 수
            filters: 메타데이터 필터
            **kwargs: 추가 파라미터
        """

        # 쿼리 임베딩
        query_embedding = self.embedding_model.embed_text(query)

        # 벡터 검색
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters
        )  

        return results
