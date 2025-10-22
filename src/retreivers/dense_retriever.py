"""Dense Retriever - 벡터 기반 의미론적 검색"""

from typing import Any, Dict, List, Optional

from embeddings.models.base_embedding import BaseEmbedding
from .base_retriever import BaseRetriever
from vector_stores.base_store import BaseVectorStore

class DenseRetriever(BaseRetriever):
    """
    Dense Retriever
    임베딩 벡터를 사용한 의미론적 검색
    """

    def __init__(self, vector_store: BaseVectorStore, embedding_model: BaseEmbedding):
        """
        Args:
            vector_store: 벡터 스토어 (MilvusClient, ChromaClient 등)
            embedding_model: 임베딩 모델
        """
        self.vector_store = vector_store
        self.embedding_model = embedding_model

    def retrieve(self, query: str, top_k: int = 5, filters: Optional[Dict[str, Any]] = None, **kwargs) -> List[Dict[str, Any]]:
        """
        쿼리로 관련 문서 검색

        Args:
        
            query: 검색 쿼리
            top_k: 반환할 결과 수
            filters: 메타데이터 필터
            **kwargs: 추가 파라미터

        Returns:
            검색 결과 리스트
        """
        # 쿼리 임베딩 생성
        query_embedding = self.embedding_model.embed_text(query)

        # 벡터 검색 실행
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters
        )

        return results

    def add_documents(self, texts: List[str], metadatas: Optional[List[Dict[str, Any]]] = None) -> List[str]:
        """
        문서를 벡터 스토어에 추가

        Args:
            texts: 문서 텍스트 리스트
            metadatas: 메타데이터 리스트

        Returns:
            생성된 문서 ID 리스트
        """
        # 배치 임베딩 생성
        embeddings = self.embedding_model.embed_texts(texts)

        # 벡터 스토어에 추가
        ids = self.vector_store.add_texts(
            texts=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return ids

    def delete_documents(self, ids: List[str]) -> None:
        """
        문서 삭제

        Args:
            ids: 삭제할 문서 ID 리스트
        """
        self.vector_store.delete(ids)

    def count_documents(self) -> int:
        """
        저장된 문서 수

        Returns:
            문서 개수
        """
        return self.vector_store.count()
