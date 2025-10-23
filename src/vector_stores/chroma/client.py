"""ChromaDB Vector Store Client"""

from typing import Any, Dict, List, Optional
import uuid
import chromadb
from ..base_store import BaseVectorStore
from .collection_manager import CollectionManager


class ChromaClient(BaseVectorStore):
    """
    ChromaDB Vector Store 클라이언트
    """

    def __init__(
        self,
        collection_name: str,
        persist_directory: str = "./data/chroma",
        embedding_function: Optional[Any] = None
    ):
        """
        Args:
            collection_name: 컬렉션 이름
            persist_directory: 데이터 저장 경로
            embedding_function: Chroma embedding function (None이면 직접 임베딩 전달)
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.embedding_function = embedding_function

        # ChromaDB 클라이언트 초기화
        self.client = CollectionManager.create_persistent_client(persist_directory)

        # CollectionManager 초기화
        self.collection_manager = CollectionManager(self.client)

        # 컬렉션 생성 또는 로드
        self._init_collection()

    def _init_collection(self):
        """컬렉션 초기화 또는 로드 (CollectionManager 사용)"""
        self.collection = self.collection_manager.get_or_create_collection(
            collection_name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata={"description": f"Vector store for {self.collection_name}"}
        )

    def add_texts(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]] = None
    ) -> List[str]:
        """
        텍스트와 임베딩 추가

        Args:
            texts: 텍스트 리스트
            embeddings: 임베딩 벡터 리스트
            metadatas: 메타데이터 리스트

        Returns:
            생성된 ID 리스트
        """
        if len(texts) != len(embeddings):
            raise ValueError("texts and embeddings must have same length")

        if metadatas is None:
            metadatas = [{} for _ in texts]

        # ID 생성
        ids = [str(uuid.uuid4()) for _ in texts]

        # 데이터 추가
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )

        return ids

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        벡터 검색

        Args:
            query_embedding: 쿼리 임베딩 벡터
            top_k: 반환할 결과 수
            filters: 메타데이터 필터 (Chroma where 문법)

        Returns:
            검색 결과 리스트

        Examples:
            >>> # 기본 검색
            >>> results = client.search(embedding, top_k=5)

            >>> # 필터링 검색
            >>> results = client.search(
            ...     embedding,
            ...     top_k=5,
            ...     filters={"category": "tech"}
            ... )

            >>> # 복합 필터
            >>> results = client.search(
            ...     embedding,
            ...     filters={
            ...         "$and": [
            ...             {"category": "tech"},
            ...             {"page": {"$gte": 10}}
            ...         ]
            ...     }
            ... )
        """
        # 검색 실행
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filters,
            include=["documents", "metadatas", "distances"]
        )

        # 결과 포맷팅
        formatted_results = []
        if results and results["ids"]:
            for i, doc_id in enumerate(results["ids"][0]):
                formatted_results.append({
                    "id": doc_id,
                    "text": results["documents"][0][i] if results["documents"] else None,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": 1 - results["distances"][0][i] if results["distances"] else 0.0
                })

        return formatted_results

    def delete(self, ids: List[str]) -> None:
        """
        문서 삭제

        Args:
            ids: 삭제할 문서 ID 리스트
        """
        self.collection.delete(ids=ids)

    def delete_collection(self):
        """컬렉션 삭제 (CollectionManager 사용)"""
        self.collection_manager.delete_collection(self.collection_name)

    def count(self) -> int:
        """컬렉션 내 문서 수"""
        return self.collection.count()

    def get_collection_info(self) -> Dict[str, Any]:
        """
        컬렉션 정보 조회 (CollectionManager 사용)

        Returns:
            컬렉션 정보 딕셔너리
        """
        info = self.collection_manager.get_collection_info(self.collection_name)
        info["persist_directory"] = self.persist_directory
        return info

    def peek(self, limit: int = 10) -> Dict[str, Any]:
        """
        컬렉션 샘플 데이터 조회

        Args:
            limit: 조회할 문서 수

        Returns:
            샘플 데이터
        """
        return self.collection.peek(limit=limit)

    def persist(self):
        """데이터를 디스크에 저장 (CollectionManager 사용)"""
        self.collection_manager.persist()

    def reset(self):
        """모든 데이터 삭제 (컬렉션은 유지, CollectionManager 사용)"""
        self.collection_manager.reset_collection(self.collection_name)

    def list_all_collections(self) -> List[str]:
        """
        모든 컬렉션 목록 조회 (CollectionManager 사용)

        Returns:
            컬렉션 이름 리스트
        """
        return self.collection_manager.list_collections()

    def get_version(self) -> str:
        """
        ChromaDB 버전 정보

        Returns:
            버전 문자열
        """
        return self.collection_manager.get_version()

    def heartbeat(self) -> int:
        """
        서버 상태 확인

        Returns:
            서버 응답 시간 (나노초)
        """
        return self.collection_manager.heartbeat()
