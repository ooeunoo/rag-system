"""Chroma Collection Manager - 컬렉션 관리 유틸리티"""

from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings


class CollectionManager:
    """
    ChromaDB 컬렉션 관리 클래스
    컬렉션 생성, 삭제, 조회 등 관리 기능 제공

    Note:
        ChromaDB 클라이언트를 전달받아 사용합니다.
    """

    def __init__(self, client: chromadb.Client):
        """
        Args:
            client: ChromaDB Client 인스턴스
        """
        self.client = client

    @staticmethod
    def create_persistent_client(persist_directory: str = "./data/chroma") -> chromadb.Client:
        """
        Persistent ChromaDB 클라이언트 생성

        Args:
            persist_directory: 데이터 저장 경로

        Returns:
            ChromaDB Client 인스턴스
        """
        return chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=persist_directory
        ))

    @staticmethod
    def create_ephemeral_client() -> chromadb.Client:
        """
        In-memory ChromaDB 클라이언트 생성 (테스트용)

        Returns:
            ChromaDB Client 인스턴스
        """
        return chromadb.Client()

    def list_collections(self) -> List[str]:
        """
        모든 컬렉션 목록 조회

        Returns:
            컬렉션 이름 리스트
        """
        collections = self.client.list_collections()
        return [col.name for col in collections]

    def has_collection(self, collection_name: str) -> bool:
        """
        컬렉션 존재 여부 확인

        Args:
            collection_name: 컬렉션 이름

        Returns:
            존재 여부
        """
        collection_names = self.list_collections()
        return collection_name in collection_names

    def create_collection(
        self,
        collection_name: str,
        metadata: Optional[Dict[str, Any]] = None,
        embedding_function: Optional[Any] = None
    ):
        """
        새로운 컬렉션 생성

        Args:
            collection_name: 컬렉션 이름
            metadata: 컬렉션 메타데이터
            embedding_function: 임베딩 함수

        Returns:
            생성된 Collection 객체
        """
        if self.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' already exists")

        return self.client.create_collection(
            name=collection_name,
            metadata=metadata or {"description": f"Collection {collection_name}"},
            embedding_function=embedding_function
        )

    def get_or_create_collection(
        self,
        collection_name: str,
        metadata: Optional[Dict[str, Any]] = None,
        embedding_function: Optional[Any] = None
    ):
        """
        컬렉션 가져오기 또는 생성

        Args:
            collection_name: 컬렉션 이름
            metadata: 컬렉션 메타데이터
            embedding_function: 임베딩 함수

        Returns:
            Collection 객체
        """
        return self.client.get_or_create_collection(
            name=collection_name,
            metadata=metadata or {"description": f"Collection {collection_name}"},
            embedding_function=embedding_function
        )

    def get_collection(
        self,
        collection_name: str,
        embedding_function: Optional[Any] = None
    ):
        """
        기존 컬렉션 가져오기

        Args:
            collection_name: 컬렉션 이름
            embedding_function: 임베딩 함수

        Returns:
            Collection 객체
        """
        if not self.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist")

        return self.client.get_collection(
            name=collection_name,
            embedding_function=embedding_function
        )

    def delete_collection(self, collection_name: str) -> None:
        """
        컬렉션 삭제

        Args:
            collection_name: 삭제할 컬렉션 이름
        """
        if not self.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist")

        self.client.delete_collection(name=collection_name)

    def get_collection_info(self, collection_name: str) -> Dict[str, Any]:
        """
        컬렉션 정보 조회

        Args:
            collection_name: 컬렉션 이름

        Returns:
            컬렉션 정보 딕셔너리
        """
        if not self.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist")

        collection = self.client.get_collection(name=collection_name)

        return {
            "name": collection.name,
            "count": collection.count(),
            "metadata": collection.metadata,
            "id": collection.id
        }

    def reset_collection(self, collection_name: str) -> None:
        """
        컬렉션의 모든 데이터 삭제 (컬렉션은 유지)

        Args:
            collection_name: 컬렉션 이름
        """
        if not self.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist")

        collection = self.client.get_collection(name=collection_name)
        all_data = collection.get()
        if all_data and all_data["ids"]:
            collection.delete(ids=all_data["ids"])

    def persist(self):
        """데이터를 디스크에 영구 저장"""
        self.client.persist()

    def reset_all(self):
        """모든 컬렉션 삭제"""
        collections = self.list_collections()
        for collection_name in collections:
            self.client.delete_collection(name=collection_name)

    def get_version(self) -> str:
        """
        ChromaDB 버전 정보

        Returns:
            버전 문자열
        """
        return self.client.get_version()

    def heartbeat(self) -> int:
        """
        서버 상태 확인

        Returns:
            서버 응답 시간 (나노초)
        """
        return self.client.heartbeat()
