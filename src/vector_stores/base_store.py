from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseVectorStore(ABC):
    """벡터 스토어 인터페이스"""

    @abstractmethod
    def add_texts(self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]]) -> List[str]:
        """
        텍스트와 임베딩을 벡터스토어에 저장
        """
        pass

    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int = 5, filters: Dict[str, Any] | None = None) -> List[Dict[str, Any]]:
        """
        쿼리 임베딩과 유사 문서 검색
        """
        pass

    @abstractmethod
    def delete_collection(self):
        """
        컬렉션 삭제
        """
        pass