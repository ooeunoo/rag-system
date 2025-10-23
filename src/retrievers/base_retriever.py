from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseRetriever(ABC): 
    """Retriever 인터페이스"""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        쿼리 문서 검색
        
        Args: 
            query: 검색 쿼리
            top_k: 반환할 결과 수
            **kwargs: 추가 파라미터 (filters 등)

        Returns:
            결과 리스트 [{"text": str, "metadata": dict, "score": float}, ...]
        """
        pass