from abc import ABC, abstractmethod
from typing import Dict, List
from typing_extensions import Any


class BaseReranker(ABC):
    """
    Reranker 인터페이스
    - 검색된 문서들을 쿼리와의 관련도를 기준으로 재정렬
    """

    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        문서들을 재정렬
        
        Args:
            query: 검색 쿼리
            documents: 재정렬할 문서 리스트
                각 문서는 최소한 'text' 키를 포함
            top_k: 반환할 상위 문서 수
        
        Returns:
            재정렬된 문서 리스트
        """


