"""
Base Reranker
재정렬 인터페이스
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any


class BaseReranker(ABC):
    """
    Reranker 베이스 클래스
    
    검색된 문서들을 쿼리와의 관련도를 기준으로 재정렬합니다.
    """
    
    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        문서들을 재정렬
        
        Args:
            query: 검색 쿼리
            documents: 재정렬할 문서 리스트
                      각 문서는 최소한 'text' 키를 포함해야 함
                      선택적으로 'metadata', 'score' 등 포함 가능
            top_k: 반환할 상위 문서 수 (None이면 모든 문서 반환)
            
        Returns:
            재정렬된 문서 리스트 (score가 업데이트됨, 높은 순으로 정렬)
        """
        pass
