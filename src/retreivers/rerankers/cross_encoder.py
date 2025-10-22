"""
Cross-Encoder Reranker
BERT 기반 Cross-Encoder를 사용한 재정렬
"""

from typing import List, Dict, Any
from .base_reranker import BaseReranker
from sentence_transformers import CrossEncoder


class CrossEncoderReranker(BaseReranker):
    """
    Cross-Encoder 기반 Reranker
    
    sentence-transformers의 CrossEncoder 모델을 사용하여
    query-document 쌍의 관련도를 정밀하게 계산합니다.
    
    Example:
        >>> reranker = CrossEncoderReranker(
        ...     model_name='cross-encoder/ms-marco-MiniLM-L-6-v2'
        ... )
        >>> documents = [
        ...     {'text': 'Python is a programming language'},
        ...     {'text': 'Java is also a programming language'}
        ... ]
        >>> reranked = reranker.rerank('What is Python?', documents, top_k=1)
    """
    
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        max_length: int = 512,
        device: str = None
    ):
        """
        Args:
            model_name: HuggingFace cross-encoder 모델 이름
            max_length: 최대 토큰 길이
            device: 'cuda', 'cpu', 또는 None (자동 선택)
        """
        self.model = CrossEncoder(model_name, max_length=max_length, device=device)
        self.model_name = model_name
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        Cross-Encoder로 문서 재정렬
        
        Args:
            query: 검색 쿼리
            documents: 재정렬할 문서 리스트
            top_k: 반환할 상위 문서 수
            
        Returns:
            재정렬된 문서 리스트
        """
        if not documents:
            return []
        
        # query-document 쌍 생성
        pairs = [[query, doc['text']] for doc in documents]
        
        # Cross-Encoder로 스코어 계산
        scores = self.model.predict(pairs)
        
        # 문서에 스코어 추가
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        # 스코어 기준 정렬 (높은 순)
        reranked = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        # top_k 적용
        if top_k is not None:
            reranked = reranked[:top_k]
        
        return reranked
