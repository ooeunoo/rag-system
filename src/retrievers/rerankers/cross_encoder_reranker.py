from typing import Any, Dict, List
from retrievers.rerankers.base_reranker import BaseReranker
from sentence_transformers import CrossEncoder


class CrossEncoderReranker(BaseReranker):
    """
    Cross-Encoder Reranker
    - sentence-transformers의 CrossEncoder 모델 사용 
    """

    def __init__(
        self,
        model_name: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2',
        max_length: int = 512,
        device: str | None = None
    ): 
        """
        Args:
            model_name: HuggingFase cross-encoder 모델 이름
            max_length: 최대 토큰 길이
            device: 'cuda', 'cpu' 또는 None
        """
        self.model = CrossEncoder(
            model_name,
            max_length=max_length,
            device=device
        )


    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Cross-Encoder로 문서 재정렬
        """
        if not documents:
            return []
        
        # 쿼리-도큐먼트 쌍 생성
        pairs = [[query, doc["text"]] for doc in documents]

        # Cross-Encoder로 스코어 계산
        scores = self.model.predict(pairs)

        # 문서에 스코어 추가
        for doc, score in zip(documents, scores):
            doc["rerank_score"] = float(score)
        
        # 문서 재정렬
        reranked = sorted(documents, key=lambda x: x["rerank_score"], reverse=True)

        # top_k 적용
        if top_k is not None:
            reranked = reranked[:top_k]
        
        return reranked

