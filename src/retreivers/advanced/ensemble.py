"""Ensemble Retriever - 여러 retriever 결합"""

from typing import Any, Dict, List, Optional
from ..base_retriever import BaseRetriever


class EnsembleRetriever(BaseRetriever):
    """
    Ensemble Retriever
    여러 retriever의 결과를 결합하여 더 나은 검색 성능 제공
    """

    def __init__(self, retrievers: List[BaseRetriever], weights: Optional[List[float]] = None):
        """
        Args:
            retrievers: Retriever 리스트
            weights: 각 retriever의 가중치 (기본값: 동일 가중치)
        """
        if not retrievers:
            raise ValueError("At least one retriever is required")

        self.retrievers = retrievers
        
        # 가중치 설정
        if weights is None:
            self.weights = [1.0 / len(retrievers)] * len(retrievers)
        else:
            if len(weights) != len(retrievers):
                raise ValueError("Number of weights must match number of retrievers")
            # 정규화
            total = sum(weights)
            self.weights = [w / total for w in weights]

    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        쿼리로 관련 문서 검색 (앙상블)

        Args:
            query: 검색 쿼리
            top_k: 반환할 결과 수
            **kwargs: 추가 파라미터

        Returns:
            검색 결과 리스트
        """
        # 각 retriever에서 결과 가져오기
        all_results = []
        for retriever, weight in zip(self.retrievers, self.weights):
            results = retriever.retrieve(query, top_k=top_k, **kwargs)
            all_results.append((results, weight))

        # 결과 결합 (Reciprocal Rank Fusion)
        merged_results = self._reciprocal_rank_fusion(all_results, top_k)

        return merged_results

    def _reciprocal_rank_fusion(self, all_results: List[tuple], top_k: int, k: int = 60) -> List[Dict[str, Any]]:
        """
        Reciprocal Rank Fusion으로 결과 결합

        Args:
            all_results: (결과 리스트, 가중치) 튜플들
            top_k: 반환할 결과 수
            k: RRF 상수 (기본값: 60)

        Returns:
            결합된 결과 리스트
        """
        # 문서별 점수 누적
        doc_scores = {}
        doc_info = {}

        for results, weight in all_results:
            for rank, result in enumerate(results):
                doc_text = result.get("text", "")
                
                # RRF 점수 계산: weight / (k + rank + 1)
                rrf_score = weight / (k + rank + 1)
                
                if doc_text not in doc_scores:
                    doc_scores[doc_text] = 0.0
                    doc_info[doc_text] = result
                
                doc_scores[doc_text] += rrf_score

        # 점수 순으로 정렬
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        # 상위 k개 반환
        merged_results = []
        for doc_text, score in sorted_docs[:top_k]:
            result = doc_info[doc_text].copy()
            result["score"] = float(score)
            merged_results.append(result)

        return merged_results

    def _weighted_score_fusion(self, all_results: List[tuple], top_k: int) -> List[Dict[str, Any]]:
        """
        가중 점수 합산으로 결과 결합

        Args:
            all_results: (결과 리스트, 가중치) 튜플들
            top_k: 반환할 결과 수

        Returns:
            결합된 결과 리스트
        """
        # 문서별 점수 누적
        doc_scores = {}
        doc_info = {}

        for results, weight in all_results:
            for result in results:
                doc_text = result.get("text", "")
                original_score = result.get("score", 0.0)
                
                weighted_score = original_score * weight
                
                if doc_text not in doc_scores:
                    doc_scores[doc_text] = 0.0
                    doc_info[doc_text] = result
                
                doc_scores[doc_text] += weighted_score

        # 점수 순으로 정렬
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        # 상위 k개 반환
        merged_results = []
        for doc_text, score in sorted_docs[:top_k]:
            result = doc_info[doc_text].copy()
            result["score"] = float(score)
            merged_results.append(result)

        return merged_results
