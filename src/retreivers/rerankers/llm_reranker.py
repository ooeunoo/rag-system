"""
LLM Reranker
LLM을 사용한 재정렬
"""

from typing import List, Dict, Any
import json
from .base_reranker import BaseReranker
from openai import OpenAI


class LLMReranker(BaseReranker):
    """
    LLM 기반 Reranker
    
    OpenAI API를 사용하여 query-document의 관련도를 평가하고 재정렬합니다.
    
    Example:
        >>> from src.config.settings import settings
        >>> reranker = LLMReranker(
        ...     api_key=settings.OPENAI_API_KEY,
        ...     model='gpt-4o-mini'
        ... )
        >>> documents = [
        ...     {'text': 'Python is a programming language'},
        ...     {'text': 'Java is also a programming language'}
        ... ]
        >>> reranked = reranker.rerank('What is Python?', documents, top_k=1)
    """
    
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        batch_size: int = 5
    ):
        """
        Args:
            api_key: OpenAI API 키
            model: 사용할 모델 (gpt-4o-mini, gpt-4o, gpt-3.5-turbo 등)
            temperature: 생성 온도 (0.0 = deterministic)
            batch_size: 한번에 평가할 문서 수 (비용 절감을 위해 배치 처리)
        """        
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.batch_size = batch_size
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        LLM으로 문서 재정렬
        
        Args:
            query: 검색 쿼리
            documents: 재정렬할 문서 리스트
            top_k: 반환할 상위 문서 수
            
        Returns:
            재정렬된 문서 리스트
        """
        if not documents:
            return []
        
        # 배치 단위로 처리
        for i in range(0, len(documents), self.batch_size):
            batch = documents[i:i + self.batch_size]
            scores = self._score_batch(query, batch)
            
            for doc, score in zip(batch, scores):
                doc['rerank_score'] = score
        
        # 스코어 기준 정렬 (높은 순)
        reranked = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        # top_k 적용
        if top_k is not None:
            reranked = reranked[:top_k]
        
        return reranked
    
    def _score_batch(self, query: str, documents: List[Dict[str, Any]]) -> List[float]:
        """
        배치 단위로 문서 점수 계산
        
        Args:
            query: 검색 쿼리
            documents: 평가할 문서 배치
            
        Returns:
            각 문서의 관련도 점수 (0.0-10.0)
        """
        # 문서 리스트 생성
        doc_list = "\n\n".join([
            f"Document {i+1}:\n{doc['text']}"
            for i, doc in enumerate(documents)
        ])
        
        # 프롬프트 생성
        prompt = f"""다음 질문과 각 문서의 관련도를 0~10점으로 평가하세요.

질문: {query}

{doc_list}

각 문서에 대해 0~10점의 점수를 부여하세요. (0=전혀 관련없음, 10=매우 관련있음)

JSON 형식으로만 답변하세요:
{{"scores": [score1, score2, ...]}}"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a relevance scoring assistant. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                response_format={"type": "json_object"}
            )
            
            # JSON 파싱
            result = json.loads(response.choices[0].message.content)
            scores = result.get("scores", [])
            
            # 점수 검증
            if len(scores) != len(documents):
                # 기본 점수 반환
                return [5.0] * len(documents)
            
            return [float(s) for s in scores]
            
        except Exception as e:
            print(f"LLM 점수 계산 실패: {e}")
            # 실패시 기본 점수 반환
            return [5.0] * len(documents)
