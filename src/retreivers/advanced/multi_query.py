"""
Multi-Query Retriever
여러 쿼리 변형을 생성하여 검색
"""

from typing import List, Dict, Any
import json
from ..base_retriever import BaseRetriever


class MultiQueryRetriever(BaseRetriever):
    """
    Multi-Query Retriever
    
    LLM을 사용하여 원래 질문을 여러 변형으로 생성하고,
    각 변형으로 검색한 후 결과를 통합합니다.
    
    Example:
        >>> from src.retreivers import DenseRetriever
        >>> from src.config.settings import settings
        >>> 
        >>> base_retriever = DenseRetriever(vector_store, embedding_model)
        >>> multi_query = MultiQueryRetriever(
        ...     base_retriever=base_retriever,
        ...     api_key=settings.OPENAI_API_KEY,
        ...     num_queries=3
        ... )
        >>> results = multi_query.retrieve("What is Python?", top_k=5)
    """
    
    def __init__(
        self,
        base_retriever: BaseRetriever,
        api_key: str,
        num_queries: int = 3,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7
    ):
        """
        Args:
            base_retriever: 실제 검색을 수행할 베이스 retriever
            api_key: OpenAI API 키
            num_queries: 생성할 쿼리 변형 수
            model: 사용할 LLM 모델
            temperature: 생성 다양성 (0.0~1.0)
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "openai 패키지가 필요합니다. "
                "설치: pip install openai"
            )
        
        self.base_retriever = base_retriever
        self.client = OpenAI(api_key=api_key)
        self.num_queries = num_queries
        self.model = model
        self.temperature = temperature
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        여러 쿼리 변형으로 검색
        
        Args:
            query: 원본 검색 쿼리
            top_k: 최종 반환할 문서 수
            **kwargs: base_retriever에 전달할 추가 인자
            
        Returns:
            검색된 문서 리스트
        """
        # 쿼리 변형 생성
        query_variations = self._generate_queries(query)
        
        # 원본 쿼리도 포함
        all_queries = [query] + query_variations
        
        # 각 쿼리로 검색
        all_results = []
        seen_texts = set()  # 중복 제거용
        
        for q in all_queries:
            results = self.base_retriever.retrieve(
                query=q,
                top_k=top_k * 2,  # 더 많이 가져와서 다양성 확보
                **kwargs
            )
            
            for doc in results:
                # 중복 체크 (텍스트 기준)
                text = doc.get('text', '')
                if text and text not in seen_texts:
                    seen_texts.add(text)
                    # 어떤 쿼리로 검색되었는지 기록
                    if 'metadata' not in doc:
                        doc['metadata'] = {}
                    doc['metadata']['retrieved_by_query'] = q
                    all_results.append(doc)
        
        # 스코어 기준 정렬 (있으면)
        if all_results and 'score' in all_results[0]:
            all_results.sort(key=lambda x: x.get('score', 0), reverse=True)
        
        # top_k 적용
        return all_results[:top_k]
    
    def _generate_queries(self, query: str) -> List[str]:
        """
        LLM으로 쿼리 변형 생성
        
        Args:
            query: 원본 쿼리
            
        Returns:
            생성된 쿼리 변형 리스트
        """
        prompt = f"""주어진 질문에 대해 {self.num_queries}개의 다른 표현 방식을 생성하세요.
각 변형은 의미는 같지만 다른 단어나 구조를 사용해야 합니다.

원본 질문: {query}

JSON 형식으로만 답변하세요:
{{"queries": ["변형1", "변형2", ...]}}"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a query rewriting assistant. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            queries = result.get("queries", [])
            
            return queries[:self.num_queries]
            
        except Exception as e:
            return []
