"""
Contextual Compression Retriever
검색된 문서에서 관련 부분만 추출
"""

from typing import List, Dict, Any
from ..base_retriever import BaseRetriever


class ContextualCompressionRetriever(BaseRetriever):
    """
    Contextual Compression Retriever
    
    검색된 문서에서 쿼리와 관련된 부분만 추출하여
    LLM 컨텍스트 윈도우를 절약하고 노이즈를 제거합니다.
    
    Example:
        >>> from src.retreivers import DenseRetriever
        >>> from src.config.settings import settings
        >>> 
        >>> base_retriever = DenseRetriever(vector_store, embedding_model)
        >>> compressor = ContextualCompressionRetriever(
        ...     base_retriever=base_retriever,
        ...     api_key=settings.OPENAI_API_KEY
        ... )
        >>> results = compressor.retrieve("What is Python?", top_k=5)
    """
    
    def __init__(
        self,
        base_retriever: BaseRetriever,
        api_key: str,
        model: str = "gpt-4o-mini",
        max_tokens: int = 500,
        temperature: float = 0.0
    ):
        """
        Args:
            base_retriever: 실제 검색을 수행할 베이스 retriever
            api_key: OpenAI API 키
            model: 사용할 LLM 모델
            max_tokens: 압축된 텍스트 최대 토큰 수
            temperature: 생성 온도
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
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        검색 후 문서 압축
        
        Args:
            query: 검색 쿼리
            top_k: 반환할 문서 수
            **kwargs: base_retriever에 전달할 추가 인자
            
        Returns:
            압축된 문서 리스트
        """
        # 베이스 retriever로 검색 (더 많이 가져옴)
        results = self.base_retriever.retrieve(
            query=query,
            top_k=top_k * 2,
            **kwargs
        )
        
        if not results:
            return []
        
        # 각 문서 압축
        compressed_results = []
        for doc in results:
            compressed_text = self._compress_document(query, doc['text'])
            
            # 압축된 텍스트가 유의미하면 추가
            if compressed_text and len(compressed_text.strip()) > 0:
                compressed_doc = doc.copy()
                # 원본 텍스트 보존
                if 'metadata' not in compressed_doc:
                    compressed_doc['metadata'] = {}
                compressed_doc['metadata']['original_text'] = doc['text']
                # 압축된 텍스트로 교체
                compressed_doc['text'] = compressed_text
                compressed_results.append(compressed_doc)
        
        # top_k 적용
        return compressed_results[:top_k]
    
    def _compress_document(self, query: str, document: str) -> str:
        """
        문서에서 쿼리와 관련된 부분만 추출
        
        Args:
            query: 검색 쿼리
            document: 원본 문서
            
        Returns:
            압축된 텍스트
        """
        prompt = f"""다음 문서에서 질문과 관련된 부분만 추출하세요.

질문: {query}

문서:
{document}

지침:
1. 질문에 답하는데 필요한 정보만 포함
2. 불필요한 부분은 제거
3. 중요한 맥락은 유지
4. 최대 {self.max_tokens} 토큰 이내로 작성

추출된 내용만 출력하세요 (설명 없이):"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a document compression assistant. Extract only relevant information."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            print(f"문서 압축 실패: {e}")
            # 실패시 원본 반환 (일부만)
            return document[:self.max_tokens * 4]  # 대략적인 문자 수
