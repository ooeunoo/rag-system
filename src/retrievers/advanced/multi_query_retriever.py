import json
from typing import Any, Dict, List
from retrievers.base_retriever import BaseRetriever
from openai import OpenAI

class MultiQueryRetriever(BaseRetriever):
    """
    Multi-Query Retriever
    - LLM을 사용하여 질문을 여러 변형으로 생성하고 각 변형으로 검색합니다
    """

    def __init__(
        self,
        base_retriever: BaseRetriever,
        api_key: str,
        num_queries: int = 3,
        model: str = "gpt-4o-mini",
        temperature: float = 0.4
    ):
        """
        Args:
            base_retriever: 실제 검색을 수행할 베이스 retreiver
            api_key: OpenAI API 키
            num_queries: 생성할 쿼리 변형 수
            model: 사용할 LLM 모델
            temperature: 생성 온도 
        """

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
        """
        # 쿼리 변형 생성
        query_variations = self._generate_queries(query)

        queries = [query] + query_variations
        print(f"[DEBUG] generated queries: {queries}")

        all_results = []
        unique_texts = set()

        for q in queries:
            results = self.base_retriever.retrieve(\
                query=q,
                top_k=top_k * 2,
                **kwargs
            )

            for doc in results:
                text = doc.get("text", "")
                if text and text not in unique_texts:
                    unique_texts.add(text)
                    all_results.append(doc) 

        all_results.sort(key=lambda x: x.get('score', 0), reverse=True)
        return all_results[:top_k]

    def _generate_queries(self, query: str) -> List[str]:
        """
        LLM으로 쿼리 변형 생성
        """
        prompt = f"""주어진 질문에 대해 {self.num_queries}개의 다른 표현 방식을 생성하세요.
        각 변형은 의미는 같지만 다른 단어나 구조를 사용해야 합니다.

        원본 질문: {query}

        JSON 형식으로만 답변하세요: {{"queries":["변형1", "변형2", ...]}}
        """

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a query rewriting assistant. Always respond with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=self.temperature,
            response_format={"type": "json_object"}
        )

        content = response.choices[0].message.content
        if content is None:
            return []

        result = json.loads(content)
        queries = result.get("queries", [])

        return queries[:self.num_queries]