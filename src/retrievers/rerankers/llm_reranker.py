import json
from typing import Any, Dict, List
from retrievers.rerankers.base_reranker import BaseReranker
from openai import OpenAI


class LLMReranker(BaseReranker):
    """
    LLM Reranker
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        batch_size: int = 5
    ):
        """
        Args:
            api_key: OpenAI API 키
            model: 사용할 모델
            temperature: 생성 온도
            batch_size: 한번에 평가할 문서 수
        """ 
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.batch_size = batch_size

    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int | None = None
    ) -> List[Dict[str, Any]]:
        """
        LLM으로 문서 재정렬
        """
        if not documents:
            return []
        
        # 배치 처리
        for i in range(0, len(documents), self.batch_size):
            batch = documents[i:i + self.batch_size]
            scores = self._score_batch(query, batch)

            for doc, score in zip(batch, scores):
                doc['rerank_score'] = score

        reranked = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)

        if top_k is not None:
            reranked = reranked[:top_k]
        
        return reranked

    def _score_batch(self, query: str, documents: List[Dict[str, Any]]) -> List[float]:
        """
        배치 단위로 문서 점수 계산
        """

        doc_list = '\n\n'.join([
            f"Document {i+1}:\n{doc['text']}"
            for i, doc in enumerate(documents)
        ]) 

        # 프롬프트
        prompt = f"""다음 질문과 각 문서의 관련도를 0~10으로 평가하세요.
        질문: {query}

        도큐먼트: {doc_list}
        
        각 문서에 대해 0~10점의 점수를 부여하세요. (0=전혀 관련없음, 10=매우관련있음)

        JSON 형식으로만 답변하세요: {{"scores": [score1, score2, ...]}}
        """

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a relevance scoring assistant. Always respond with valid JSON"},
                {"role": "user", "content": prompt}
            ],
            temperature=self.temperature,
            response_format={"type": "json_object"}
        )

        content = response.choices[0].message.content
        if content is None:
            return []

        result = json.loads(content)
        scores = result.get("scores", [])
        
        if len(scores) != len(documents):
            return [0] * len(documents)
        return [float(s) for s in scores]

        