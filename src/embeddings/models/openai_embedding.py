from typing import List
from openai import OpenAI
from config import settings
from embeddings.models.base_embedding import BaseEmbedding


class OpenAIEmbedding(BaseEmbedding):
    """OpenAI 임베딩 모델"""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dimension: int = 1536
    ):
        self.model = model
        self._dimension = dimension

        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)

    def embed_text(self, text: str) -> List[float]:
        response = self.client.embeddings.create(
            input=text,
            model=self.model
        )
        return response.data[0].embedding

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        response = self.client.embeddings.create(
            input=texts,
            model=self.model
        )
        return [item.embedding for item in response.data]

    @property
    def dimension(self) -> int:
        return self._dimension