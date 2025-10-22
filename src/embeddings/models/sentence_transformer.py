from typing import List
from embeddings.models.base_embedding import BaseEmbedding
from sentence_transformers import SentenceTransformer


class SentenceTransformerEmbedding(BaseEmbedding):
    """Sentence Transformers"""

    def __init__(
        self,
        model: str = "jhgan/ko-sroberta-multitask",
        device: str = None
    ): 
        self.model = model
        self.client = SentenceTransformer(model, device)
        self._dimension = self.client.get_sentence_embedding_dimension()

    def embed_text(self, text: str) -> List[float]:
        embeddings = self.model.encode(text, convert_to_numpy=True)
        return embeddings.tolist()

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        embeddings = self.model.encode(texts, batch_size=batch_size, show_progress_bar=len(texts) > 100, convert_to_numpy=True)
        return embeddings.tolist()

    @property
    def dimension(self) -> int:
        return self._dimension

