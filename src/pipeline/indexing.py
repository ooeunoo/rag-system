from typing import Any, Dict, List, Optional
from tqdm import tqdm

from embeddings.models.base_embedding import BaseEmbedding
from pipeline.base_pipeline import BasePipeline
from vector_stores.base_store import BaseVectorStore


class IndexingPipeline(BasePipeline):
    """
    Document Indexing Pipeline
    - 도큐먼트 임베딩과 벡터 스토어 저장 
    """

    def __init__(
        self,
        embedding_model: BaseEmbedding,
        vector_store: BaseVectorStore,
        batch_size: int = 100,
        show_progress: bool = True
    ):
        """
        Args:
            embedding_model: 임베딩 모델
            vector_store: 벡터 스토어 인스턴스
            batch_size: 배치 사이즈
            show_progress: 진행바
        """
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.batch_size = batch_size
        self.show_progress = show_progress

    def run(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> List[str]:
        """
        Embed documents and store them in vector store

        Args:
            texts: 텍스트 리스트
            metadatas: 메타데이터 리스트
            **kwargs: Additional parameters

        Returns:
            List of stored document IDs
        """
        if not texts:
            raise ValueError("texts cannot be empty")

        # Initialize metadatas if None
        if metadatas is None:
            metadatas = [{} for _ in texts]

        if len(texts) != len(metadatas):
            raise ValueError("texts and metadatas must have the same length")

        # Process in batches
        all_ids = []
        num_batches = (len(texts) + self.batch_size - 1) // self.batch_size

        iterator = range(num_batches)
        if self.show_progress:
            iterator = tqdm(iterator, desc="Indexing documents")

        for i in iterator:
            start_idx = i * self.batch_size
            end_idx = min((i + 1) * self.batch_size, len(texts))

            batch_texts = texts[start_idx:end_idx]
            batch_metadatas = metadatas[start_idx:end_idx]

            # Batch embedding
            batch_embeddings = self.embedding_model.embed_texts(batch_texts)

            # Store in vector store
            batch_ids = self.vector_store.add_texts(
                texts=batch_texts,
                embeddings=batch_embeddings,
                metadatas=batch_metadatas
            )

            all_ids.extend(batch_ids)

        return all_ids
