
from code import interact
from functools import cache
import hashlib
from pathlib import Path
import pickle
from typing import List, Optional
from tqdm import tqdm
from .models.base_embedding import BaseEmbedding

class EmbeddingProcessor:
    """임베딩 프로세스 처리
    - 배치 처리
    - 캐싱
    """

    def __init__(
        self,
        embedding_model: BaseEmbedding,
        batch_size: int = 100,
        use_cache: bool = True,
        cache_dir: str = ".cache/embeddings"
    ): 
        self.embedding_model = embedding_model
        self.batch_size = batch_size
        self.use_cache = use_cache

        if use_cache:
            self.cache_dir = Path(cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.memory_cache={}

        else:
            self.cache_dir = None
            self.memory_cache = None
    
    def embed_text(self, text: str) -> List[float]:
        cached = self._get_from_cache(text)
        if cached is not None:
            return cached

        embedding = self.embedding_model.embed_text(text)
        self._save_to_cache(text, embedding)
        return embedding

    def embed_texts(
        self,
        texts: List[str],
    ) -> List[List[float]]:
        embeddings = [None] * len(texts)

        text_to_embed = []
        indice_to_embed = []


        for i, text in enumerate(texts):
            cached = self._get_from_cache(text)
            if cached is not None:
                embeddings[i] = cached
            else:
                text_to_embed.append(text)
                indice_to_embed.append(i)

        if text_to_embed:
            iterator = range(0, len(text_to_embed), self.batch_size)
            
            for batch_start in tqdm(iterator, desc="Embedding", total=len(text_to_embed) // self.batch_size + 1):
                batch_texts = text_to_embed[batch_start:batch_start + self.batch_size]
                batch_indices = indice_to_embed[batch_start:batch_start + self.batch_size]

                batch_embeddings = self.embedding_model.embed_texts(batch_texts)

                for idx, text, embedding in zip(batch_indices, batch_texts, batch_embeddings):
                    embeddings[idx] = embedding
                    self._save_to_cache(text, embedding)

        return embeddings

    def clear_cache(self):
        if not self.use_cache:
            return
        
        import shutil
        shutil.rmtree(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.memory_cache.clear()



    def _get_cache_key(self, text: str) -> str:
        embedding_model = self.embedding_model.__class__.__name__
        key_str = f"{embedding_model}:{text}"
        return hashlib.md5(key_str.encode()).hexdigest()

    def _get_cache_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.pkl"

    def _get_from_cache(self, text: str) -> Optional[List[float]]:
        if not self.use_cache:
            return None
        
        cache_key = self._get_cache_key(text)

        if cache_key in self.memory_cache:
            return self.memory_cache[cache_key]

        cache_path = self._get_cache_path(cache_key)
        if cache_path.exists():
            with open(cache_path, 'rb') as f:
                embedding = pickle.load(f)
                self.memory_cache[cache_key] = embedding
                return embedding
            
        return None

    def _save_to_cache(self, text: str, embedding: List[float]):
        if not self.use_cache:
            return

        cache_key = self._get_cache_key(text)

        self.memory_cache[cache_key] = embedding

        cache_path = self._get_cache_path(cache_key)
        with open(cache_path, 'wb') as f:
            pickle.dump(embedding, f)
