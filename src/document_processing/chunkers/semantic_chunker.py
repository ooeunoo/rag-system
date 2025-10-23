from typing import Any, Dict, List, Optional
from pydantic import SecretStr
from langchain_openai import OpenAIEmbeddings
from langchain_experimental.text_splitter import SemanticChunker as LangchainSemanticChunker  # type: ignore[import-untyped]

from config.settings import settings
from .base_chunker import BaseChunker


class SemanticChunker(BaseChunker):
    """의미 기반 청킹 - Langchain SemanticChunker"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        super().__init__(chunk_size, chunk_overlap)

        embeddings = OpenAIEmbeddings(
            api_key=SecretStr(settings.OPENAI_API_KEY)
        )

        self.splitter = LangchainSemanticChunker(embeddings)

    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        텍스트를 의미 기반으로 청킹
        """
        chunks = self.splitter.split_text(text)

        result = []
        for i, chunk_text in enumerate(chunks):
            result.append({
                "text": chunk_text,
                "metadata": {
                    **(metadata or {}),
                    "chunk_index": i,
                    "chunk_size": len(chunk_text)
                }
            })

        return result

"""
의미가 바뀌는 지점에서 분할

[동작 방식]

원본:
"RAG systems use embeddings. Embeddings represent text numerically. 
Neural networks process embeddings. The weather is nice today."

스텝 1: 각 문장을 임베딩
[0.1, 0.2, 0.3, ...]  # "RAG systems..."
[0.1, 0.25, 0.29, ...]  # "Embeddings represent..." (유사!)
[0.09, 0.22, 0.31, ...]  # "Neural networks..." (유사!)
[0.8, 0.1, 0.05, ...]  # "The weather..." (완전 다름!)

스텝 2: 의미 유사도 계산
문장 1-2: 0.95 (매우 유사)
문장 2-3: 0.92 (유사)
문장 3-4: 0.15 (전혀 다름!) ← 여기서 자름!
"""