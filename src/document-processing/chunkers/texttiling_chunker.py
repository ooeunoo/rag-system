from typing import Any, Dict, List
import nltk
from nltk.tokenize import TextTilingTokenizer

from .base_chunker  import BaseChunker

# NLTK 데이터 다운로드
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
    nltk.download("stopwords")


class TextTilingChunker(BaseChunker):
    """주제 경계 청킹 
    - TextTilingTokenizer
    - 어휘 밀도 변화로 주제 전환 감지
    - Hearst (1997) 논문 기반
    """

    def __init___(self, chunk_size: int = 500, chunk_overlap: int = 50, w: int = 20, k: int = 10):
        super().__init__(chunk_size, chunk_overlap)

        self.tokenizer = TextTilingTokenizer(
            w=w, # 유사도 계산 윈도우
            k=k  # 블록 크기
        )

    def chunk(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:

        tiles = self.tokenizer.tokenize(text)

        result = []
        for i, tile in enumerate(tiles):
            result.append({
                "text": tile,
                "metadata": {
                    **(metadata or {}),
                    "chunk_index": i,
                    "chunk_size": len(tile)
                }
            })

        return result

