from typing import Any, Dict, List
from langchain_text_splitters import CharacterTextSplitter
from .base_chunker import BaseChunker

class TokenChunker(BaseChunker):
    """토큰 기반 청킹 - Langchain CharacterTextSpliter"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        super().__init__(chunk_size, chunk_overlap)

        self.splitter = CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separator="\n",
            length_function=len
        )

    def chunk(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        텍스트를 청크로 분할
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
고정된 구분자로 단순 분할

[동작 방식]

원본:
"Line 1\nLine 2\nLine 3\nLine 4\nLine 5"

스텝 1: "\n"으로 분할
→ ["Line 1", "Line 2", "Line 3", "Line 4", "Line 5"]

스텝 2: chunk_size만큼 합치기
→ Chunk 1: "Line 1\nLine 2"  (if 합쳐서 < 500)
  Chunk 2: "Line 3\nLine 4"
...
"""