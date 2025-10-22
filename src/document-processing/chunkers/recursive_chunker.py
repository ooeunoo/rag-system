from typing import Any, Dict, List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .base_chunker import BaseChunker

class RecursiveChunker(BaseChunker):
    """재귀적 청킹 - Langchain RecursiveCharacterTextSplitter"""

    def __init___(self, chunk_size: int = 500, chunk_overlap: int = 50):
        super().__init__(chunk_size, chunk_overlap)

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
            length_function=len
        )

    def chunk(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        텍스트를 재귀적으로 청킹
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
우선순위가 있는 여러 구분자로 재귀적 분할

[동작방식]

원본:
"Paragraph 1 has many words.\n\nParagraph 2 is here.\n\nParagraph 3 continues."

스텝 1: 먼저 "\n\n" (문단)으로 나누기
["Paragraph 1 has many words.",
 "Paragraph 2 is here.",
 "Paragraph 3 continues."]

스텝 2: 각 조각이 chunk_size보다 크면?
→ 다음 구분자 "\n"으로 다시 나누기


스텝 3: 그래도 크면?
→ " " (공백)으로 나누기

스텝 4: 그래도 크면?
→ "" (문자 단위)로 강제 분할
"""