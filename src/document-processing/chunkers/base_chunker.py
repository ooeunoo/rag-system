from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseChunker(ABC):
    """텍스트 청킹 인터페이스"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunk(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        텍스트를 청크로 분할
        """
        pass
