from abc import ABC, abstractmethod
from typing import List


class BaseEmbedding(ABC):
    """임베딩 모델 인터페이스"""

    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        """
        단일 텍스트를 임베딩 벡터로 변환
        """
        pass

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        다중 텍스트를 임베딩 벡터로 변환(배치)
        """
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """
        현재 임베딩 모델 벡터 차원
        """
        pass