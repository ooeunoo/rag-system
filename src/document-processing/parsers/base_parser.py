from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List

from langchain_core.documents import Document


class BaseParser(ABC):
    """문서 파서 인터페이스"""

    @abstractmethod
    def parse(self, path: str) -> Dict[str, Any]:
        """
        파일 파싱 후 텍스트 및 메타데이터
        """
        pass

    @abstractmethod
    def supports(self, path: str) -> bool:
        """
        처리 가능 여부
        """
        pass

    def merge_documents_text(documents: List[Document]) -> str:
        return "\n\n".join([doc.page_content for doc in documents])

    def generate_metadata(path: str, tool: str) -> str:
        return { 
            "source": path, 
            "file_type": "pdf", 
            "file_name": Path(path).name 
        }