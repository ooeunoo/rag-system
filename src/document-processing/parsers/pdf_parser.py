from pathlib import Path
from typing import Any, Dict, List
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from .base_parser import BaseParser

class PDFParser(BaseParser):
    """PDF 파서 - Langchain PyPDFLoader """

    def parse(self, path: str) -> Dict[str, Any]:
        """
        PDF 파일 파싱
        """
        loader = PyPDFLoader(path)
        documents = loader.load()
        text = self.merge_documents_text(documents)
        metadata = self.generate_metadata(path, "pdf")

        return { "text": text, "metadata": metadata }


    def supports(self, path: str) -> bool:
        """
        PDF 파일인지 체크
        """
        return Path(path).suffix.lower() == ".pdf"


