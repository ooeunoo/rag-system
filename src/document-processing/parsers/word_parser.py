
from pathlib import Path
from typing import Any, Dict

from langchain_community.document_loaders import Docx2txtLoader
from .base_parser import BaseParser

class WordParser(BaseParser):
    """Word 문서 파서 - Langchain Docx2txtLoader"""

    def parser(self, path: str) -> Dict[str, Any]:
        """
        Word 문서 파싱
        """

        loader = Docx2txtLoader(path)
        documents = loader.load()
        text = self.merge_documents_text(documents)
        metadata = self.generate_metadata(path, "docx")
        
        return { 
            "text": text, 
            "metadata": metadata 
        }

    def supports(self, path: str) -> bool:
        """
        Word인지 문서 여부
        """
        suffix = Path(path).suffix.lower()
        return suffix in ['.docx', 'doc']