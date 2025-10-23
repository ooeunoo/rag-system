from langchain_community.document_loaders import UnstructuredHTMLLoader
from typing import Any, Dict
from .base_parser import BaseParser

class HTMLParser(BaseParser):
    """HTML 파서 - Langchain UnstructuredHTMLLoader"""

    def parse(self, path: str) -> Dict[str, Any]:
        """
        HTML 파일 파싱 
        """

        loader = UnstructuredHTMLLoader(path)
        documents = loader.load()
        text = self.merge_documents_text(documents)
        metadata = self.generate_metadata(path, "html")

        return {
            "text": text,
            "metadata": metadata
        }

