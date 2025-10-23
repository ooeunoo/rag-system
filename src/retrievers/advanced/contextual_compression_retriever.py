from retrievers.base_retriever import BaseRetriever


class ContextualCompressionRetriever(BaseRetriever):
    """
    Contextual Compression Retriever
    - 검색된 문서에서 쿼리와 관련된 부분만을 추출하여 LLM 컨텍스트 윈도우를 절약하고 노이즈를 제거 
    """