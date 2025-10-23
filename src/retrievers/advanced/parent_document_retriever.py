from retrievers.base_retriever import BaseRetriever


class ParentDocumentRetriever(BaseRetriever):
    """
    Parent Document Retriever
    - 작은 chunk로 검색하여 정확도를 높이고 원본 큰 문서를 반환하여 충분한 컨텍스트를 제공
    
    방법
    1. Indexing 단계에서 parent_id를 metadata에 포함
    2. Parent document를 별도 저장소(dict, DB 등) 저장
    3. 검색 시 child chunk를 찾고 parent를 metadata에서 반환
    """

