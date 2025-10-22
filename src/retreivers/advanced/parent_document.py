"""
Parent Document Retriever
작은 chunk로 검색하고 큰 parent document를 반환
"""

from typing import List, Dict, Any, Optional
from ..base_retriever import BaseRetriever


class ParentDocumentRetriever(BaseRetriever):
    """
    Parent Document Retriever
    
    작은 chunk로 검색하여 정확도를 높이고,
    원본 큰 문서(parent)를 반환하여 충분한 컨텍스트를 제공합니다.
    
    사용 방법:
    1. Indexing 시 parent_id를 metadata에 포함
    2. Parent document를 별도 저장소(dict, DB 등)에 저장
    3. 검색 시 child chunk로 찾고 parent를 반환
    
    Example:
        >>> # Indexing
        >>> parent_store = {}
        >>> parent_id = "doc_1"
        >>> parent_text = "전체 긴 문서..."
        >>> parent_store[parent_id] = parent_text
        >>> 
        >>> # Child chunks with parent_id
        >>> chunks = [
        ...     {"text": "chunk 1", "metadata": {"parent_id": parent_id}},
        ...     {"text": "chunk 2", "metadata": {"parent_id": parent_id}}
        ... ]
        >>> # Add to vector store...
        >>> 
        >>> # Retrieval
        >>> from src.retreivers import DenseRetriever
        >>> child_retriever = DenseRetriever(vector_store, embedding_model)
        >>> parent_retriever = ParentDocumentRetriever(
        ...     child_retriever=child_retriever,
        ...     parent_document_store=parent_store
        ... )
        >>> results = parent_retriever.retrieve("query", top_k=5)
    """
    
    def __init__(
        self,
        child_retriever: BaseRetriever,
        parent_document_store: Dict[str, str],
        parent_id_key: str = "parent_id",
        return_child_info: bool = True
    ):
        """
        Args:
            child_retriever: Child chunk를 검색하는 retriever
            parent_document_store: {parent_id: parent_text} 딕셔너리
            parent_id_key: Metadata에서 parent ID를 찾을 키 이름
            return_child_info: Parent와 함께 child chunk 정보도 반환할지 여부
        """
        self.child_retriever = child_retriever
        self.parent_document_store = parent_document_store
        self.parent_id_key = parent_id_key
        self.return_child_info = return_child_info
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Child chunk로 검색 후 parent document 반환
        
        Args:
            query: 검색 쿼리
            top_k: 반환할 parent document 수
            **kwargs: child_retriever에 전달할 추가 인자
            
        Returns:
            Parent document 리스트
        """
        # Child chunk로 검색 (더 많이 가져와서 parent 중복 처리)
        child_results = self.child_retriever.retrieve(
            query=query,
            top_k=top_k * 3,
            **kwargs
        )
        
        if not child_results:
            return []
        
        # Parent document 수집 (중복 제거)
        seen_parents = set()
        parent_results = []
        
        for child_doc in child_results:
            # Parent ID 추출
            parent_id = self._get_parent_id(child_doc)
            
            if parent_id is None:
                # Parent ID가 없으면 child를 그대로 반환
                parent_results.append(child_doc)
                continue
            
            # 이미 처리한 parent면 스킵
            if parent_id in seen_parents:
                continue
            
            seen_parents.add(parent_id)
            
            # Parent document 가져오기
            parent_text = self.parent_document_store.get(parent_id)
            
            if parent_text is None:
                # Parent를 찾을 수 없으면 child를 반환
                print(f"Warning: Parent document '{parent_id}' not found")
                parent_results.append(child_doc)
                continue
            
            # Parent document 구성
            parent_doc = {
                'text': parent_text,
                'score': child_doc.get('score', 0),
                'metadata': {
                    'parent_id': parent_id
                }
            }
            
            # Child 정보 포함 (선택적)
            if self.return_child_info:
                parent_doc['metadata']['matched_child'] = {
                    'text': child_doc['text'],
                    'score': child_doc.get('score', 0)
                }
            
            # 기존 child metadata 병합
            if 'metadata' in child_doc:
                for key, value in child_doc['metadata'].items():
                    if key != self.parent_id_key and key not in parent_doc['metadata']:
                        parent_doc['metadata'][key] = value
            
            parent_results.append(parent_doc)
            
            # top_k 달성하면 종료
            if len(parent_results) >= top_k:
                break
        
        return parent_results[:top_k]
    
    def _get_parent_id(self, document: Dict[str, Any]) -> Optional[str]:
        """
        문서에서 parent ID 추출
        
        Args:
            document: Child document
            
        Returns:
            Parent ID 또는 None
        """
        metadata = document.get('metadata', {})
        return metadata.get(self.parent_id_key)
