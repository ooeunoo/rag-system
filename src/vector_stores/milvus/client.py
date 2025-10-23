"""Milvus Vector Database Client with milvus-filter-expression"""

from typing import Any, Dict, List
import uuid
from pymilvus import connections, Collection
from milvus_filter_expression import to_expression
from ..base_store import BaseVectorStore
from .collection_manager import CollectionManager
from .index_optimizer import IndexOptimizer, IndexType, MetricType


class MilvusClient(BaseVectorStore):
    """
    Milvus Vector Database 클라이언트
    """

    def __init__(
        self,
        collection_name: str,
        dimension: int = 1536,
        host: str = "localhost",
        port: int = 19530,
        index_type: str = "HNSW",
        metric_type: str = "IP",
        auto_optimize: bool = False
    ):
        self.collection_name = collection_name
        self.dimension = dimension
        self.auto_optimize = auto_optimize
        self.host = host
        self.port = port

        # IndexType enum으로 변환
        try:
            self.index_type = IndexType[index_type]
        except KeyError:
            self.index_type = IndexType.HNSW

        # MetricType enum으로 변환
        try:
            self.metric_type = MetricType[metric_type]
        except KeyError:
            self.metric_type = MetricType.IP

        # Milvus 연결
        connections.connect(
            alias="default",
            host=host,
            port=port
        )

        # CollectionManager 초기화 
        self.collection_manager = CollectionManager(alias="default")

        # 컬렉션 초기화
        self._init_collection()

    def _init_collection(self):
        """컬렉션 초기화 또는 로드"""
        if self.collection_manager.has_collection(self.collection_name):
            self.collection = Collection(self.collection_name)

            # Dimension 체크
            for field in self.collection.schema.fields:
                if field.name == "embedding":
                    if field.params.get("dim") != self.dimension:
                        raise ValueError(
                            f"Dimension mismatch! "
                            f"Collection has {field.params['dim']} "
                            f"but {self.dimension} was requested"
                        )
        else:
            # CollectionManager로 컬렉션 생성
            self.collection = self.collection_manager.create_collection(
                collection_name=self.collection_name,
                dimension=self.dimension,
                description=f"Vector store for {self.collection_name}"
            )
            # 인덱스 생성
            self._create_index()

        # 컬렉션 로드
        self.collection_manager.load_collection(self.collection_name)


    def _create_index(self):
        """벡터 인덱스 생성 (IndexOptimizer 활용)"""
        # 현재 데이터 개수 기반으로 최적 파라미터 계산
        num_entities = max(1000, self.collection.num_entities)

        # IndexOptimizer로 인덱스 파라미터 생성
        index_params = IndexOptimizer.create_index_params(
            index_type=self.index_type,
            metric_type=self.metric_type,
            num_entities=num_entities
        )

        self.collection.create_index(
            field_name="embedding",
            index_params=index_params
        )

    def add_texts(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]] | None = None
    ) -> List[str]:
        """텍스트와 임베딩 추가"""
        if len(texts) != len(embeddings):
            raise ValueError("texts and embeddings must have same length")

        if metadatas is None:
            metadatas = [{} for _ in texts]

        # ID 생성
        ids = [str(uuid.uuid4()) for _ in texts]

        # 데이터 삽입
        data = [
            ids,
            embeddings,
            texts,
            metadatas
        ]

        self.collection.insert(data)
        self.collection.flush()

        return ids

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Dict[str, Any] | None = None
    ) -> List[Dict[str, Any]]:
        """
        벡터 검색
        
        Args:
            query_embedding: 쿼리 임베딩 벡터
            top_k: 반환할 결과 수
            filters: 필터 조건 (MongoDB 스타일)
        
        Returns:
            검색 결과 리스트
        
        Examples:
            >>> # 기본 검색
            >>> results = client.search(embedding, top_k=5)
            
            >>> # 필터링 검색
            >>> results = client.search(
            ...     embedding,
            ...     top_k=5,
            ...     filters={
            ...         "metadata.category": "tech",
            ...         "metadata.page": {"$gte": 10}
            ...     }
            ... )
            
            >>> # OR 조건
            >>> results = client.search(
            ...     embedding,
            ...     filters={
            ...         "$or": [
            ...             {"metadata.category": "ml"},
            ...             {"metadata.category": "ai"}
            ...         ]
            ...     }
            ... )
        """
        # IndexOptimizer로 검색 파라미터 생성
        search_params = IndexOptimizer.create_search_params(
            index_type=self.index_type,
            metric_type=self.metric_type
        )

        # 필터 표현식 생성 (milvus-filter-expression 사용!)
        expr = None
        if filters:
            expr = to_expression(filters, field_prefix="metadata.")

        # 검색 실행
        results = self.collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["text", "metadata"]
        )

        if not results:
            return []

        # 결과 포맷팅
        formatted_results = []
        for hit in results[0]:  # type: ignore[index]
            formatted_results.append({
                "id": hit.id,
                "text": hit.entity.get("text"),
                "metadata": hit.entity.get("metadata", {}),
                "score": hit.distance
            })

        return formatted_results

    def delete(self, ids: List[str]) -> None:
        """문서 삭제"""
        expr = f'id in {ids}'
        self.collection.delete(expr)
        self.collection.flush()

    def count(self) -> int:
        """컬렉션 내 문서 수"""
        return self.collection.num_entities

    def delete_collection(self):
        """컬렉션 삭제"""
        if self.collection_manager.has_collection(self.collection_name):
            self.collection_manager.release_collection(self.collection_name)
            self.collection_manager.drop_collection(self.collection_name)

    def optimize_index(self, query_per_second: int = 100):
        """
        데이터 크기에 따라 인덱스 최적화

        Args:
            query_per_second: 초당 예상 쿼리 수
        """
        if not self.auto_optimize:
            return

        num_entities = self.collection.num_entities

        # IndexOptimizer로 최적 인덱스 추천
        recommended_index, recommended_metric = IndexOptimizer.recommend_index(
            num_entities=num_entities,
            query_per_second=query_per_second
        )

        # 인덱스가 변경되었으면 재생성
        if recommended_index != self.index_type or recommended_metric != self.metric_type:
            self.index_type = recommended_index
            self.metric_type = recommended_metric

            # 기존 인덱스 삭제
            self.collection.release()
            self.collection.drop_index()

            # 새 인덱스 생성
            self._create_index()
            self.collection.load()

    def get_index_info(self) -> Dict[str, Any]:
        """
        현재 인덱스 정보 조회

        Returns:
            인덱스 정보 딕셔너리
        """
        info: Dict[str, Any] = IndexOptimizer.get_index_info(self.index_type)
        info["current_type"] = self.index_type.value
        info["current_metric"] = self.metric_type.value
        info["num_entities"] = self.collection.num_entities
        return info

    def get_collection_info(self) -> Dict[str, Any]:
        """
        컬렉션 전체 정보 조회 (CollectionManager 사용)

        Returns:
            컬렉션 정보 딕셔너리
        """
        return self.collection_manager.get_collection_info(self.collection_name)

    def get_collection_stats(self) -> Dict[str, Any]:
        """
        컬렉션 통계 정보 조회 (CollectionManager 사용)

        Returns:
            통계 정보 딕셔너리
        """
        return self.collection_manager.get_collection_stats(self.collection_name)

    def close(self):
        """연결 종료"""
        try:
            connections.disconnect("default")
        except Exception:
            pass  # 이미 연결이 끊어진 경우 무시
