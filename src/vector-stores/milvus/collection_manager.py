"""Milvus Collection Manager - 컬렉션 관리 유틸리티"""

from typing import List, Dict, Any, Optional
from pymilvus import (
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility
)


class CollectionManager:
    """
    Milvus 컬렉션 관리 클래스
    컬렉션 생성, 삭제, 조회 등 관리 기능 제공

    Note:
        이 클래스는 연결을 생성하지 않습니다.
        사용하기 전에 pymilvus.connections.connect()로 연결을 먼저 생성해야 합니다.
    """

    def __init__(self, alias: str = "default"):
        """
        Args:
            alias: 사용할 연결 별칭 (기본값: "default")
        """
        self.alias = alias

    def list_collections(self) -> List[str]:
        """
        모든 컬렉션 목록 조회

        Returns:
            컬렉션 이름 리스트
        """
        return utility.list_collections()

    def has_collection(self, collection_name: str) -> bool:
        """
        컬렉션 존재 여부 확인

        Args:
            collection_name: 컬렉션 이름

        Returns:
            존재 여부
        """
        return utility.has_collection(collection_name)

    def create_collection(
        self,
        collection_name: str,
        dimension: int,
        description: str = "",
        additional_fields: Optional[List[FieldSchema]] = None
    ) -> Collection:
        """
        새로운 컬렉션 생성

        Args:
            collection_name: 컬렉션 이름
            dimension: 벡터 차원
            description: 컬렉션 설명
            additional_fields: 추가 필드 스키마 리스트

        Returns:
            생성된 Collection 객체
        """
        if self.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' already exists")

        # 기본 필드 정의
        fields = [
            FieldSchema(
                name="id",
                dtype=DataType.VARCHAR,
                is_primary=True,
                max_length=100
            ),
            FieldSchema(
                name="embedding",
                dtype=DataType.FLOAT_VECTOR,
                dim=dimension
            ),
            FieldSchema(
                name="text",
                dtype=DataType.VARCHAR,
                max_length=65535
            ),
            FieldSchema(
                name="metadata",
                dtype=DataType.JSON
            )
        ]

        # 추가 필드가 있으면 포함
        if additional_fields:
            fields.extend(additional_fields)

        schema = CollectionSchema(
            fields=fields,
            description=description or f"Vector store for {collection_name}"
        )

        collection = Collection(
            name=collection_name,
            schema=schema
        )

        return collection

    def drop_collection(self, collection_name: str) -> None:
        """
        컬렉션 삭제

        Args:
            collection_name: 삭제할 컬렉션 이름
        """
        if not self.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist")

        utility.drop_collection(collection_name)

    def get_collection_info(self, collection_name: str) -> Dict[str, Any]:
        """
        컬렉션 정보 조회

        Args:
            collection_name: 컬렉션 이름

        Returns:
            컬렉션 정보 딕셔너리
        """
        if not self.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist")

        collection = Collection(collection_name)

        # 스키마 정보 추출
        schema_info = {
            "description": collection.description,
            "fields": []
        }

        for field in collection.schema.fields:
            field_info = {
                "name": field.name,
                "type": str(field.dtype),
                "is_primary": field.is_primary
            }

            if field.dtype == DataType.FLOAT_VECTOR:
                field_info["dimension"] = field.params.get("dim")
            elif field.dtype == DataType.VARCHAR:
                field_info["max_length"] = field.params.get("max_length")

            schema_info["fields"].append(field_info)

        # 컬렉션 통계
        stats = {
            "name": collection_name,
            "num_entities": collection.num_entities,
            "schema": schema_info
        }

        # 인덱스 정보
        try:
            indexes = collection.indexes
            stats["indexes"] = [
                {
                    "field_name": idx.field_name,
                    "index_type": idx.params.get("index_type"),
                    "metric_type": idx.params.get("metric_type")
                }
                for idx in indexes
            ]
        except Exception:
            stats["indexes"] = []

        return stats

    def load_collection(self, collection_name: str) -> None:
        """
        컬렉션을 메모리에 로드

        Args:
            collection_name: 컬렉션 이름
        """
        if not self.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist")

        collection = Collection(collection_name)
        collection.load()

    def release_collection(self, collection_name: str) -> None:
        """
        컬렉션을 메모리에서 해제

        Args:
            collection_name: 컬렉션 이름
        """
        if not self.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist")

        collection = Collection(collection_name)
        collection.release()

    def rename_collection(self, old_name: str, new_name: str) -> None:
        """
        컬렉션 이름 변경

        Args:
            old_name: 기존 컬렉션 이름
            new_name: 새 컬렉션 이름
        """
        if not self.has_collection(old_name):
            raise ValueError(f"Collection '{old_name}' does not exist")

        if self.has_collection(new_name):
            raise ValueError(f"Collection '{new_name}' already exists")

        utility.rename_collection(old_name, new_name)

    def get_collection_stats(self, collection_name: str) -> Dict[str, Any]:
        """
        컬렉션 통계 정보 조회

        Args:
            collection_name: 컬렉션 이름

        Returns:
            통계 정보 딕셔너리
        """
        if not self.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist")

        collection = Collection(collection_name)

        return {
            "name": collection_name,
            "num_entities": collection.num_entities,
            "num_partitions": len(collection.partitions),
            "loaded": utility.load_state(collection_name).name == "Loaded"
        }

