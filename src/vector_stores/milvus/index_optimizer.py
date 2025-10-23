"""Milvus Index Optimizer - 인덱스 최적화 유틸리티"""

from typing import Dict, Any, Tuple
from enum import Enum


class IndexType(Enum):
    """지원하는 인덱스 타입"""
    FLAT = "FLAT"
    IVF_FLAT = "IVF_FLAT"
    IVF_SQ8 = "IVF_SQ8"
    IVF_PQ = "IVF_PQ"
    HNSW = "HNSW"
    ANNOY = "ANNOY"


class MetricType(Enum):
    """거리 측정 타입"""
    L2 = "L2"           # 유클리드 거리
    IP = "IP"           # 내적 (코사인 유사도)
    COSINE = "COSINE"   # 코사인 유사도 (정규화)


class IndexOptimizer:
    """
    Milvus 인덱스 최적화 클래스
    데이터 크기와 사용 패턴에 따른 최적 인덱스 설정 제공
    """

    # 인덱스 타입별 특징
    INDEX_CHARACTERISTICS = {
        IndexType.FLAT: {
            "description": "정확도 100%, 선형 탐색",
            "best_for": "작은 데이터셋 (< 10K)",
            "memory": "낮음",
            "speed": "느림",
            "accuracy": "100%"
        },
        IndexType.IVF_FLAT: {
            "description": "양자화 없는 IVF, 균형잡힌 성능",
            "best_for": "중간 크기 데이터셋 (10K-1M)",
            "memory": "중간",
            "speed": "중간",
            "accuracy": "95-99%"
        },
        IndexType.IVF_SQ8: {
            "description": "스칼라 양자화, 메모리 효율적",
            "best_for": "메모리 제약이 있는 경우",
            "memory": "낮음",
            "speed": "중간",
            "accuracy": "90-95%"
        },
        IndexType.IVF_PQ: {
            "description": "Product Quantization, 높은 압축률",
            "best_for": "대용량 데이터 (> 1M)",
            "memory": "매우 낮음",
            "speed": "빠름",
            "accuracy": "85-95%"
        },
        IndexType.HNSW: {
            "description": "계층적 그래프, 최고 성능",
            "best_for": "고성능이 필요한 경우",
            "memory": "높음",
            "speed": "매우 빠름",
            "accuracy": "95-99%"
        },
        IndexType.ANNOY: {
            "description": "트리 기반, 메모리 매핑 지원",
            "best_for": "읽기 위주 워크로드",
            "memory": "중간",
            "speed": "빠름",
            "accuracy": "90-95%"
        }
    }

    @staticmethod
    def recommend_index(
        num_entities: int,
        query_per_second: int = 100,
        memory_constraint: bool = False,
        accuracy_priority: bool = False
    ) -> Tuple[IndexType, MetricType]:
        """
        데이터 특성에 따른 최적 인덱스 추천

        Args:
            num_entities: 데이터 개수
            query_per_second: 초당 쿼리 수
            memory_constraint: 메모리 제약 여부
            accuracy_priority: 정확도 우선 여부

        Returns:
            (추천 인덱스 타입, 추천 메트릭 타입)
        """
        # 작은 데이터셋
        if num_entities < 10000:
            return IndexType.FLAT, MetricType.IP

        # 메모리 제약이 있는 경우
        if memory_constraint:
            if num_entities > 1000000:
                return IndexType.IVF_PQ, MetricType.IP
            return IndexType.IVF_SQ8, MetricType.IP

        # 정확도 우선
        if accuracy_priority:
            if num_entities < 100000:
                return IndexType.IVF_FLAT, MetricType.IP
            return IndexType.HNSW, MetricType.IP

        # 중간 크기 데이터셋
        if num_entities < 1000000:
            if query_per_second > 1000:
                return IndexType.HNSW, MetricType.IP
            return IndexType.IVF_FLAT, MetricType.IP

        # 대용량 데이터셋
        if query_per_second > 1000:
            return IndexType.HNSW, MetricType.IP

        return IndexType.IVF_PQ, MetricType.IP

    @staticmethod
    def get_optimal_params(
        index_type: IndexType,
        num_entities: int,
        build_params: bool = True
    ) -> Dict[str, Any]:
        """
        인덱스 타입별 최적 파라미터 계산

        Args:
            index_type: 인덱스 타입
            num_entities: 데이터 개수
            build_params: True면 빌드 파라미터, False면 검색 파라미터

        Returns:
            파라미터 딕셔너리
        """
        if build_params:
            return IndexOptimizer._get_build_params(index_type, num_entities)
        return IndexOptimizer._get_search_params(index_type)

    @staticmethod
    def _get_build_params(index_type: IndexType, num_entities: int) -> Dict[str, Any]:
        """인덱스 빌드 파라미터"""
        if index_type == IndexType.FLAT:
            return {}

        if index_type in (IndexType.IVF_FLAT, IndexType.IVF_SQ8):
            # nlist: 클러스터 수 (일반적으로 sqrt(N) ~ 4*sqrt(N))
            nlist = min(16384, max(128, int(4 * (num_entities ** 0.5))))
            return {"nlist": nlist}

        if index_type == IndexType.IVF_PQ:
            nlist = min(16384, max(128, int(4 * (num_entities ** 0.5))))
            # m: subquantizer 수 (dimension의 약수여야 함)
            # 일반적으로 8, 16, 32, 64 중 선택
            m = 16
            nbits = 8  # 각 subvector를 인코딩하는 비트 수
            return {
                "nlist": nlist,
                "m": m,
                "nbits": nbits
            }

        if index_type == IndexType.HNSW:
            # M: 그래프 연결 수 (4-64, 일반적으로 16-32)
            # efConstruction: 빌드 시 탐색 크기 (100-500)
            if num_entities < 100000:
                M = 16
                efConstruction = 200
            elif num_entities < 1000000:
                M = 24
                efConstruction = 300
            else:
                M = 32
                efConstruction = 400

            return {
                "M": M,
                "efConstruction": efConstruction
            }

        if index_type == IndexType.ANNOY:
            # n_trees: 트리 개수 (많을수록 정확하지만 느림)
            n_trees = min(256, max(8, int(num_entities ** 0.25)))
            return {"n_trees": n_trees}

        return {}

    @staticmethod
    def _get_search_params(index_type: IndexType) -> Dict[str, Any]:
        """검색 파라미터"""
        if index_type == IndexType.FLAT:
            return {}

        if index_type in (IndexType.IVF_FLAT, IndexType.IVF_SQ8, IndexType.IVF_PQ):
            # nprobe: 검색할 클러스터 수 (높을수록 정확하지만 느림)
            return {"nprobe": 10}

        if index_type == IndexType.HNSW:
            # ef: 검색 시 탐색 크기 (높을수록 정확하지만 느림)
            return {"ef": 200}

        if index_type == IndexType.ANNOY:
            # search_k: 검색할 노드 수
            return {"search_k": 100}

        return {}

    @staticmethod
    def create_index_params(
        index_type: IndexType,
        metric_type: MetricType,
        num_entities: int
    ) -> Dict[str, Any]:
        """
        완전한 인덱스 파라미터 생성

        Args:
            index_type: 인덱스 타입
            metric_type: 메트릭 타입
            num_entities: 데이터 개수

        Returns:
            인덱스 생성용 파라미터 딕셔너리
        """
        params: Dict[str, Any] = {
            "index_type": index_type.value,
            "metric_type": metric_type.value
        }

        build_params = IndexOptimizer._get_build_params(index_type, num_entities)
        if build_params:
            params["params"] = build_params

        return params

    @staticmethod
    def create_search_params(
        index_type: IndexType,
        metric_type: MetricType
    ) -> Dict[str, Any]:
        """
        검색용 파라미터 생성

        Args:
            index_type: 인덱스 타입
            metric_type: 메트릭 타입

        Returns:
            검색용 파라미터 딕셔너리
        """
        params: Dict[str, Any] = {
            "metric_type": metric_type.value
        }

        search_params = IndexOptimizer._get_search_params(index_type)
        if search_params:
            params["params"] = search_params

        return params

    @staticmethod
    def get_index_info(index_type: IndexType) -> Dict[str, Any]:
        """
        인덱스 타입 정보 조회

        Args:
            index_type: 인덱스 타입

        Returns:
            인덱스 특성 정보
        """
        return IndexOptimizer.INDEX_CHARACTERISTICS.get(index_type, {})

    @staticmethod
    def compare_indexes() -> Dict[IndexType, Dict[str, str]]:
        """
        모든 인덱스 타입 비교 정보 반환

        Returns:
            인덱스 타입별 특성 딕셔너리
        """
        return IndexOptimizer.INDEX_CHARACTERISTICS
