from typing import Any, Dict, List, Optional
import uuid
from elastic_transport import ObjectApiResponse
from elasticsearch import Elasticsearch


class ElasticsearchClient:
    """
    Elasticsearch Vector Store Client

    - Elasitcsearch 8.ㅌ의 dense_vector와 KNN search를 사용한 벡터 검색
    """

    def __init__(
        self,
        index_name: str,
        dimension: int,
        es_url: str,
        es_user: Optional[str] = None,
        es_password: Optional[str] = None,
        similarity: str = "cosine"
    ): 
        """
        Args:
            index_name: Elasticsearch 인덱스 이름
            dimension: 벡터 차원
            es_url: Elasticsearch URL
            es_user: 인증 사용자명 (선택)
            es_password: 인증 비밀번호 (선택)
            similarity: 유사도 메트릭 (cosine, dot_product, l2_norm)
        """
        if es_user and es_password:
            self.es = Elasticsearch(
                es_url,
                basic_auth=(es_user, es_password)
            )
        else:
            self.es = Elasticsearch(es_url)

        self.index_name = index_name
        self.dimension = dimension
        self.similarity = similarity


    def _create_index_if_not_exists(self):
        """인덱스 없으면 생성"""
        if not self.es.indices.exists(index=self.index_name):
            mappings = {
                "properties": {
                    "text": {"type": "text"},
                    "embedding": {
                        "type": "dense_vector",
                        "dims": self.dimension,
                        "index": True,
                        "similarity": self.similarity 
                    },
                    "metadata": {"type": "object", "enabled": True}
                }
            }
            self.es.indices.create(
                index=self.index_name,
                mappings=mappings
            )

    def add_texts(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        텍스트와 임베딩 추가
        """
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in texts]

        if metadatas is None:
            metadatas = [{} for _ in texts]

        operations = []
        for _, (text, embedding, metadata, doc_id) in enumerate(zip(texts, embeddings, metadatas, ids)):
            operations.append({"index": {"_index": self.index_name, "_id": doc_id}})
            operations.append({
                "text": text,
                "embedding": embedding,
                "metadata": metadata
            })

        if operations:
            self.es.bulk(operations=operations, refresh=True)

        return ids

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None 
    ) -> List[Dict[str, Any]]:
        """
        벡터 검색
        """

        # kNN 쿼리 
        knn_query = {
            "field" : "embedding",
            "query_vector": query_embedding,
            "k": top_k,
            "num_candidates": top_k * 10
        }

        # 필터 적용
        if filters:
            knn_query["filter"] = filters

        response = self.es.search(
            index=self.index_name,
            knn=knn_query,
            size=top_k
        )

        # 결과
        results = []
        for hit in response["hits"]["hits"]:
            results.append({
                "id": hit["_id"],
                "text": hit["_source"]["text"],
                "metadata": hit["_source"].get("metadata", {}),
                "score": hit["_score"]
            })

        return results

    def delete(self, ids: List[str]) -> None:
        operations = []
        for doc_id in ids:
            operations.append({"delete": {"_index": self.index_name, "_id": doc_id}})

        if operations:
            self.es.bulk(operations=operations, refresh=True)

    def delete_index(self) -> None:
        if self.es.indices.exists(index=self.index_name):
            self.es.indices.delete(index=self.index_name)

    def count(self) -> int:
        response = self.es.count(index=self.index_name)
        return response["count"]

    def get_index_info(self) -> ObjectApiResponse[Any]:
        return self.es.indices.get(index=self.index_name)