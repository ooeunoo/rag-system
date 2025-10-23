from typing import Any, Dict, List, Optional

from pipeline.base_pipeline import BasePipeline
from retrievers.base_retriever import BaseRetriever
from retrievers.rerankers.base_reranker import BaseReranker


class RetrievalPipeline(BasePipeline):
    """
    Retrieval Pipeline
    - Retrieves documents with retriever and optionally reranks with reranker
    """

    def __init__(
        self,
        retriever: BaseRetriever,
        reranker: Optional[BaseReranker] = None,
        top_k: int = 5,
        rerank_top_k: Optional[int] = None
    ):
        """
        Args:
            retriever: Document retriever
            reranker: Document reranker (optional)
            top_k: Number of documents for retriever to return
            rerank_top_k: Final number of documents for reranker to return (defaults to top_k)
        """
        self.retriever = retriever
        self.reranker = reranker
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k if rerank_top_k is not None else top_k

    def run(
        self,
        query: str,
        top_k: Optional[int] = None,
        rerank_top_k: Optional[int] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Retrieve and rerank documents

        Args:
            query: Search query
            top_k: Number of documents for retriever to return (None uses initialization value)
            rerank_top_k: Final number of documents for reranker to return (None uses initialization value)
            **kwargs: Additional parameters for retriever (e.g., filters)

        Returns:
            Retrieved document list
        """
        if not query:
            raise ValueError("query cannot be empty")

        # Set parameter defaults
        _top_k = top_k if top_k is not None else self.top_k
        _rerank_top_k = rerank_top_k if rerank_top_k is not None else self.rerank_top_k

        # Retrieval stage
        # If reranker exists, retrieve more documents (usually 2-3x)
        retrieval_k = _top_k if self.reranker is None else max(_top_k * 3, _rerank_top_k * 2)

        results = self.retriever.retrieve(
            query=query,
            top_k=retrieval_k,
            **kwargs
        )

        # Reranking stage (optional)
        if self.reranker is not None and results:
            results = self.reranker.rerank(
                query=query,
                documents=results
            )
            # Return only top k after reranking
            results = results[:_rerank_top_k]
        else:
            # Without reranker, return only top_k from retriever results
            results = results[:_top_k]

        return results
