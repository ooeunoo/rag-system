from config.settings import settings
from embeddings.models.sentence_transformer import SentenceTransformerEmbedding
from retrievers.advanced.multi_query_retriever import MultiQueryRetriever
from retrievers.dense_retriever import DenseRetriever
from vector_stores.chroma.client import ChromaClient
from utils.logger import setup_logger

logger = setup_logger(__name__)


def main(query):
    vector_store = ChromaClient(
        collection_name='documents',
        persist_directory='./vector_db/chroma',
    )
    embedding_model = SentenceTransformerEmbedding(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    retriever = DenseRetriever(
        vector_store=vector_store,
        embedding_model=embedding_model,
    )

    multi_query_retriever = MultiQueryRetriever(
        base_retriever=retriever,
        api_key=settings.OPENAI_API_KEY,
    )

    # 검색 수행
    results = multi_query_retriever.retrieve(query, top_k=5)

    logger.info(f"Found {len(results)} results")
    for i, doc in enumerate(results, 1):
        logger.info(f"\n--- Result {i} ---")
        logger.info(f"Score: {doc.get('score', 'N/A')}")
        logger.info(f"Text: {doc['text'][:200]}...")


if __name__ == "__main__":
    query = "2025년 8월의 국제 유가의 전망은?"
    main(query)