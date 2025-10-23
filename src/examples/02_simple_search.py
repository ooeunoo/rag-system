## TODO: 01_basic_indexing.py 작업을 선진행

from embeddings.models.sentence_transformer import SentenceTransformerEmbedding
from pipeline.retrieval import RetrievalPipeline
from retrievers.dense_retriever import DenseRetriever
from vector_stores.chroma.client import ChromaClient


def main(pdf_path: str, query: str):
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

    retriever_pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=None,
        top_k=5
    )

    results = retriever_pipeline.run(query=query)
    for i, result in enumerate(results):
        print("-----")
        print(f"Result {i+1}:")
        print(f"Document ID: {result['id']}")
        print(f"Score: {result['score']}")
        print(f"Content: {result['text']}\n")



if __name__ == "__main__":
    pdf_path = "src/data/documents/pdf/2025년_8월_경제전망보고서.pdf"
    query = "2025년 8월의 국제 유가의 전망은?"
    main(pdf_path, query)