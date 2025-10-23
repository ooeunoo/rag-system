from document_processing.chunkers.recursive_chunker import RecursiveChunker
from document_processing.parsers.pdf_parser import PDFParser
from embeddings.models.sentence_transformer import SentenceTransformerEmbedding
from pipeline.indexing import IndexingPipeline
from pipeline.retrieval import RetrievalPipeline
from retrievers.dense_retriever import DenseRetriever
from retrievers.rerankers.cross_encoder_reranker import CrossEncoderReranker
from vector_stores.chroma.client import ChromaClient


def main(path: str, query: str):
    # 초기화
    parser = PDFParser()
    chunker = RecursiveChunker(
        chunk_size=500,
        chunk_overlap=50
    )
    embedding_model = SentenceTransformerEmbedding(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )
    vector_store = ChromaClient(
        collection_name='documents',
        persist_directory='./vector_db/chroma',
    )
    retriever = DenseRetriever(
        vector_store=vector_store,
        embedding_model=embedding_model, 
    ) 
    reranker =  CrossEncoderReranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )

    # pipeline 
    indexing_pipeline = IndexingPipeline(
        embedding_model=embedding_model,
        vector_store=vector_store,
        batch_size=50,
        show_progress=True
    )
    retriever_pipeline = RetrievalPipeline(
        retriever=retriever,
        reranker=reranker,
        top_k=5
    )

    # 문서 파싱
    parsed_doc = parser.parse(path)
    texts, metadatas = parsed_doc["text"], parsed_doc["metadata"]

    # 청킹
    chunks = chunker.chunk(texts, metadatas)
    chunked_text = []
    chunked_metadata = []
    for chunk in chunks:
        chunked_text.append(chunk["text"])
        chunked_metadata.append(chunk["metadata"])
    
    # 인덱싱
    indexing_pipeline.run(
        texts=chunked_text,
        metadatas=chunked_metadata
    )

    # 검색 및 재정렬
    results = retriever_pipeline.run(query=query)
    for idx, doc in enumerate(results):
        print(f"Rank {idx + 1}: (Score: {doc['rerank_score']:.4f})\n{doc['text']}\n")

if __name__ == "__main__":
    pdf_path = "src/data/documents/pdf/2025년_8월_경제전망보고서.pdf"
    sample_query = "2025년 경제 전망은 어떠한가?"
    main(pdf_path, sample_query)