from document_processing.chunkers.recursive_chunker import RecursiveChunker
from document_processing.parsers.pdf_parser import PDFParser
from embeddings.models.sentence_transformer import SentenceTransformerEmbedding
from pipeline.indexing import IndexingPipeline
from utils.logger import setup_logger
from vector_stores.chroma.client import ChromaClient

logger = setup_logger(__name__)


def main(path: str):
    # 초기화 (PDF 파서, 청커, 임베딩 모델, 벡터 스토어, 인덱싱 파이프라인)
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
    indexing_pipeline = IndexingPipeline(
        embedding_model=embedding_model,
        vector_store=vector_store,
        batch_size=50,
        show_progress=True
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
    doc_ids = indexing_pipeline.run(
        texts=chunked_text,
        metadatas=chunked_metadata
    ) 
    logger.info(f"Indexed document IDs: {doc_ids}")        



if __name__ == "__main__":
    pdf_path = "src/data/documents/pdf/2025년_8월_경제전망보고서.pdf"
    main(pdf_path)