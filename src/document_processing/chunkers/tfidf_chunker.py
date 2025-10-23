from typing import Any, Dict, List
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .base_chunker import BaseChunker

   
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class TFIDFChunker(BaseChunker):
    """TF-IFD 기반 청킹
    - 통계적 단어 중요도로 문장 유사도 계산
    - 주제 일관성 유지
    """
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        similarity_threshold: float = 0.3
    ):
        super().__init__(chunk_size, chunk_overlap)
        self.threshold = similarity_threshold


    def chunk(
        self,
        text: str,
        metadata: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        # 1. 문장 분리
        sentences = nltk.sent_tokenize(text)

        if len(sentences) == 0:
            return []
        
        if len(sentences) == 1:
            return [{
                "text": sentences[0],
                "metadata": {**(metadata or {}), "chunk_index": 0}
            }]

        
        # 2. TF-IDF 벡터화
        vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words="english"
        )
        tfidf_matrix = vectorizer.fit_transform(sentences)

        # 3. 문장 간 유사도 기반 청킹
        chunks = []
        current_chunk = [sentences[0]]
        current_size = len(sentences[0])

        for i in range(1, len(sentences)):
            # 이전 문장과 현재 문장의 유사도 체크
            similarity = cosine_similarity(
                tfidf_matrix[i-1:i],  # type: ignore[index]
                tfidf_matrix[i:i+1]   # type: ignore[index]
            )[0][0]

            # 유사하고 크기 제한이 안넘을 경우 같은 청크
            would_exceed = current_size + len(sentences[i]) > self.chunk_size

            if similarity > self.threshold and not would_exceed:
                current_chunk.append(sentences[i])
                current_size += len(sentences[i])
            else:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentences[i]]
                current_size = len(sentences[i])

            
        if current_chunk:
            chunks.append(" ".join(current_chunk))

        
        # 4. 형식 변환
        result = []
        for i, chunk_text in enumerate(chunks):
            result.append({
                "text": chunk_text,
                "metadata": {
                    **(metadata or {}),
                    "chunk_index": i,
                    "chunk_size": len(chunk_text),
                    "chunking_method": "tfidf"
                }
            })
            
        return result