from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """글로벌 설정"""

    OPENAI_API_KEY: str = Field(..., description="OpenAI API 키")
    MILVUS_HOST: str = Field(..., description="Milvus 호스트 주소")
    MILVUS_PORT: int = Field(..., description="Milvus 포트 번호")
    CHROMA_PERSIST_DIR: str = Field(
        default="./data/chroma",
        description="ChromaDB 데이터 저장 경로"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )


@lru_cache
def get_settings() -> Settings:
    """설정 인스턴스를 반환 (캐싱됨)"""
    return Settings()  # type: ignore[call-arg]


# 편의를 위한 전역 인스턴스
settings = get_settings()
