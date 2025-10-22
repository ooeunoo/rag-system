from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """글로벌 설정"""
 
    OPENAI_API_KEY: str

    MILVUS_HOST: str
    MILVUS_PORT: int

    CHROMA_PERSIST_DIR: str = "./data/chroma"
    

    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()