import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration settings."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False
    )
    
    # Ollama Configuration
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:1.5b"
    
    # ChromaDB Configuration
    chroma_persist_directory: str = "./data/chroma_db"
    
    # Application Configuration
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "info"
    
    # Data Ingestion Configuration
    max_chunk_size: int = 1000
    chunk_overlap: int = 200
    embedding_model: str = "all-MiniLM-L6-v2"
    
    # Paths
    @property
    def base_dir(self) -> Path:
        return Path(__file__).parent.absolute()
    
    @property
    def data_dir(self) -> Path:
        return self.base_dir / "data"
    
    @property
    def chroma_path(self) -> Path:
        return self.base_dir / self.chroma_persist_directory


# Global settings instance
settings = Settings()
