"""Vector store implementation using ChromaDB."""

import logging
from typing import List, Dict, Optional
from chromadb import Client, Settings as ChromaSettings
from chromadb.config import Settings
import chromadb
from sentence_transformers import SentenceTransformer
from config import settings

logger = logging.getLogger(__name__)


class VectorStore:
    """Manages document embeddings and similarity search using ChromaDB."""
    
    def __init__(self):
        """Initialize ChromaDB client and embedding model."""
        self.embedding_model = SentenceTransformer(settings.embedding_model)
        
        # Create persistent ChromaDB client with telemetry disabled for Python 3.8 compatibility
        self.client = chromadb.PersistentClient(
            path=str(settings.chroma_path),
            settings=chromadb.Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name="ml_framework_docs",
            metadata={"description": "ML framework documentation and examples"}
        )
        
        logger.info(f"Initialized VectorStore with {self.collection.count()} documents")
    
    def add_documents(
        self,
        documents: List[str],
        metadatas: List[Dict],
        ids: List[str]
    ) -> None:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of document texts
            metadatas: List of metadata dicts for each document
            ids: List of unique IDs for each document
        """
        try:
            # Generate embeddings
            embeddings = self.embedding_model.encode(
                documents,
                show_progress_bar=True,
                convert_to_numpy=True
            ).tolist()
            
            # Add to ChromaDB
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids,
                embeddings=embeddings
            )
            
            logger.info(f"Added {len(documents)} documents to vector store")
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise
    
    def search(
        self,
        query: str,
        n_results: int = 5,
        framework_filter: Optional[str] = None
    ) -> Dict:
        """
        Search for similar documents.
        
        Args:
            query: Search query text
            n_results: Number of results to return
            framework_filter: Optional framework to filter by (pytorch, numpy, scipy, jax)
        
        Returns:
            Dictionary with documents, metadatas, and distances
        """
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode(
                query,
                convert_to_numpy=True
            ).tolist()
            
            # Build filter
            where = None
            if framework_filter:
                where = {"framework": framework_filter}
            
            # Search
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where
            )
            
            return {
                "documents": results["documents"][0] if results["documents"] else [],
                "metadatas": results["metadatas"][0] if results["metadatas"] else [],
                "distances": results["distances"][0] if results["distances"] else []
            }
        except Exception as e:
            logger.error(f"Error searching documents: {e}")
            return {"documents": [], "metadatas": [], "distances": []}
    
    def get_count(self) -> int:
        """Get total number of documents in the store."""
        return self.collection.count()
    
    def clear(self) -> None:
        """Clear all documents from the collection."""
        try:
            self.client.delete_collection("ml_framework_docs")
            self.collection = self.client.get_or_create_collection(
                name="ml_framework_docs",
                metadata={"description": "ML framework documentation and examples"}
            )
            logger.info("Cleared vector store")
        except Exception as e:
            logger.error(f"Error clearing vector store: {e}")
            raise


# Global vector store instance
vector_store = VectorStore()
