"""Document processing and chunking for RAG."""

import logging
import hashlib
from typing import List, Dict, Tuple
import re
from config import settings

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Processes and chunks documents for vector storage."""
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None
    ):
        """
        Initialize document processor.
        
        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size or settings.max_chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Raw text to clean
        
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove excessive newlines
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        return text.strip()
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into chunks with overlap.
        
        Args:
            text: Text to chunk
        
        Returns:
            List of text chunks
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # If not at the end, try to break at a sentence or paragraph
            if end < len(text):
                # Look for sentence endings
                for delimiter in ['\n\n', '\n', '. ', '! ', '? ']:
                    last_delim = text[start:end].rfind(delimiter)
                    if last_delim > self.chunk_size // 2:  # Don't break too early
                        end = start + last_delim + len(delimiter)
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.chunk_overlap
        
        return chunks
    
    def process_document(
        self,
        doc_data: Dict,
        framework: str
    ) -> List[Dict]:
        """
        Process a document into chunks with metadata.
        
        Args:
            doc_data: Document data dictionary with 'content', 'title', 'url', 'type'
            framework: Framework name (pytorch, numpy, scipy, jax)
        
        Returns:
            List of chunk dictionaries with metadata
        """
        content = doc_data.get('content', '')
        if not content:
            return []
        
        # Clean the content
        cleaned_content = self.clean_text(content)
        
        # Chunk the content
        chunks = self.chunk_text(cleaned_content)
        
        # Create chunk documents with metadata
        processed_chunks = []
        for i, chunk in enumerate(chunks):
            # Generate unique ID
            chunk_id = hashlib.md5(
                f"{doc_data['url']}_{i}".encode()
            ).hexdigest()
            
            metadata = {
                'framework': framework,
                'source_url': doc_data.get('url', ''),
                'title': doc_data.get('title', ''),
                'type': doc_data.get('type', 'unknown'),
                'chunk_index': i,
                'total_chunks': len(chunks)
            }
            
            # Add GitHub-specific metadata if available
            if 'stars' in doc_data:
                metadata['stars'] = doc_data['stars']
            if 'description' in doc_data:
                metadata['repo_description'] = doc_data['description']
            
            processed_chunks.append({
                'id': chunk_id,
                'content': chunk,
                'metadata': metadata
            })
        
        logger.info(f"Processed document '{doc_data.get('title', 'Unknown')}' into {len(chunks)} chunks")
        return processed_chunks
    
    def process_documents(
        self,
        documents: List[Dict],
        framework: str
    ) -> Tuple[List[str], List[Dict], List[str]]:
        """
        Process multiple documents.
        
        Args:
            documents: List of document dictionaries
            framework: Framework name
        
        Returns:
            Tuple of (contents, metadatas, ids) for vector store
        """
        all_contents = []
        all_metadatas = []
        all_ids = []
        
        for doc in documents:
            chunks = self.process_document(doc, framework)
            for chunk in chunks:
                all_contents.append(chunk['content'])
                all_metadatas.append(chunk['metadata'])
                all_ids.append(chunk['id'])
        
        logger.info(f"Processed {len(documents)} documents into {len(all_contents)} total chunks")
        return all_contents, all_metadatas, all_ids


# Global document processor instance
document_processor = DocumentProcessor()
