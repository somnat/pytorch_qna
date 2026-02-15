"""RAG agent powered by Qwen-coder via Ollama."""

import logging
from typing import List, Dict, Optional
import ollama
from config import settings
from backend.vector_store import vector_store

logger = logging.getLogger(__name__)


class RAGAgent:
    """Retrieval-Augmented Generation agent for ML framework Q&A."""
    
    def __init__(self):
        """Initialize RAG agent with Ollama client."""
        self.client = ollama.Client(host=settings.ollama_base_url)
        self.model = settings.ollama_model
        self.conversation_history: List[Dict] = []
        
        # Verify Ollama connection and model availability
        try:
            response = self.client.list()
            if hasattr(response, 'models'):
                # Object-based response (newer ollama lib)
                model_names = [m.model for m in response.models]
            else:
                # Dictionary-based response (older ollama lib)
                model_names = [m.get('name') or m.get('model') for m in response.get('models', [])]
            if self.model not in model_names:
                logger.warning(
                    f"Model {self.model} not found. Available models: {model_names}. "
                    f"Please run 'ollama pull {self.model}'"
                )
        except Exception as e:
            logger.error(f"Error connecting to Ollama: {e}")
    
    def retrieve_context(
        self,
        query: str,
        framework_filter: Optional[str] = None,
        n_results: int = 5
    ) -> tuple[str, List[Dict]]:
        """
        Retrieve relevant context from vector store.
        
        Args:
            query: User query
            framework_filter: Optional framework to filter by
            n_results: Number of documents to retrieve
        
        Returns:
            Tuple of (formatted_context, source_metadatas)
        """
        results = vector_store.search(
            query=query,
            n_results=n_results,
            framework_filter=framework_filter
        )
        
        if not results['documents']:
            return "", []
        
        # Format context
        context_parts = []
        for i, (doc, metadata) in enumerate(zip(results['documents'], results['metadatas'])):
            context_parts.append(
                f"[Source {i+1}] {metadata.get('title', 'Unknown')}\n"
                f"Framework: {metadata.get('framework', 'unknown')}\n"
                f"Type: {metadata.get('type', 'unknown')}\n"
                f"Content: {doc}\n"
            )
        
        context = "\n---\n".join(context_parts)
        return context, results['metadatas']
    
    def generate_response(
        self,
        query: str,
        context: str,
        use_history: bool = True
    ) -> str:
        """
        Generate response using Qwen-coder via Ollama.
        
        Args:
            query: User query
            context: Retrieved context from documents
            use_history: Whether to use conversation history
        
        Returns:
            Generated response
        """
        # Build system prompt
        system_prompt = """You are an expert AI assistant specializing in PyTorch, NumPy, SciPy, and JAX frameworks. 
Your role is to help users understand and work with these ML/scientific computing frameworks.

When answering questions:
1. Provide accurate, code-focused answers based on the provided context
2. Include code examples when relevant
3. Cite your sources by mentioning which framework and documentation you're referencing
4. If the context doesn't contain relevant information, say so honestly
5. Be concise but thorough in explanations

Always prioritize correctness and clarity in your responses."""

        # Build user prompt with context
        user_prompt = f"""Based on the following documentation and examples, please answer the question.

CONTEXT:
{context}

QUESTION: {query}

Please provide a clear, accurate answer with code examples if applicable. Mention which framework(s) and sources you're referencing."""

        try:
            # Prepare messages
            messages = [
                {"role": "system", "content": system_prompt}
            ]
            
            # Add conversation history if enabled
            if use_history and self.conversation_history:
                messages.extend(self.conversation_history[-6:])  # Last 3 exchanges
            
            # Add current query
            messages.append({"role": "user", "content": user_prompt})
            
            # Generate response
            response = self.client.chat(
                model=self.model,
                messages=messages
            )
            
            answer = response['message']['content']
            
            # Update conversation history
            self.conversation_history.append({"role": "user", "content": query})
            self.conversation_history.append({"role": "assistant", "content": answer})
            
            return answer
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"I encountered an error while generating a response. Please make sure Ollama is running and the model '{self.model}' is available. Error: {str(e)}"
    
    def ask(
        self,
        query: str,
        framework_filter: Optional[str] = None
    ) -> Dict:
        """
        Answer a question using RAG.
        
        Args:
            query: User question
            framework_filter: Optional framework to filter by
        
        Returns:
            Dictionary with answer and sources
        """
        # Retrieve context
        context, sources = self.retrieve_context(query, framework_filter)
        
        if not context:
            return {
                "answer": "I couldn't find relevant information in the documentation. Could you rephrase your question or specify which framework you're asking about?",
                "sources": []
            }
        
        # Generate response
        answer = self.generate_response(query, context)
        
        # Format sources for response
        formatted_sources = []
        seen_urls = set()
        
        for source in sources:
            url = source.get('source_url', '')
            if url and url not in seen_urls:
                formatted_sources.append({
                    'title': source.get('title', 'Unknown'),
                    'url': url,
                    'framework': source.get('framework', 'unknown'),
                    'type': source.get('type', 'unknown')
                })
                seen_urls.add(url)
        
        return {
            "answer": answer,
            "sources": formatted_sources
        }
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
        logger.info("Cleared conversation history")


# Global agent instance
agent = RAGAgent()
