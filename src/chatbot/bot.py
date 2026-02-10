"""
ChatBot class for RAG system
"""
from __future__ import annotations
import logging
from typing import Dict, Any, List
from pathlib import Path
import os
from dotenv import load_dotenv

from src.retrieval.vector_store import VectorStore

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)


class ChatBot:
    """
    RAG-based chatbot for Japanese study materials
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize ChatBot
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.session_history: Dict[str, List[Dict]] = {}
        
        # Initialize vector store
        logger.info("Initializing vector store...")
        self.vector_store = VectorStore(
            persist_dir="./data/chroma_db",
            collection_name="documents"
        )
        
        # Check if documents are loaded
        doc_count = self.vector_store.count()
        if doc_count == 0:
            logger.warning("No documents in vector store! Run: python scripts/build_vector_db.py")
        else:
            logger.info(f"Vector store ready with {doc_count} documents")
        
        # Initialize LLM (optional - using simple template for now)
        self.use_openai = os.getenv("OPENAI_API_KEY") is not None
        if self.use_openai:
            try:
                from openai import OpenAI
                self.llm = OpenAI()
                logger.info("OpenAI LLM initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI: {e}")
                self.use_openai = False
        
        logger.info("ChatBot initialized")
    
    def _generate_answer_simple(self, question: str, context: str) -> str:
        """Generate answer using simple template (no LLM)"""
        return f"""Based on the retrieved documents:

{context}

---
Question: {question}

[Note: OpenAI API key not configured. Showing retrieved context only. 
To get AI-generated answers, set OPENAI_API_KEY in .env file]"""
    
    def _generate_answer_llm(self, question: str, context: str) -> str:
        """Generate answer using OpenAI LLM"""
        try:
            response = self.llm.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {
                        "role": "system",
                        "content": """You are a helpful Japanese study assistant. 
Answer questions based on the provided context from study materials.
If you don't know the answer from the context, say so.
You can respond in Japanese or English based on the question language."""
                    },
                    {
                        "role": "user",
                        "content": f"""Context from study materials:
{context}

Question: {question}

Please answer the question based on the context above."""
                    }
                ],
                temperature=0.7,
                max_tokens=500
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return self._generate_answer_simple(question, context)
    
    def query(
        self,
        question: str,
        session_id: str = "default",
        top_k: int = 3
    ) -> Dict[str, Any]:
        """
        Query the chatbot
        
        Args:
            question: User question
            session_id: Session identifier for history
            top_k: Number of documents to retrieve
            
        Returns:
            Dictionary with answer and metadata
        """
        # Get or create session history
        if session_id not in self.session_history:
            self.session_history[session_id] = []
        
        # Retrieve relevant documents
        logger.info(f"Searching for: {question}")
        retrieved_docs = self.vector_store.search(query=question, top_k=top_k)
        
        # Build context from retrieved documents
        context_parts = []
        sources = []
        
        for i, doc in enumerate(retrieved_docs, 1):
            context_parts.append(f"[Document {i}]\n{doc['text'][:500]}...")
            sources.append({
                "filename": doc["metadata"].get("filename", "Unknown"),
                "text_preview": doc["text"][:200] + "...",
                "distance": doc.get("distance")
            })
        
        context = "\n\n".join(context_parts)
        
        # Generate answer
        if self.use_openai and context:
            answer = self._generate_answer_llm(question, context)
        else:
            answer = self._generate_answer_simple(question, context) if context else "No relevant documents found."
        
        # Store in history
        self.session_history[session_id].append({
            "question": question,
            "answer": answer
        })
        
        return {
            "answer": answer,
            "question": question,
            "sources": sources,
            "session_id": session_id,
            "num_sources": len(sources)
        }
    
    def get_history(self, session_id: str = "default") -> List[Dict]:
        """Get conversation history for a session"""
        return self.session_history.get(session_id, [])
    
    def clear_history(self, session_id: str = "default") -> None:
        """Clear conversation history for a session"""
        if session_id in self.session_history:
            del self.session_history[session_id]
            logger.info(f"Cleared history for session: {session_id}")