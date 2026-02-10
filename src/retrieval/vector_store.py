"""
Vector store for document retrieval using FAISS
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class VectorStore:
    """FAISS-based vector store for document retrieval"""
    
    def __init__(
        self,
        persist_dir: str = "./data/faiss_db",
        collection_name: str = "documents",
        model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    ):
        """Initialize vector store"""
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        
        self.index_path = self.persist_dir / f"{collection_name}.index"
        self.metadata_path = self.persist_dir / f"{collection_name}_metadata.pkl"
        
        # Load embedding model
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        
        # Load or create FAISS index
        if self.index_path.exists():
            logger.info("Loading existing FAISS index...")
            self.index = faiss.read_index(str(self.index_path))
            with open(self.metadata_path, "rb") as f:
                self.metadata = pickle.load(f)
        else:
            logger.info("Creating new FAISS index...")
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine
            self.metadata = {"texts": [], "metadatas": [], "ids": []}
        
        logger.info(f"VectorStore initialized with {self.count()} documents")
    
    def add_documents(self, parquet_path: str | Path) -> int:
        """Add documents from parquet file"""
        logger.info(f"Loading documents from {parquet_path}")
        df = pd.read_parquet(parquet_path)
        
        texts = df["text"].tolist()
        doc_ids = df["doc_id"].tolist()
        
        # Create metadata
        metadatas = []
        for _, row in df.iterrows():
            meta = {
                "source_path": row.get("source_path", ""),
                "filename": row.get("filename", ""),
                "page_count": str(row.get("page_count", "")),
                "text_len": str(row.get("text_len", 0))
            }
            metadatas.append(meta)
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} documents...")
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True  # For cosine similarity
        )
        
        # Add to FAISS index
        logger.info("Adding to FAISS index...")
        self.index.add(embeddings.astype('float32'))
        
        # Store metadata
        self.metadata["texts"].extend(texts)
        self.metadata["metadatas"].extend(metadatas)
        self.metadata["ids"].extend(doc_ids)
        
        # Save index and metadata
        self._save()
        
        logger.info(f"✅ Added {len(texts)} documents to vector store")
        return len(texts)
    
    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Search for relevant documents"""
        if self.count() == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype('float32')
        
        # Search
        distances, indices = self.index.search(query_embedding, top_k)
        
        # Format results
        documents = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.metadata["texts"]):
                doc = {
                    "text": self.metadata["texts"][idx],
                    "metadata": self.metadata["metadatas"][idx],
                    "distance": float(distances[0][i])
                }
                documents.append(doc)
        
        return documents
    
    def count(self) -> int:
        """Get number of documents"""
        return self.index.ntotal
    
    def reset(self) -> None:
        """Clear all documents"""
        self.index = faiss.IndexFlatIP(self.dimension)
        self.metadata = {"texts": [], "metadatas": [], "ids": []}
        self._save()
        logger.info("Vector store reset")
    
    def _save(self):
        """Save index and metadata to disk"""
        faiss.write_index(self.index, str(self.index_path))
        with open(self.metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)
        logger.info("Index and metadata saved")