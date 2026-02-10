"""
Build vector database from processed documents
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.vector_store import VectorStore
from src.utils.config import load_config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Build vector database"""
    logger.info("=" * 70)
    logger.info("Building Vector Database")
    logger.info("=" * 70)
    
    # Load config
    config = load_config("configs/data.yaml")
    
    # Get processed documents path
    processed_path = Path(config["output"]["processed_path"])
    
    if not processed_path.exists():
        logger.error(f"Processed documents not found: {processed_path}")
        logger.error("Please run pipeline first: python -m src.ingestion.pipeline --config configs/data.yaml")
        return
    
    # Initialize vector store
    vector_store = VectorStore()
    
    # Reset existing collection (optional)
    if vector_store.count() > 0:
        response = input(f"Vector store has {vector_store.count()} documents. Reset? (y/n): ")
        if response.lower() == 'y':
            vector_store.reset()
            logger.info("Vector store reset")
    
    # Add documents
    num_added = vector_store.add_documents(processed_path)
    
    logger.info("=" * 70)
    logger.info(f"✅ Vector database built successfully!")
    logger.info(f"   Total documents: {num_added}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()