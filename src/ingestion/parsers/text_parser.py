"""
Text parsing utilities
"""
from typing import List


def parse_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[str]:
    """
    Split text into chunks with overlap
    
    Args:
        text: Input text
        chunk_size: Maximum size of each chunk
        chunk_overlap: Number of characters to overlap between chunks
        
    Returns:
        List of text chunks
    """
    if not text or not text.strip():
        return []
    
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        
        # Try to break at sentence or word boundary
        if end < text_length:
            # Look for sentence end
            for delimiter in ['. ', '。', '\n\n', '\n']:
                last_delim = text.rfind(delimiter, start, end)
                if last_delim != -1:
                    end = last_delim + len(delimiter)
                    break
            else:
                # If no delimiter found, try word boundary
                last_space = text.rfind(' ', start, end)
                if last_space != -1:
                    end = last_space + 1
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        # Move start position with overlap
        start = end - chunk_overlap if end < text_length else text_length
    
    return chunks