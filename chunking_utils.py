"""
Unified Chunking Utilities for PDF Semantic Search
Provides consistent chunking techniques and ID generation
"""

import hashlib
import uuid
from typing import List, Tuple, Dict
import numpy as np
from sentence_transformers import SentenceTransformer


class ChunkingStrategy:
    """Base class for chunking strategies"""
    
    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def create_chunk_id(self, filename: str, chunk_index: int, chunk_text: str) -> str:
        """Create a unique chunk ID based on filename, index, and content hash"""
        # Create content hash for uniqueness
        content_hash = hashlib.md5(chunk_text.encode('utf-8')).hexdigest()[:8]
        
        # Clean filename
        clean_filename = filename.replace('.pdf', '').replace(' ', '_')
        
        # Create chunk ID: filename_chunkIndex_contentHash
        chunk_id = f"{clean_filename}_chunk_{chunk_index:03d}_{content_hash}"
        return chunk_id
    
    def chunk_text(self, text: str) -> List[str]:
        """Override in subclasses"""
        raise NotImplementedError


class SemanticChunking(ChunkingStrategy):
    """Semantic chunking using embedding similarity"""
    
    def __init__(self, model: SentenceTransformer, chunk_size: int = 1000, 
                 overlap: int = 200, similarity_threshold: float = 0.6):
        super().__init__(chunk_size, overlap)
        self.model = model
        self.similarity_threshold = similarity_threshold
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors"""
        a_norm = a / (np.linalg.norm(a) + 1e-12)
        b_norm = b / (np.linalg.norm(b) + 1e-12)
        return float(np.dot(a_norm, b_norm))
    
    def chunk_text(self, text: str) -> List[str]:
        """Semantic chunking using embedding similarity"""
        # Split into paragraphs
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        if not paragraphs:
            return []
        
        # Generate embeddings for paragraphs
        para_embeddings = self.model.encode(paragraphs, show_progress_bar=False)
        
        chunks = []
        current_text_parts = []
        current_vecs = []
        
        def current_centroid():
            if not current_vecs:
                return None
            return np.mean(np.vstack(current_vecs), axis=0)
        
        for para, vec in zip(paragraphs, para_embeddings):
            if not current_text_parts:
                current_text_parts.append(para)
                current_vecs.append(vec)
                continue
            
            prospective_text = (" ".join(current_text_parts) + " " + para).strip()
            centroid = current_centroid()
            sim = self._cosine_similarity(centroid, vec)
            
            if len(prospective_text) > self.chunk_size or sim < self.similarity_threshold:
                # Finalize current chunk
                finalized = " ".join(current_text_parts).strip()
                if finalized:
                    chunks.append(finalized)
                
                # Start new chunk with overlap
                if self.overlap > 0 and len(finalized) > self.overlap:
                    overlap_text = finalized[-self.overlap:]
                    current_text_parts = [overlap_text, para]
                    current_vecs = [vec]
                else:
                    current_text_parts = [para]
                    current_vecs = [vec]
            else:
                current_text_parts.append(para)
                current_vecs.append(vec)
        
        # Flush last chunk
        if current_text_parts:
            finalized = " ".join(current_text_parts).strip()
            if finalized:
                chunks.append(finalized)
        
        return chunks


class FixedSizeChunking(ChunkingStrategy):
    """Fixed-size chunking with overlap"""
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into fixed-size chunks with overlap"""
        if len(text) <= self.chunk_size:
            return [text.strip()]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at word boundary
            if end < len(text):
                # Find last space before chunk_size
                last_space = text.rfind(' ', start, end)
                if last_space > start:
                    end = last_space
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.overlap if end - self.overlap > start else end
        
        return chunks


class ParagraphChunking(ChunkingStrategy):
    """Paragraph-based chunking"""
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text by paragraphs and group them into chunks"""
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        if not paragraphs:
            return []
        
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            # If adding this paragraph would exceed chunk_size, start new chunk
            if len(current_chunk) + len(para) + 1 > self.chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                # Add overlap
                if self.overlap > 0 and len(current_chunk) > self.overlap:
                    current_chunk = current_chunk[-self.overlap:] + " " + para
                else:
                    current_chunk = para
            else:
                current_chunk += (" " + para) if current_chunk else para
        
        # Add last chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks


def create_chunks_with_ids(text: str, filename: str, strategy: ChunkingStrategy) -> List[Dict]:
    """
    Create chunks with IDs using the specified strategy
    
    Args:
        text: Input text to chunk
        filename: Source filename for ID generation
        strategy: Chunking strategy to use
    
    Returns:
        List of dictionaries with 'chunk_id', 'text', and 'chunk_index'
    """
    chunks = strategy.chunk_text(text)
    result = []
    
    for idx, chunk_text in enumerate(chunks, 1):
        chunk_id = strategy.create_chunk_id(filename, idx, chunk_text)
        result.append({
            'chunk_id': chunk_id,
            'text': chunk_text,
            'chunk_index': idx,
            'filename': filename
        })
    
    return result


# Factory function for easy strategy selection
def get_chunking_strategy(strategy_name: str, model: SentenceTransformer = None, **kwargs) -> ChunkingStrategy:
    """
    Get a chunking strategy by name
    
    Args:
        strategy_name: 'semantic', 'fixed_size', or 'paragraph'
        model: SentenceTransformer model (required for semantic)
        **kwargs: Additional parameters for the strategy
    
    Returns:
        ChunkingStrategy instance
    """
    if strategy_name == 'semantic':
        if model is None:
            raise ValueError("Model is required for semantic chunking")
        return SemanticChunking(model, **kwargs)
    elif strategy_name == 'fixed_size':
        return FixedSizeChunking(**kwargs)
    elif strategy_name == 'paragraph':
        return ParagraphChunking(**kwargs)
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")
