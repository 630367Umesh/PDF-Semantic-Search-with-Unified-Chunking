# advanced_chunking.py
"""
Advanced Chunking Algorithms for PDF Semantic Search
Prevents word splitting issues (e.g. "skill" -> "sk ill") and creates robust chunk IDs.
"""

import re
import hashlib
from typing import List, Dict
import numpy as np
from sentence_transformers import SentenceTransformer
from chunking_utils import ChunkingStrategy


class AdvancedChunking(ChunkingStrategy):
    """Advanced chunking with word boundary preservation and semantic coherence"""

    def __init__(self, model: SentenceTransformer, chunk_size: int = 1000,
                 overlap: int = 200, similarity_threshold: float = 0.6,
                 min_chunk_size: int = 100, max_chunk_size: int = 1500):
        super().__init__(chunk_size, overlap)
        self.model = model
        self.similarity_threshold = similarity_threshold
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

    def _clean_text(self, text: str) -> str:
        """Clean text to prevent word splitting issues and normalize whitespace."""
        if not text:
            return ""

        # Remove soft hyphens and zero-width spaces that break words
        text = text.replace('\u00AD', '')
        text = text.replace('\u200B', '')

        # Fix hyphenation at line breaks like "ski-\nll" or "sk-\nill"
        text = re.sub(r'([a-zA-Z])-\s*\n\s*([a-zA-Z])', r'\1\2', text)

        # Join words that were split across lines: 'sk\nill' -> 'skill'
        # But avoid joining legitimate line breaks inside paragraphs: do it only if a token split appears
        text = re.sub(r'(?<=\w)\s*\n\s*(?=\w)', ' ', text)

        # Replace multiple spaces/newlines with single spaces, but keep paragraph separators
        # First normalize CRLF to \n
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # Collapse sequences of spaces
        text = re.sub(r'[ \t]+', ' ', text)

        # Normalize repeated newlines to paragraph delimiters (two newlines)
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
        cleaned_paragraphs = []
        for p in paragraphs:
            # remove stray newlines inside paragraph (we already fixed word splits)
            p = ' '.join(line.strip() for line in p.split('\n') if line.strip())
            cleaned_paragraphs.append(p)

        return '\n\n'.join(cleaned_paragraphs).strip()

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences while preserving word boundaries"""
        # Basic sentence splitting — good for chunking. Keeps abbreviations relatively safe.
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', text)
        sentences = [self._clean_text(s) for s in sentences if s.strip()]
        return sentences

    def _find_word_boundary(self, text: str, position: int) -> int:
        """Find the nearest word boundary (backwards) to avoid splitting a word"""
        if position >= len(text):
            return len(text)
        for i in range(position, max(0, position - 150), -1):
            if text[i] in ' \n\t.,!?;:—-–()[]{}':
                return i + 1
        return position  # fallback

    def _create_semantic_chunks(self, sentences: List[str]) -> List[str]:
        """Create semantic chunks from sentences using centroid similarity"""
        if not sentences:
            return []

        embeddings = self.model.encode(sentences, show_progress_bar=False)
        chunks = []
        current_chunk = []
        current_embeddings = []

        def centroid():
            if not current_embeddings:
                return None
            return np.mean(np.vstack(current_embeddings), axis=0)

        def cosine(a, b):
            a_norm = a / (np.linalg.norm(a) + 1e-12)
            b_norm = b / (np.linalg.norm(b) + 1e-12)
            return float(np.dot(a_norm, b_norm))

        for sentence, emb in zip(sentences, embeddings):
            if not current_chunk:
                current_chunk.append(sentence)
                current_embeddings.append(emb)
                continue

            prospective = ' '.join(current_chunk + [sentence])
            if len(prospective) > self.max_chunk_size:
                # finalize
                chunks.append(' '.join(current_chunk))
                # start new chunk with optional overlap: include last sentence as overlap
                if self.overlap > 0:
                    overlap_text = current_chunk[-1] if current_chunk else ''
                    current_chunk = [overlap_text, sentence] if overlap_text else [sentence]
                    current_embeddings = [emb]
                else:
                    current_chunk = [sentence]
                    current_embeddings = [emb]
                continue

            cent = centroid()
            if cent is not None:
                sim = cosine(cent, emb)
                if sim < self.similarity_threshold and len(current_chunk) > 1:
                    # finalize current
                    chunks.append(' '.join(current_chunk))
                    if self.overlap > 0:
                        overlap_text = current_chunk[-1]
                        current_chunk = [overlap_text, sentence] if overlap_text else [sentence]
                        current_embeddings = [emb]
                    else:
                        current_chunk = [sentence]
                        current_embeddings = [emb]
                else:
                    current_chunk.append(sentence)
                    current_embeddings.append(emb)
            else:
                current_chunk.append(sentence)
                current_embeddings.append(emb)

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks

    def _create_fixed_size_chunks(self, text: str) -> List[str]:
        """Create fixed-size chunks while preserving word boundaries"""
        if len(text) <= self.chunk_size:
            return [text.strip()]

        chunks = []
        start = 0
        n = len(text)
        while start < n:
            end = start + self.chunk_size
            if end >= n:
                chunk = text[start:].strip()
                if chunk:
                    chunks.append(chunk)
                break

            boundary = self._find_word_boundary(text, end)
            if boundary - start < self.min_chunk_size:
                boundary = min(start + self.chunk_size, n)

            chunk = text[start:boundary].strip()
            if chunk:
                chunks.append(chunk)

            start = max(boundary - self.overlap, start + 1)
        return chunks

    def chunk_text(self, text: str) -> List[str]:
        """Main chunking method"""
        text = self._clean_text(text)
        if not text:
            return []

        if len(text) <= self.chunk_size:
            return [text]

        sentences = self._split_into_sentences(text)
        if not sentences:
            return []

        chunks = self._create_semantic_chunks(sentences)
        final_chunks = []
        for c in chunks:
            if len(c) <= self.max_chunk_size:
                final_chunks.append(c)
            else:
                final_chunks.extend(self._create_fixed_size_chunks(c))
        return final_chunks


class SmartChunking(ChunkingStrategy):
    """Smart chunking that chooses advanced or semantic based on text quality"""

    def __init__(self, model: SentenceTransformer, chunk_size: int = 1000,
                 overlap: int = 200, strategy: str = 'hybrid'):
        super().__init__(chunk_size, overlap)
        self.model = model
        self.advanced = AdvancedChunking(model, chunk_size, overlap)
        self.strategy = strategy

    def _detect_text_quality(self, text: str) -> str:
        hyphen_count = text.count('-\n') + text.count('\u00AD')
        line_break_count = text.count('\n')
        word_count = max(1, len(text.split()))
        if hyphen_count > 0.05 * word_count or line_break_count > 0.15 * word_count:
            return 'advanced'
        return 'semantic'

    def chunk_text(self, text: str) -> List[str]:
        if self.strategy == 'hybrid':
            q = self._detect_text_quality(text)
            if q == 'advanced':
                return self.advanced.chunk_text(text)
            else:
                sentences = self.advanced._split_into_sentences(text)
                return self.advanced._create_semantic_chunks(sentences)
        return self.advanced.chunk_text(text)


def create_advanced_chunks_with_ids(text: str, filename: str,
                                    model: SentenceTransformer,
                                    strategy: str = 'advanced',
                                    chunk_size: int = 1000,
                                    overlap: int = 200) -> List[Dict]:
    """Create chunks with stable IDs"""
    if strategy == 'advanced':
        chunker = AdvancedChunking(model, chunk_size, overlap)
    else:
        chunker = SmartChunking(model, chunk_size, overlap)

    raw_chunks = chunker.chunk_text(text)
    result = []
    clean_filename = filename.replace('.pdf', '').replace(' ', '_')[:80]
    for idx, chunk_text in enumerate(raw_chunks, 1):
        # short content hash to prevent collisions
        content_hash = hashlib.md5(chunk_text.encode('utf-8')).hexdigest()[:8]
        chunk_id = f"{clean_filename}_chunk_{idx:03d}_{content_hash}"
        result.append({
            'chunk_id': chunk_id,
            'text': chunk_text,
            'chunk_index': idx,
            'filename': filename,
            'strategy': strategy,
            'word_count': len(chunk_text.split()),
            'char_count': len(chunk_text)
        })
    return result


def validate_chunking_quality(chunks):
    issues = []
    total = len(chunks)
    for c in chunks:
        text = c['text']
        if re.search(r'\w+\s*\n\s*\w+', text):
            issues.append(f"Word-split detected in {c['chunk_id']}")
        if len(text) < 30:
            issues.append(f"Chunk too small: {c['chunk_id']}")
        if len(text) > 3000:
            issues.append(f"Chunk too large: {c['chunk_id']}")
    score = max(0, 100 - len(issues) * 5)
    avg_size = sum(len(c['text']) for c in chunks) / total if total else 0
    return {'total_chunks': total, 'issues': issues, 'quality_score': score, 'avg_chunk_size': avg_size}
