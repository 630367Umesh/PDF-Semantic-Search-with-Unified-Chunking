# pdf_to_milvus.py
#!/usr/bin/env python3
"""
Batch PDF processing -> chunking -> embeddings -> Milvus insertion
"""

import os
import json
from sentence_transformers import SentenceTransformer
from advanced_chunking import create_advanced_chunks_with_ids, validate_chunking_quality
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
import fitz
from datetime import datetime

# Config
EMBEDDING_MODEL = 'all-mpnet-base-v2'
CHUNKING_STRATEGY = 'advanced'
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
COLLECTION_NAME = 'pdf_chunks'
MILVUS_HOST = os.getenv('MILVUS_HOST', 'host.docker.internal')
MILVUS_PORT = os.getenv('MILVUS_PORT', '19530')
PDF_DIR = './pdfs'

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ''
    for page in doc:
        text += page.get_text()
    text = text.replace('-\n', '')
    paragraphs = []
    for block in text.split('\n\n'):
        cleaned = ' '.join(line.strip() for line in block.split('\n') if line.strip())
        if cleaned:
            paragraphs.append(cleaned)
    return '\n\n'.join(paragraphs)

def init_collection(collection_name, dim):
    """Initialize or return existing Milvus collection with schema and index"""
    connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
    # If collection exists, return it
    if utility.has_collection(collection_name):
        col = Collection(collection_name)
        # ensure index exists for 'embedding' field
        try:
            # create index only if none present
            if not col.has_index():
                index_params = {
                    "index_type": "IVF_FLAT",
                    "metric_type": "L2",
                    "params": {"nlist": 128}
                }
                col.create_index(field_name="embedding", index_params=index_params)
            col.load()
        except Exception:
            # ignore if index creation fails here
            col.load()
        return col

    # define schema
    fields = [
        FieldSchema(name='chunk_id', dtype=DataType.VARCHAR, max_length=256, is_primary=True, auto_id=False),
        FieldSchema(name='embedding', dtype=DataType.FLOAT_VECTOR, dim=dim),
        FieldSchema(name='text', dtype=DataType.VARCHAR, max_length=8192),
        FieldSchema(name='filename', dtype=DataType.VARCHAR, max_length=255),
        FieldSchema(name='chunk_index', dtype=DataType.INT64),
        FieldSchema(name='word_count', dtype=DataType.INT64),
        FieldSchema(name='char_count', dtype=DataType.INT64),
        FieldSchema(name='strategy', dtype=DataType.VARCHAR, max_length=50)
    ]
    schema = CollectionSchema(fields, description='PDF Chunks with Advanced Chunking')
    collection = Collection(name=collection_name, schema=schema)
    # create index
    index_params = {
        "index_type": "IVF_FLAT",
        "metric_type": "L2",
        "params": {"nlist": 128}
    }
    collection.create_index(field_name="embedding", index_params=index_params)
    collection.load()
    return collection

def process_single_pdf(pdf_path, model, collection):
    filename = os.path.basename(pdf_path)
    print(f"Processing {filename}")
    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        print(f"No text found in {filename}")
        return None

    chunk_data = create_advanced_chunks_with_ids(
        text, filename, model,
        strategy=CHUNKING_STRATEGY,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP
    )
    if not chunk_data:
        print(f"No chunks for {filename}")
        return None

    quality = validate_chunking_quality(chunk_data)
    chunk_texts = [c['text'] for c in chunk_data]
    embeddings = model.encode(chunk_texts, show_progress_bar=False)

    # Prepare columns for Milvus insert
    chunk_ids = [c['chunk_id'] for c in chunk_data]
    embeds = [emb.tolist() for emb in embeddings]
    texts = [c['text'] for c in chunk_data]
    filenames = [c['filename'] for c in chunk_data]
    indices = [c['chunk_index'] for c in chunk_data]
    word_counts = [c['word_count'] for c in chunk_data]
    char_counts = [c['char_count'] for c in chunk_data]
    strategies = [c.get('strategy', CHUNKING_STRATEGY) for c in chunk_data]

    if collection:
        collection.insert([chunk_ids, embeds, texts, filenames, indices, word_counts, char_counts, strategies])
        collection.flush()

    print(f"Inserted {len(chunk_ids)} chunks for {filename}; quality={quality['quality_score']}%")
    return {'filename': filename, 'chunk_count': len(chunk_ids), 'quality': quality}

def main():
    if not os.path.exists(PDF_DIR):
        print(f"PDF dir {PDF_DIR} missing")
        return

    pdf_files = [os.path.join(PDF_DIR, f) for f in os.listdir(PDF_DIR) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print("No PDFs found")
        return

    print("Loading model...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    dim = model.get_sentence_embedding_dimension()
    print(f"Model dim: {dim}")

    print("Initializing Milvus collection...")
    collection = None
    try:
        collection = init_collection(COLLECTION_NAME, dim)
        print("Milvus ready")
    except Exception as e:
        print(f"Warning: could not init Milvus: {e}")
        collection = None

    results = []
    for p in pdf_files:
        res = process_single_pdf(p, model, collection)
        if res:
            results.append(res)

    # save summary
    out = {
        'processed': results,
        'timestamp': datetime.now().isoformat()
    }
    fname = f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(fname, 'w') as f:
        json.dump(out, f, indent=2)
    print("Done. Summary saved to", fname)

if __name__ == '__main__':
    main()
