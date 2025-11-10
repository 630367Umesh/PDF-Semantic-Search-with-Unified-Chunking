#!/usr/bin/env python3
"""
Batch Process 10 PDFs with Advanced Chunking
Processes all PDFs in the pdfs/ directory with quality validation
"""

import os
import sys
from sentence_transformers import SentenceTransformer
from advanced_chunking import create_advanced_chunks_with_ids, validate_chunking_quality
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType
import fitz  # PyMuPDF
from datetime import datetime
import json

# Configuration
EMBEDDING_MODEL = 'all-mpnet-base-v2'
CHUNKING_STRATEGY = 'advanced'  # Use advanced chunking to prevent word splitting
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MIN_CHUNK_SIZE = 100
MAX_CHUNK_SIZE = 1500
SIMILARITY_THRESHOLD = 0.6
COLLECTION_NAME = 'pdf_chunks'
MILVUS_HOST = 'host.docker.internal'
MILVUS_PORT = '19530'
PDF_DIR = './pdfs'

def extract_text_from_pdf(pdf_path):
    """Extract text from PDF with proper formatting"""
    doc = fitz.open(pdf_path)
    text = ''
    for page in doc:
        text += page.get_text()
    # Remove hyphenation at line breaks but preserve paragraph boundaries
    text = text.replace('-\n', '')
    # Normalize paragraph breaks
    paragraphs = []
    for block in text.split('\n\n'):
        cleaned = ' '.join(line.strip() for line in block.split('\n') if line.strip())
        if cleaned:
            paragraphs.append(cleaned)
    return '\n\n'.join(paragraphs)

def setup_milvus_collection(collection_name, dim):
    """Setup Milvus collection"""
    try:
        connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
        
        if collection_name in [c.name for c in Collection.list()]:
            collection = Collection(collection_name)
        else:
            fields = [
                FieldSchema(name='chunk_id', dtype=DataType.VARCHAR, max_length=64, is_primary=True, auto_id=False),
                FieldSchema(name='embedding', dtype=DataType.FLOAT_VECTOR, dim=dim),
                FieldSchema(name='text', dtype=DataType.VARCHAR, max_length=2048),
                FieldSchema(name='filename', dtype=DataType.VARCHAR, max_length=255),
                FieldSchema(name='chunk_index', dtype=DataType.INT64),
                FieldSchema(name='word_count', dtype=DataType.INT64),
                FieldSchema(name='char_count', dtype=DataType.INT64),
                FieldSchema(name='strategy', dtype=DataType.VARCHAR, max_length=50)
            ]
            schema = CollectionSchema(fields, description='PDF Chunks with Advanced Chunking')
            collection = Collection(collection_name, schema)
        
        collection.load()
        return collection
    except Exception as e:
        print(f"❌ Failed to connect to Milvus: {e}")
        return None

def process_single_pdf(pdf_path, model, collection):
    """Process a single PDF file"""
    filename = os.path.basename(pdf_path)
    print(f"📄 Processing: {filename}")
    
    try:
        # Extract text
        text = extract_text_from_pdf(pdf_path)
        if not text.strip():
            print(f"⚠️ No text found in {filename}")
            return None
        
        # Create chunks with advanced chunking
        chunk_data = create_advanced_chunks_with_ids(
            text, 
            filename, 
            model,
            strategy=CHUNKING_STRATEGY,
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP
        )
        
        if not chunk_data:
            print(f"⚠️ No chunks created from {filename}")
            return None
        
        # Validate chunking quality
        quality_report = validate_chunking_quality(chunk_data)
        
        # Generate embeddings
        chunk_texts = [chunk['text'] for chunk in chunk_data]
        embeddings = model.encode(chunk_texts, show_progress_bar=False)
        
        # Prepare data for Milvus======
        data = []
        for chunk_info, embedding in zip(chunk_data, embeddings):
            data.append({
                'chunk_id': chunk_info['chunk_id'],
                'embedding': embedding.tolist(),
                'text': chunk_info['text'],
                'filename': chunk_info['filename'],
                'chunk_index': chunk_info['chunk_index'],
                'word_count': chunk_info.get('word_count', len(chunk_info['text'].split())),
                'char_count': chunk_info.get('char_count', len(chunk_info['text'])),
                'strategy': chunk_info.get('strategy', CHUNKING_STRATEGY)
            })
        
        # Insert into Milvus
        if collection:
            chunk_ids = [d['chunk_id'] for d in data]
            embeddings = [d['embedding'] for d in data]
            texts = [d['text'] for d in data]
            filenames = [d['filename'] for d in data]
            chunk_indices = [d['chunk_index'] for d in data]
            word_counts = [d['word_count'] for d in data]
            char_counts = [d['char_count'] for d in data]
            strategies = [d['strategy'] for d in data]
            
            collection.insert([chunk_ids, embeddings, texts, filenames, chunk_indices, word_counts, char_counts, strategies])
            collection.flush()
        
        print(f"✅ {filename}: {len(data)} chunks, Quality: {quality_report['quality_score']}%")
        
        # Show quality issues if any
        if quality_report['issues']:
            print(f"⚠️ Issues in {filename}:")
            for issue in quality_report['issues'][:3]:  # Show first 3 issues
                print(f"  • {issue}")
            if len(quality_report['issues']) > 3:
                print(f"  ... and {len(quality_report['issues']) - 3} more issues")
        
        return {
            'filename': filename,
            'chunk_count': len(data),
            'quality_score': quality_report['quality_score'],
            'issues': quality_report['issues'],
            'avg_chunk_size': quality_report['avg_chunk_size']
        }
        
    except Exception as e:
        print(f"❌ Error processing {filename}: {e}")
        return None

def main():
    """Main batch processing function"""
    print("🚀 Starting Batch PDF Processing with Advanced Chunking")
    print("=" * 60)
    
    # Check if pdfs directory exists
    if not os.path.exists(PDF_DIR):
        print(f"❌ PDF directory '{PDF_DIR}' not found. Creating it...")
        os.makedirs(PDF_DIR)
        print(f"📁 Please add your PDF files to '{PDF_DIR}' and run again.")
        return
    
    # Get PDF files
    pdf_files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith('.pdf')]
    
    if not pdf_files:
        print(f"❌ No PDF files found in '{PDF_DIR}'")
        print(f"📁 Please add your PDF files to '{PDF_DIR}' and run again.")
        return
    
    print(f"📚 Found {len(pdf_files)} PDF files to process")
    
    # Load model
    print("🧠 Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"✅ Model loaded: {EMBEDDING_MODEL}")
    
    # Setup Milvus
    print("🗄️ Connecting to Milvus...")
    collection = setup_milvus_collection(COLLECTION_NAME, model.get_sentence_embedding_dimension())
    
    if collection:
        print("✅ Connected to Milvus")
    else:
        print("⚠️ Milvus not available, processing without database storage")
    
    # Process each PDF
    results = []
    total_chunks = 0
    total_quality = 0
    
    print("\n📄 Processing PDFs...")
    print("-" * 40)
    
    for i, pdf_file in enumerate(pdf_files, 1):
        pdf_path = os.path.join(PDF_DIR, pdf_file)
        result = process_single_pdf(pdf_path, model, collection)
        
        if result:
            results.append(result)
            total_chunks += result['chunk_count']
            total_quality += result['quality_score']
        
        print(f"Progress: {i}/{len(pdf_files)} files processed")
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 BATCH PROCESSING SUMMARY")
    print("=" * 60)
    
    if results:
        avg_quality = total_quality / len(results)
        print(f"✅ Successfully processed: {len(results)}/{len(pdf_files)} files")
        print(f"📄 Total chunks created: {total_chunks}")
        print(f"🎯 Average quality score: {avg_quality:.1f}%")
        
        # Quality breakdown
        excellent = sum(1 for r in results if r['quality_score'] >= 80)
        good = sum(1 for r in results if 60 <= r['quality_score'] < 80)
        poor = sum(1 for r in results if r['quality_score'] < 60)
        
        print(f"\n📈 Quality Breakdown:")
        print(f"  🟢 Excellent (≥80%): {excellent} files")
        print(f"  🟡 Good (60-79%): {good} files")
        print(f"  🔴 Poor (<60%): {poor} files")
        
        # Show files with issues
        files_with_issues = [r for r in results if r['issues']]
        if files_with_issues:
            print(f"\n⚠️ Files with chunking issues:")
            for result in files_with_issues:
                print(f"  • {result['filename']}: {len(result['issues'])} issues")
        
        # Save results to JSON
        results_file = f"batch_processing_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Results saved to: {results_file}")
        
    else:
        print("❌ No files were successfully processed")
    
    print("\n🎉 Batch processing complete!")
    print("🌐 You can now use the Streamlit UI to search your documents:")
    print("   streamlit run app.py --server.port=8501 --server.address=localhost")

if __name__ == "__main__":
    main()
