import streamlit as st
import os
import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer
from pymilvus import connections, Collection
import tempfile
import uuid
import time
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from streamlit_option_menu import option_menu
import json
from chunking_utils import get_chunking_strategy, create_chunks_with_ids
from advanced_chunking import create_advanced_chunks_with_ids, validate_chunking_quality, AdvancedChunking, SmartChunking

# Page config
st.set_page_config(
    page_title="PDF Semantic Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Minimal, clean UI: Remove background colors and gradients, keep only subtle card borders and spacing
st.markdown("""
<style>
    .main-header {
        padding: 2rem 1rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: #222;
        font-weight: 700;
        font-size: 2.2rem;
        background: none;
        box-shadow: none;
    }
    .metric-card {
        padding: 1.2rem;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
        margin: 1rem 0;
        background: none;
        box-shadow: none;
    }
    .search-result {
        padding: 1.2rem;
        border-radius: 8px;
        margin: 1rem 0;
        border-left: 4px solid #0072e6;
        background: none;
        box-shadow: none;
    }
    .upload-section {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        border: 1px dashed #bdbdbd;
        background: none;
    }
    .stButton > button {
        background: #0072e6;
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background: #005bb5;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .stSelectbox > div > div {
        background-color: white;
        border-radius: 8px;
    }
    .stTextInput > div > div > input {
        border-radius: 8px;
        border: 1.5px solid #e0e0e0;
    }
    .stTextInput > div > div > input:focus {
        border-color: #0072e6;
        box-shadow: 0 0 0 0.1rem rgba(0,114,230,0.12);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'collection' not in st.session_state:
    st.session_state.collection = None
if 'search_results' not in st.session_state:
    st.session_state.search_results = []
if 'uploaded_files' not in st.session_state:
    st.session_state.uploaded_files = []

# Configuration
EMBEDDING_MODEL = 'all-mpnet-base-v2'
CHUNKING_STRATEGY = 'advanced'  # 'advanced', 'smart', 'semantic', 'fixed_size', or 'paragraph'
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MIN_CHUNK_SIZE = 100
MAX_CHUNK_SIZE = 1500
SIMILARITY_THRESHOLD = 0.6
COLLECTION_NAME = 'pdf_chunks'
MILVUS_HOST = os.getenv('MILVUS_HOST', 'host.docker.internal')
MILVUS_PORT = os.getenv('MILVUS_PORT', '19530')
MILVUS_USER = os.getenv('MILVUS_USER', None)
MILVUS_PASSWORD = os.getenv('MILVUS_PASSWORD', None)

def load_model():
    """Load the sentence transformer model"""
    if st.session_state.model is None:
        with st.spinner("Loading embedding model..."):
            st.session_state.model = SentenceTransformer(EMBEDDING_MODEL)
    return st.session_state.model

def connect_to_milvus():
    """Connect to Milvus and return the collection object"""
    try:
        connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
        collection = Collection(COLLECTION_NAME)
        collection.load()
        return collection
    except Exception as e:
        st.error(f"Failed to connect to Milvus: {e}")
        return None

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

def semantic_chunk_text(text, model, chunk_size=1000, overlap=200, similarity_threshold=0.6):
    """Semantic chunking using embedding similarity"""
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    if not paragraphs:
        return []

    para_embeddings = model.encode(paragraphs, show_progress_bar=False)
    chunks = []
    current_text_parts = []
    current_vecs = []

    def current_centroid():
        if not current_vecs:
            return None
        return np.mean(np.vstack(current_vecs), axis=0)

    def cosine_similarity(a, b):
        a_norm = a / (np.linalg.norm(a) + 1e-12)
        b_norm = b / (np.linalg.norm(b) + 1e-12)
        return float(np.dot(a_norm, b_norm))

    for para, vec in zip(paragraphs, para_embeddings):
        if not current_text_parts:
            current_text_parts.append(para)
            current_vecs.append(vec)
            continue

        prospective_text = (" ".join(current_text_parts) + " " + para).strip()
        centroid = current_centroid()
        sim = cosine_similarity(centroid, vec)

        if len(prospective_text) > chunk_size or sim < similarity_threshold:
            finalized = " ".join(current_text_parts).strip()
            if finalized:
                chunks.append(finalized)
            if overlap > 0 and len(finalized) > overlap:
                overlap_text = finalized[-overlap:]
                current_text_parts = [overlap_text, para]
                current_vecs = [vec]
            else:
                current_text_parts = [para]
                current_vecs = [vec]
        else:
            current_text_parts.append(para)
            current_vecs.append(vec)

    if current_text_parts:
        finalized = " ".join(current_text_parts).strip()
        if finalized:
            chunks.append(finalized)

    return chunks

def process_pdf_file(uploaded_file):
    """Process uploaded PDF file using advanced chunking strategy"""
    model = load_model()
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name
    
    try:
        # Extract text
        text = extract_text_from_pdf(tmp_file_path)
        if not text.strip():
            return None, "No text found in PDF"
        
        # Use advanced chunking for better word boundary preservation
        if CHUNKING_STRATEGY in ['advanced', 'smart']:
            chunk_data = create_advanced_chunks_with_ids(
                text, 
                uploaded_file.name, 
                model,
                strategy=CHUNKING_STRATEGY,
                chunk_size=CHUNK_SIZE,
                overlap=CHUNK_OVERLAP
            )
        else:
            # Fallback to original chunking
            strategy = get_chunking_strategy(
                CHUNKING_STRATEGY, 
                model=model, 
                chunk_size=CHUNK_SIZE, 
                overlap=CHUNK_OVERLAP
            )
            chunk_data = create_chunks_with_ids(text, uploaded_file.name, strategy)
        
        if not chunk_data:
            return None, "No chunks created from PDF"
        
        # Validate chunking quality
        quality_report = validate_chunking_quality(chunk_data)
        
        # Generate embeddings
        chunk_texts = [chunk['text'] for chunk in chunk_data]
        embeddings = model.encode(chunk_texts, show_progress_bar=False)
        
        # Prepare data for Milvus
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
        
        return data, quality_report
    except Exception as e:
        return None, f"Error processing PDF: {str(e)}"
    finally:
        os.unlink(tmp_file_path)

def search_similar_chunks(query, collection, model, top_k=10):
    """Search for similar chunks using semantic similarity"""
    try:
        # Generate query embedding
        query_embedding = model.encode([query], show_progress_bar=False)[0]
        
        # Search in Milvus
        search_params = {"metric_type": "L2", "params": {"nprobe": 10}}
        results = collection.search(
            data=[query_embedding.tolist()],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            output_fields=["text", "filename", "chunk_index"]
        )
        
        return results[0] if results else []
    except Exception as e:
        st.error(f"Search error: {str(e)}")
        return []

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🔍 PDF Semantic Search</h1>
        <p>Upload PDFs, search semantically, and discover relevant content instantly</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar navigation
    with st.sidebar:
        st.markdown("### 🎛️ Navigation")
        selected = option_menu(
            menu_title=None,
            options=["📁 Upload", "🔍 Search", "📊 Analytics", "⚙️ Settings"],
            icons=["upload", "search", "bar-chart", "gear"],
            menu_icon="cast",
            default_index=0,
            styles={
                "container": {"padding": "0!important", "background-color": "#fafafa"},
                "icon": {"color": "#667eea", "font-size": "18px"},
                "nav-link": {
                    "font-size": "16px",
                    "text-align": "left",
                    "margin": "0px",
                    "--hover-color": "#eee"
                },
                "nav-link-selected": {"background-color": "#667eea"},
            }
        )
    
    # Load model and connect to Milvus
    model = load_model()
    collection = connect_to_milvus()
    
    if selected == "📁 Upload":
        upload_page(model, collection)
    elif selected == "🔍 Search":
        search_page(model, collection)
    elif selected == "📊 Analytics":
        analytics_page(collection)
    elif selected == "⚙️ Settings":
        settings_page()

def upload_page(model, collection):
    """Upload and process PDF files with advanced chunking controls"""
    st.markdown("### 📁 Upload PDF Files")
    
    # Chunking configuration
    with st.expander("🔧 Advanced Chunking Settings", expanded=False):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            chunking_strategy = st.selectbox(
                "Chunking Strategy",
                ['advanced', 'smart', 'semantic', 'fixed_size', 'paragraph'],
                index=0,
                help="Advanced: Prevents word splitting, Smart: Auto-detects best method"
            )
        
        with col2:
            chunk_size = st.slider("Chunk Size", 500, 2000, 1000, 100, help="Target chunk size in characters")
        
        with col3:
            overlap = st.slider("Overlap", 50, 500, 200, 50, help="Overlap between chunks")
        
        col4, col5 = st.columns(2)
        with col4:
            similarity_threshold = st.slider("Similarity Threshold", 0.3, 0.9, 0.6, 0.1, help="Semantic similarity threshold")
        
        with col5:
            min_chunk_size = st.slider("Min Chunk Size", 50, 500, 100, 25, help="Minimum chunk size")
    
    # Upload section
    st.markdown('<div class="upload-section">', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=['pdf'],
        accept_multiple_files=True,
        help="Upload one or more PDF files to process and add to the search index"
    )
    st.markdown('</div>', unsafe_allow_html=True)
    
    if uploaded_files:
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            if st.button("🚀 Process Files", type="primary"):
                # Update global settings
                global CHUNKING_STRATEGY, CHUNK_SIZE, CHUNK_OVERLAP, SIMILARITY_THRESHOLD, MIN_CHUNK_SIZE
                CHUNKING_STRATEGY = chunking_strategy
                CHUNK_SIZE = chunk_size
                CHUNK_OVERLAP = overlap
                SIMILARITY_THRESHOLD = similarity_threshold
                MIN_CHUNK_SIZE = min_chunk_size
                
                process_files(uploaded_files, model, collection)
        
        with col2:
            if st.button("📋 View Uploaded Files"):
                view_uploaded_files()
        
        with col3:
            if st.button("🧪 Test Chunking"):
                test_chunking_quality(uploaded_files[0], model)
    
    # Display processing status
    if st.session_state.uploaded_files:
        st.markdown("### 📋 Recently Processed Files")
        for file_info in st.session_state.uploaded_files[-5:]:  # Show last 5
            quality_score = file_info.get('quality_score', 'N/A')
            st.markdown(f"""
            <div class="metric-card">
                <strong>📄 {file_info['filename']}</strong><br>
                <small>Chunks: {file_info['chunk_count']} | Quality: {quality_score}% | Processed: {file_info['timestamp']}</small>
            </div>
            """, unsafe_allow_html=True)

def test_chunking_quality(uploaded_file, model):
    """Test chunking quality for a single file"""
    with st.spinner(f"Testing chunking quality for {uploaded_file.name}..."):
        data, quality_report = process_pdf_file(uploaded_file)
        
        if data and quality_report:
            st.markdown("### 🧪 Chunking Quality Report")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Chunks", quality_report['total_chunks'])
            with col2:
                st.metric("Quality Score", f"{quality_report['quality_score']}%")
            with col3:
                st.metric("Avg Chunk Size", f"{quality_report['avg_chunk_size']:.0f} chars")
            with col4:
                st.metric("Issues Found", len(quality_report['issues']))
            
            if quality_report['issues']:
                st.warning("⚠️ Issues detected:")
                for issue in quality_report['issues'][:5]:  # Show first 5 issues
                    st.write(f"• {issue}")
                if len(quality_report['issues']) > 5:
                    st.write(f"... and {len(quality_report['issues']) - 5} more issues")
            else:
                st.success("✅ No chunking issues detected!")
            
            # Show sample chunks
            st.markdown("### 📄 Sample Chunks")
            for i, chunk in enumerate(data[:3]):  # Show first 3 chunks
                with st.expander(f"Chunk {i+1}: {chunk['chunk_id']}"):
                    st.write(f"**Words:** {chunk['word_count']} | **Chars:** {chunk['char_count']}")
                    st.write(chunk['text'][:500] + "..." if len(chunk['text']) > 500 else chunk['text'])
        else:
            st.error(f"❌ Failed to process {uploaded_file.name}")

def process_files(uploaded_files, model, collection):
    """Process uploaded PDF files with quality reporting"""
    if not collection:
        st.error("❌ Cannot connect to Milvus database. Please check your connection.")
        return
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    total_files = len(uploaded_files)
    processed_files = 0
    total_quality_score = 0
    
    for i, uploaded_file in enumerate(uploaded_files):
        status_text.text(f"Processing {uploaded_file.name}...")
        
        data, quality_report = process_pdf_file(uploaded_file)
        
        if isinstance(quality_report, str):  # Error case
            st.error(f"❌ Error processing {uploaded_file.name}: {quality_report}")
            continue
        
        if data:
            # Insert into Milvus
            try:
                chunk_ids = [d['chunk_id'] for d in data]
                embeddings = [d['embedding'] for d in data]
                texts = [d['text'] for d in data]
                
                collection.insert([chunk_ids, embeddings, texts])
                collection.flush()
                
                # Calculate quality score
                quality_score = quality_report['quality_score'] if quality_report else 0
                total_quality_score += quality_score
                
                # Update session state
                st.session_state.uploaded_files.append({
                    'filename': uploaded_file.name,
                    'chunk_count': len(data),
                    'quality_score': quality_score,
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
                
                processed_files += 1
                
                # Show success with quality info
                if quality_score >= 80:
                    st.success(f"✅ {uploaded_file.name}: {len(data)} chunks, Quality: {quality_score}%")
                elif quality_score >= 60:
                    st.warning(f"⚠️ {uploaded_file.name}: {len(data)} chunks, Quality: {quality_score}%")
                else:
                    st.error(f"❌ {uploaded_file.name}: {len(data)} chunks, Quality: {quality_score}%")
                
            except Exception as e:
                st.error(f"❌ Failed to insert {uploaded_file.name} into database: {str(e)}")
        
        progress_bar.progress((i + 1) / total_files)
    
    # Show overall quality summary
    avg_quality = total_quality_score / processed_files if processed_files > 0 else 0
    status_text.text(f"✅ Processing complete! {processed_files}/{total_files} files processed. Avg Quality: {avg_quality:.1f}%")
    progress_bar.empty()

def view_uploaded_files():
    """Display uploaded files information"""
    if not st.session_state.uploaded_files:
        st.info("No files processed yet.")
        return
    
    st.markdown("### 📋 Processed Files")
    for file_info in st.session_state.uploaded_files:
        with st.expander(f"📄 {file_info['filename']}"):
            st.write(f"**Chunks:** {file_info['chunk_count']}")
            st.write(f"**Processed:** {file_info['timestamp']}")

def search_page(model, collection):
    """Search interface"""
    st.markdown("### 🔍 Semantic Search")
    
    if not collection:
        st.error("❌ Cannot connect to Milvus database. Please check your connection.")
        return
    
    # Search input
    col1, col2 = st.columns([3, 1])
    
    with col1:
        query = st.text_input(
            "Enter your search query",
            placeholder="What are you looking for?",
            help="Search for content using natural language"
        )
    
    with col2:
        top_k = st.selectbox("Results", [5, 10, 20, 50], index=1)
    
    # Search button
    if st.button("🔍 Search", type="primary") and query:
        with st.spinner("Searching..."):
            results = search_similar_chunks(query, collection, model, top_k)
            
            if results:
                st.session_state.search_results = results
                display_search_results(results, query)
            else:
                st.warning("No results found. Try a different query.")

def display_search_results(results, query):
    """Display search results with enhanced information"""
    st.markdown(f"### 🎯 Search Results for: '{query}'")
    st.markdown(f"Found **{len(results)}** relevant chunks")
    
    # Show search quality metrics
    if results:
        avg_score = sum(1 / (1 + r.distance) for r in results) / len(results)
        st.info(f"Average Similarity Score: {avg_score:.3f}")
    
    for i, result in enumerate(results):
        distance = result.distance
        score = 1 / (1 + distance)  # Convert distance to similarity score
        entity = result.entity
        
        # Color code based on similarity score
        if score >= 0.8:
            color = "#28a745"  # Green
            quality = "Excellent"
        elif score >= 0.6:
            color = "#ffc107"  # Yellow
            quality = "Good"
        else:
            color = "#dc3545"  # Red
            quality = "Fair"
        
        # Highlight search terms in text
        text = entity.get('text', 'No text available')
        highlighted_text = highlight_search_terms(text, query)
        
        st.markdown(f"""
        <div class="search-result" style="border-left-color: {color};">
            <h4>📄 {entity.get('filename', 'Unknown')} - Chunk {entity.get('chunk_index', '?')}</h4>
            <p><strong>Similarity Score:</strong> {score:.3f} ({quality})</p>
            <p><strong>Words:</strong> {entity.get('word_count', 'N/A')} | <strong>Chars:</strong> {entity.get('char_count', 'N/A')}</p>
            <p>{highlighted_text}</p>
        </div>
        """, unsafe_allow_html=True)

def highlight_search_terms(text, query):
    """Highlight search terms in the text"""
    import re
    
    # Split query into words
    query_words = re.findall(r'\b\w+\b', query.lower())
    
    # Highlight each word
    highlighted_text = text
    for word in query_words:
        pattern = re.compile(re.escape(word), re.IGNORECASE)
        highlighted_text = pattern.sub(f'<mark style="background-color: yellow; padding: 2px 4px; border-radius: 3px;">{word}</mark>', highlighted_text)
    
    return highlighted_text

def analytics_page(collection):
    """Analytics and statistics"""
    st.markdown("### 📊 Analytics Dashboard")
    
    if not collection:
        st.error("❌ Cannot connect to Milvus database.")
        return
    
    try:
        # Get collection stats
        collection.load()
        stats = collection.get_stats()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("📚 Total Chunks", stats.get('row_count', 0))
        
        with col2:
            st.metric("🔍 Search Index", "Active" if collection.has_index() else "Inactive")
        
        with col3:
            st.metric("💾 Memory Usage", f"{stats.get('data_size', 0) / 1024 / 1024:.1f} MB")
        
        with col4:
            st.metric("⚡ Performance", "Optimized")
        
        # Search history chart
        if st.session_state.search_results:
            st.markdown("### 📈 Recent Search Performance")
            
            # Mock data for demonstration
            search_data = {
                'Query': ['AI', 'Machine Learning', 'Data Science', 'Python', 'Analytics'],
                'Results': [8, 12, 15, 6, 9],
                'Score': [0.85, 0.92, 0.78, 0.88, 0.91]
            }
            
            fig = px.bar(
                search_data, 
                x='Query', 
                y='Results',
                title="Search Results by Query",
                color='Score',
                color_continuous_scale='Viridis'
            )
            st.plotly_chart(fig, use_container_width=True)
        
    except Exception as e:
        st.error(f"Error loading analytics: {str(e)}")

def settings_page():
    """Settings and configuration"""
    st.markdown("### ⚙️ Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🔧 Model Configuration")
        st.info(f"**Current Model:** {EMBEDDING_MODEL}")
        st.info(f"**Model Dimension:** {st.session_state.model.get_sentence_embedding_dimension() if st.session_state.model else 'Not loaded'}")
        
        st.markdown("#### 📝 Chunking Strategy")
        st.info(f"**Current Strategy:** {CHUNKING_STRATEGY}")
        st.info(f"**Chunk Size:** {CHUNK_SIZE} characters")
        st.info(f"**Overlap:** {CHUNK_OVERLAP} characters")
        
        # Chunking strategy explanation
        st.markdown("#### 📋 Available Strategies")
        st.markdown("""
        - **Semantic**: Groups paragraphs by embedding similarity
        - **Fixed Size**: Splits text into fixed-size chunks
        - **Paragraph**: Groups paragraphs into chunks
        """)
        
        st.markdown("#### 🌐 Database Connection")
        st.info(f"**Host:** {MILVUS_HOST}")
        st.info(f"**Port:** {MILVUS_PORT}")
        st.info(f"**Collection:** {COLLECTION_NAME}")
    
    with col2:
        st.markdown("#### 📊 System Status")
        
        # Model status
        model_status = "✅ Loaded" if st.session_state.model else "❌ Not loaded"
        st.metric("Model Status", model_status)
        
        # Database status
        try:
            collection = connect_to_milvus()
            db_status = "✅ Connected" if collection else "❌ Disconnected"
        except:
            db_status = "❌ Error"
        st.metric("Database Status", db_status)
        
        # Files processed
        files_count = len(st.session_state.uploaded_files)
        st.metric("Files Processed", files_count)
        
        # Chunk ID format example
        st.markdown("#### 🆔 Chunk ID Format")
        st.code("filename_chunk_001_a1b2c3d4", language="text")
        st.markdown("Format: `filename_chunk_index_contentHash`")

if __name__ == "__main__":
    main()
