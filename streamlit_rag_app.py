import streamlit as st
import os
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import re
from textwrap import fill

# Import the retrieval system
from retreiver import PDFRetrievalSystem
import lmstudio as lms

# Page configuration
st.set_page_config(
    page_title="Compliance GPT -- Q&A System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sidebar-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-bottom: 1rem;
    }
    .success-box {
        padding: 1rem;
        border-radius: 5px;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        margin: 1rem 0;
    }
    .error-box {
        padding: 1rem;
        border-radius: 5px;
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        margin: 1rem 0;
    }
    .info-box {
        padding: 1rem;
        border-radius: 5px;
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        color: #0c5460;
        margin: 1rem 0;
    }
    .citation-box {
        background-color: #f8f9fa !important;
        border-left: 4px solid #007bff !important;
        padding: 1rem !important;
        margin: 0.5rem 0 !important;
        border-radius: 0 5px 5px 0 !important;
        color: #333333 !important;
    }
    .citation-box strong {
        color: #007bff !important;
    }
    .citation-box small {
        color: #666666 !important;
    }
    .citation-box em {
        color: #555555 !important;
        font-style: italic;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if 'retrieval_system' not in st.session_state:
        st.session_state.retrieval_system = None
    if 'db_connected' not in st.session_state:
        st.session_state.db_connected = False
    if 'llm_model' not in st.session_state:
        st.session_state.llm_model = None
    if 'search_history' not in st.session_state:
        st.session_state.search_history = []
    if 'current_results' not in st.session_state:
        st.session_state.current_results = None

def connect_to_database(vector_db_path, embedding_model, collection_name):
    """Connect to the vector database using persistent client only"""
    try:
        with st.spinner("Connecting to persistent database..."):
            retrieval_system = PDFRetrievalSystem(
                vector_db_path=vector_db_path,
                embedding_model=embedding_model
            )
            
        with st.spinner("Loading collection..."):
            if retrieval_system.load_collection(collection_name):
                st.session_state.retrieval_system = retrieval_system
                st.session_state.db_connected = True
                return True, f"✅ Successfully connected to database at {vector_db_path}!"
            else:
                return False, "Failed to load collection. Check database path and collection name."
    except Exception as e:
        return False, f"❌ Connection failed: {str(e)}"

def load_llm_model(model_name):
    """Load LM Studio model"""
    try:
        with st.spinner(f"Loading LM Studio model: {model_name}..."):
            model = lms.llm(model_name)
            st.session_state.llm_model = model
            return True, f"Successfully loaded model: {model_name}"
    except Exception as e:
        return False, f"Error loading LLM model: {str(e)}"

def perform_rag_query(query, n_results, search_type, context_length, temperature, max_tokens):
    """Perform RAG query and generate response"""
    try:
        retrieval_system = st.session_state.retrieval_system
        llm_model = st.session_state.llm_model
        
        # Perform search
        with st.spinner("Searching documents..."):
            results, formatted_output = retrieval_system.search(
                query, 
                n_results=n_results, 
                search_type=search_type,
                show_detailed=False
            )
        
        if not results:
            return None, "No relevant documents found for your query.", [], 0.0
        
        # Get structured answer data
        answer_data = retrieval_system.answer_question(query, context_length=context_length)
        
        # Combine retrieved chunks for LLM context
        retrieved_texts = "\n\n".join([doc["document"] for doc in results[:context_length]])
        
        # Generate LLM response
        with st.spinner("Generating AI response..."):
            chat = lms.Chat(
                "You are a helpful assistant. Use ONLY the provided context to answer. "
                "If the answer cannot be found in the context, say you don't know. "
                "Always cite relevant passages using [1], [2], etc. format."
            )
            
            chat.add_user_message(
                f"Question: {query}\n\nContext:\n{retrieved_texts}\n\nAnswer:"
            )
            
            llm_answer = llm_model.respond(
                chat, 
                config={"temperature": temperature, "maxTokens": max_tokens}
            )
            
            # Extract only the content from the response
            if hasattr(llm_answer, 'content'):
                llm_answer = llm_answer.content
            elif isinstance(llm_answer, dict) and 'content' in llm_answer:
                llm_answer = llm_answer['content']
            elif hasattr(llm_answer, 'parsed'):
                llm_answer = llm_answer.parsed
        
        # Store search in history
        search_entry = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'query': query,
            'num_results': len(results),
            'confidence': answer_data['confidence'],
            'search_type': search_type
        }
        st.session_state.search_history.append(search_entry)
        
        return results, llm_answer, answer_data['citations'], answer_data['confidence']
        
    except Exception as e:
        return None, f"Error during query processing: {str(e)}", [], 0.0

def display_search_results(results, debug_mode):
    """Display search results with optional debug information"""
    if not results:
        return
        
    st.subheader("📋 Retrieved Documents")
    
    for i, result in enumerate(results, 1):
        with st.expander(f"Document {i}: {Path(result['metadata']['source']).name}"):
            metadata = result['metadata']
            
            # Basic information
            col1, col2, col3 = st.columns(3)
            with col1:
                st.write(f"**Pages:** {metadata.get('pages', 'Unknown')}")
            with col2:
                st.write(f"**Chunk:** {metadata.get('chunk_id', 0) + 1}/{metadata.get('total_chunks', 1)}")
            with col3:
                st.write(f"**Relevance:** {result['combined_score']:.3f}")
            
            # Content preview
            st.write("**Content:**")
            content = result['document']
            if len(content) > 500:
                content = content[:500] + "..."
            st.write(content)
            
            # Debug information
            if debug_mode:
                st.write("**🔍 Debug Information:**")
                debug_col1, debug_col2 = st.columns(2)
                with debug_col1:
                    st.write(f"Semantic Score: {result.get('semantic_score', 'N/A'):.4f}")
                    st.write(f"Distance: {result.get('distance', 'N/A'):.4f}")
                with debug_col2:
                    st.write(f"Keyword Score: {result.get('keyword_score', 'N/A'):.4f}")
                    st.write(f"Document ID: {result['id']}")

def display_citations(citations):
    """Display citations in a formatted way"""
    if not citations:
        return
        
    st.subheader("📚 Citations")
    for citation in citations:
        st.markdown(f"""
        <div class="citation-box">
            <strong>[{citation['index']}]</strong> {citation['citation']}<br>
            <small>Relevance Score: {citation['relevance_score']:.3f}</small><br>
            <em>{citation['content_preview']}</em>
        </div>
        """, unsafe_allow_html=True)

def main():
    """Main Streamlit application"""
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">📚 Compliance GPT -- Q&A System</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown('<h2 class="sidebar-header">⚙️ Configuration</h2>', unsafe_allow_html=True)
        
        # Database Connection Section
        st.subheader("🗄️ Vector Database")
        
        vector_db_path = st.text_input(
            "Database Path", 
            value="./vector_db",
            help="Path to your ChromaDB vector database"
        )
        
        embedding_model = st.selectbox(
            "Embedding Model",
            ["all-MiniLM-L6-v2", "all-mpnet-base-v2", "all-distilroberta-v1"],
            help="Choose the embedding model (must match the one used during ingestion)"
        )
        
        collection_name = st.text_input(
            "Collection Name",
            value="pdf_documents",
            help="Name of the collection in your vector database"
        )
        
        if st.button("🔗 Connect to Database", type="primary"):
            success, message = connect_to_database(vector_db_path, embedding_model, collection_name)
            if success:
                st.markdown(f'<div class="success-box">{message}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="error-box">{message}</div>', unsafe_allow_html=True)
        
        # Connection Status
        if st.session_state.db_connected:
            st.markdown('<div class="success-box">✅ Database Connected</div>', unsafe_allow_html=True)
            
            # Show document info
            if st.button("📊 Show Document Info"):
                try:
                    doc_info = st.session_state.retrieval_system.get_document_info()
                    if not doc_info.empty:
                        st.dataframe(doc_info, use_container_width=True)
                    else:
                        st.info("No documents found in the collection.")
                except Exception as e:
                    st.error(f"Error retrieving document info: {str(e)}")
        else:
            st.markdown('<div class="info-box">ℹ️ Please connect to database first</div>', unsafe_allow_html=True)
        
        st.divider()
        
        # LLM Configuration
        st.subheader("🤖 LLM Configuration")
        
        model_name = st.text_input(
            "LM Studio Model",
            value="lfm2-1.2b",
            help="Name of the model loaded in LM Studio"
        )
        
        if st.button("🚀 Load LLM Model"):
            success, message = load_llm_model(model_name)
            if success:
                st.markdown(f'<div class="success-box">{message}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="error-box">{message}</div>', unsafe_allow_html=True)
        
        # LLM Status
        if st.session_state.llm_model:
            st.markdown('<div class="success-box">✅ LLM Model Loaded</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="info-box">ℹ️ Please load LLM model</div>', unsafe_allow_html=True)
        
        st.divider()
        
        # Search Configuration
        st.subheader("🔍 Search Settings")
        
        search_type = st.selectbox(
            "Search Type",
            ["hybrid", "semantic"],
            help="Hybrid combines semantic and keyword search"
        )
        
        n_results = st.slider(
            "Number of Results",
            min_value=1,
            max_value=20,
            value=5,
            help="Number of documents to retrieve"
        )
        
        context_length = st.slider(
            "Context Length",
            min_value=1,
            max_value=10,
            value=3,
            help="Number of top results to use as context for LLM"
        )
        
        st.divider()
        
        # LLM Parameters
        st.subheader("🎛️ LLM Parameters")
        
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.4,
            step=0.1,
            help="Controls randomness in LLM response"
        )
        
        max_tokens = st.slider(
            "Max Tokens",
            min_value=50,
            max_value=1000,
            value=300,
            help="Maximum length of LLM response"
        )
        
        st.divider()
        
        # Debug Settings
        st.subheader("🐛 Debug Options")
        
        debug_mode = st.checkbox(
            "Enable Debug Mode",
            help="Show detailed search metadata and scores"
        )
        
        if debug_mode and st.session_state.search_history:
            st.subheader("📈 Search History")
            history_df = pd.DataFrame(st.session_state.search_history)
            st.dataframe(history_df, use_container_width=True)
        
        if st.button("🗑️ Clear History"):
            st.session_state.search_history = []
            st.success("Search history cleared!")
    
    # Main content area
    if not st.session_state.db_connected:
        st.markdown("""
        <div class="info-box">
            <h3>👋 Welcome to the Compliance GPT -- Q&A System!</h3>
            <p>To get started:</p>
            <ol>
                <li>Connect to your vector database using the sidebar</li>
                <li>Load an LLM model from LM Studio</li>
                <li>Enter your question below</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
        return
    
    if not st.session_state.llm_model:
        st.warning("⚠️ Please load an LLM model from the sidebar to generate AI responses.")
        return
    
    # Query input
    st.subheader("💬 Ask a Question")
    
    query = st.text_area(
        "Enter your question:",
        height=100,
        placeholder="Ask anything about your documents..."
    )
    
    col1, col2 = st.columns([1, 4])
    with col1:
        ask_button = st.button("🚀 Ask Question", type="primary")
    with col2:
        if st.session_state.search_history:
            st.write(f"Total queries: {len(st.session_state.search_history)}")
    
    # Process query
    if ask_button and query.strip():
        results, llm_response, citations, confidence = perform_rag_query(
            query, n_results, search_type, context_length, temperature, max_tokens
        )
        
        if results:
            # Display LLM Response
            st.subheader("🤖 AI Response")
            st.markdown(f"""
            <div class="success-box">
                <strong>Confidence Score:</strong> {confidence:.3f}/1.0<br>
                <strong>Sources Used:</strong> {len(results)}
            </div>
            """, unsafe_allow_html=True)
            
            st.write(llm_response)
            
            # Display citations
            display_citations(citations)
            
            # Display search results if debug mode is enabled
            if debug_mode:
                st.divider()
                display_search_results(results, debug_mode)
            
            # Store results for later use
            st.session_state.current_results = results
            
        else:
            st.markdown(f'<div class="error-box">{llm_response}</div>', unsafe_allow_html=True)
    
    elif ask_button:
        st.warning("Please enter a question!")
    
    # Display current results summary
    if st.session_state.current_results and not debug_mode:
        with st.expander(f"📋 View Retrieved Documents ({len(st.session_state.current_results)} found)"):
            display_search_results(st.session_state.current_results, debug_mode=False)

if __name__ == "__main__":
    main()
