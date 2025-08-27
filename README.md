# RAG Document Q&A System - Streamlit Application

A Streamlit-based web application for Retrieval Augmented Generation (RAG) that allows you to query your PDF documents using semantic search and LLM responses.

## Features

- 🗄️ **Vector Database Connection**: Connect to ChromaDB vector databases
- 🔍 **Hybrid Search**: Combines semantic and keyword search for better results
- 🤖 **LLM Integration**: Uses LM Studio for generating AI responses
- 📊 **Document Management**: View document information and statistics
- 🐛 **Debug Mode**: Detailed search metadata and query history
- 📚 **Citations**: Proper citations with relevance scores
- 🎛️ **Configurable Parameters**: Adjust search and LLM parameters

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Your Vector Database

Make sure you have already ingested your PDF documents into a ChromaDB vector database using the `retreiver.py` system.

### 3. Start LM Studio

1. Download and install [LM Studio](https://lmstudio.ai/)
2. Load a compatible model (e.g., lfm2-1.2b or any other model you prefer)
3. Make sure the local server is running

### 4. Run the Application

#### Option 1: Using the batch file (Windows)
```bash
run_app.bat
```

#### Option 2: Direct command
```bash
streamlit run streamlit_rag_app.py
```

## Usage Guide

### Initial Setup

1. **Connect to Database**:
   - Enter your vector database path (default: `./vector_db`)
   - Select the embedding model used during ingestion
   - Enter collection name (default: `pdf_documents`)
   - Click "Connect to Database"

2. **Load LLM Model**:
   - Enter the model name from LM Studio
   - Click "Load LLM Model"

### Querying Documents

1. **Enter Your Question**: Type your question in the text area
2. **Configure Settings** (optional):
   - Search type: Choose between "hybrid" or "semantic"
   - Number of results to retrieve
   - Context length for LLM
   - Temperature and max tokens for LLM response

3. **Get Results**: Click "Ask Question" to get:
   - AI-generated response based on your documents
   - Confidence score and sources used
   - Proper citations with relevance scores
   - Retrieved document previews (in debug mode)

### Debug Mode

Enable debug mode in the sidebar to see:
- Detailed search metadata and scores
- Search history with timestamps
- Document retrieval details
- Semantic and keyword search scores

## Configuration Options

### Search Settings
- **Search Type**: Hybrid (recommended) or semantic only
- **Number of Results**: How many documents to retrieve (1-20)
- **Context Length**: How many top results to send to LLM (1-10)

### LLM Parameters
- **Temperature**: Controls response randomness (0.0-1.0)
- **Max Tokens**: Maximum response length (50-1000)

### Debug Options
- **Enable Debug Mode**: Show detailed search information
- **Search History**: Track all queries with metadata
- **Clear History**: Reset search history

## File Structure

```
streamlit/
├── retreiver.py              # Original RAG system (do not modify)
├── streamlit_rag_app.py      # Main Streamlit application
├── requirements.txt          # Python dependencies
├── run_app.bat              # Windows launcher script
├── README.md                # This file
└── vector_db/               # Your ChromaDB database (if local)
```

## Troubleshooting

### Common Issues

1. **Import Error for streamlit**: Install dependencies with `pip install -r requirements.txt`

2. **Database Connection Failed**: 
   - Check if the database path is correct
   - Ensure the collection name matches your ingested data
   - Verify the embedding model matches the one used during ingestion

3. **LLM Model Loading Failed**:
   - Make sure LM Studio is running
   - Verify the model name is correct
   - Check if the model is properly loaded in LM Studio

4. **No Search Results**:
   - Try different search terms
   - Check if documents were properly ingested
   - Enable debug mode to see search details

### Performance Tips

- Use hybrid search for better results
- Adjust context length based on your needs (more context = better answers but slower)
- Lower temperature for more focused responses
- Use debug mode sparingly as it may slow down the interface

## Features in Detail

### Sidebar Controls
- **Database Configuration**: Set up vector database connection
- **LLM Settings**: Configure LM Studio model
- **Search Parameters**: Adjust retrieval settings
- **Debug Options**: Enable detailed logging and history

### Main Interface
- **Question Input**: Large text area for queries
- **AI Response**: Generated answer with confidence score
- **Citations**: Properly formatted source citations
- **Document Previews**: Expandable sections showing retrieved content

### Search History
- Tracks all queries with timestamps
- Shows confidence scores and result counts
- Can be cleared when needed

## Advanced Usage

### Custom Embedding Models
You can use different embedding models by selecting them in the sidebar. Make sure the model matches what was used during document ingestion.

### Multiple Collections
Change the collection name to switch between different document sets in the same database.

### Batch Queries
While not directly supported in the UI, you can modify the code to process multiple queries programmatically.

## License

This application is built on top of the existing RAG retrieval system and follows the same licensing terms.
