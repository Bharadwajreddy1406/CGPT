# PDF Document Retrieval System
# This notebook handles querying the ingested PDF documents and retrieving relevant information with citations

import os
import json
from pathlib import Path
from datetime import datetime
import re

# Core libraries
import pandas as pd
import numpy as np

# Vector database 
import chromadb 

# Embedding model (same as used in ingestion)
from sentence_transformers import SentenceTransformer
import torch

# Text processing
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# For better text formatting
from textwrap import fill

import lmstudio as lms

class PDFRetrievalSystem:
    def __init__(self, vector_db_path="./vector_db", embedding_model="all-MiniLM-L6-v2"):
        """
        Initialize the PDF retrieval system
        
        Args:
            vector_db_path: Path to the vector database
            embedding_model: Same embedding model used during ingestion
        """
        self.vector_db_path = vector_db_path
        self.embedding_model_name = embedding_model
        
        # Initialize embedding model
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        self.embedding_model = SentenceTransformer(embedding_model)
        if device == "cuda":
            self.embedding_model = self.embedding_model.to(device)
        
        # Initialize ChromaDB
        try:
            print("i am just before connecting ")
            # print(chromadb.heartbeat())
            self.chroma_client = chromadb.PersistentClient(path=vector_db_path)
            print("✓ Connected to vector database")
        except Exception as e:
            raise Exception(f"Could not connect to vector database: {str(e)}")
        
        self.collection = None
    
    def load_collection(self, collection_name="pdf_documents"):
        """Load the collection from ChromaDB"""
        try:
            self.collection = self.chroma_client.get_collection(collection_name)
            count = self.collection.count()
            print(f"✓ Loaded collection '{collection_name}' with {count} documents")
            return True
        except Exception as e:
            print(f"Error loading collection: {str(e)}")
            return False
    
    def list_collections(self):
        """List all available collections"""
        collections = self.chroma_client.list_collections()
        print("Available collections:")
        for collection in collections:
            count = collection.count()
            print(f"  - {collection.name}: {count} documents")
        return collections
    
    def generate_query_embedding(self, query):
        """Generate embedding for search query"""
        return self.embedding_model.encode([query], convert_to_numpy=True)[0]
    
    def semantic_search(self, query, n_results=10, where=None):
        """
        Perform semantic search using vector similarity
        
        Args:
            query: Search query string
            n_results: Number of results to return
            where: Optional metadata filter
            
        Returns:
            dict: Search results with documents, metadata, and distances
        """
        if not self.collection:
            raise Exception("No collection loaded. Use load_collection() first.")
        
        # Generate query embedding
        query_embedding = self.generate_query_embedding(query)
        
        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            where=where
        )
        
        return results
    
    def keyword_search(self, query, documents, top_k=10):
        """
        Perform keyword-based search using TF-IDF
        
        Args:
            query: Search query
            documents: List of documents to search in
            top_k: Number of top results to return
            
        Returns:
            list: Indices of top matching documents
        """
        # Create TF-IDF vectors
        vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
        doc_vectors = vectorizer.fit_transform(documents + [query])
        
        # Calculate cosine similarity
        query_vector = doc_vectors[-1]
        doc_vectors = doc_vectors[:-1]
        similarities = cosine_similarity(query_vector, doc_vectors).flatten()
        
        # Get top k results
        top_indices = similarities.argsort()[-top_k:][::-1]
        return [(idx, similarities[idx]) for idx in top_indices if similarities[idx] > 0]
    
    def hybrid_search(self, query, n_results=10, semantic_weight=0.7, keyword_weight=0.3):
        """
        Combine semantic and keyword search for better results
        
        Args:
            query: Search query
            n_results: Number of results to return
            semantic_weight: Weight for semantic search scores
            keyword_weight: Weight for keyword search scores
            
        Returns:
            list: Ranked search results with combined scores
        """
        # Get semantic search results
        semantic_results = self.semantic_search(query, n_results * 2)  # Get more for ranking
        
        if not semantic_results['documents'][0]:
            return []
        
        documents = semantic_results['documents'][0]
        metadatas = semantic_results['metadatas'][0]
        distances = semantic_results['distances'][0]
        ids = semantic_results['ids'][0]
        
        # Convert distances to similarity scores (lower distance = higher similarity)
        semantic_scores = [1 / (1 + dist) for dist in distances]
        
        # Perform keyword search on the same documents
        keyword_results = self.keyword_search(query, documents, len(documents))
        keyword_score_dict = {i: score for i, score in keyword_results}
        
        # Combine scores
        combined_results = []
        for i in range(len(documents)):
            semantic_score = semantic_scores[i]
            keyword_score = keyword_score_dict.get(i, 0)
            
            # Normalize scores (simple min-max normalization)
            combined_score = (semantic_weight * semantic_score + 
                            keyword_weight * keyword_score)
            
            combined_results.append({
                'id': ids[i],
                'document': documents[i],
                'metadata': metadatas[i],
                'semantic_score': semantic_score,
                'keyword_score': keyword_score,
                'combined_score': combined_score,
                'distance': distances[i]
            })
        
        # Sort by combined score
        combined_results.sort(key=lambda x: x['combined_score'], reverse=True)
        
        return combined_results[:n_results]
    
    def format_search_results(self, results, query):
        """
        Format search results for display
        
        Args:
            results: Search results from hybrid_search
            query: Original search query
            
        Returns:
            str: Formatted results string
        """
        if not results:
            return f"No results found for query: '{query}'"
        
        output = [f"Search Results for: '{query}'"]
        output.append("=" * 60)
        
        for i, result in enumerate(results, 1):
            metadata = result['metadata']
            source = Path(metadata['source']).name
            page_info = f"Pages: {metadata.get('pages', 'Unknown')}"
            chunk_info = f"Chunk {metadata.get('chunk_id', 0) + 1}/{metadata.get('total_chunks', 1)}"
            
            # Highlight query terms in the document text
            highlighted_text = self.highlight_query_terms(result['document'], query)
            
            output.append(f"\n{i}. Source: {source}")
            output.append(f"   {page_info} | {chunk_info}")
            output.append(f"   Relevance Score: {result['combined_score']:.3f}")
            output.append(f"   Content Preview:")
            
            # Wrap text for better readability
            wrapped_text = fill(highlighted_text[:500] + "..." if len(highlighted_text) > 500 else highlighted_text, 
                               width=70, initial_indent="   ", subsequent_indent="   ")
            output.append(wrapped_text)
            output.append("-" * 60)
        
        return "\n".join(output)
    
    def highlight_query_terms(self, text, query, highlight_char="**"):
        """
        Highlight query terms in text
        
        Args:
            text: Text to highlight terms in
            query: Search query
            highlight_char: Character(s) to use for highlighting
            
        Returns:
            str: Text with highlighted query terms
        """
        # Split query into words and remove common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        query_words = [word.strip().lower() for word in query.split() if word.strip().lower() not in stop_words]
        
        highlighted_text = text
        for word in query_words:
            if len(word) > 2:  # Only highlight words longer than 2 characters
                pattern = re.compile(re.escape(word), re.IGNORECASE)
                highlighted_text = pattern.sub(f"{highlight_char}{word.upper()}{highlight_char}", highlighted_text)
        
        return highlighted_text
    
    def get_document_info(self, source_filter=None):
        """
        Get information about documents in the collection
        
        Args:
            source_filter: Optional filter for specific source documents
            
        Returns:
            pandas.DataFrame: Document information
        """
        if not self.collection:
            raise Exception("No collection loaded. Use load_collection() first.")
        
        # Get all documents
        all_results = self.collection.get()
        
        if not all_results['metadatas']:
            return pd.DataFrame()
        
        # Create DataFrame
        df_data = []
        for metadata in all_results['metadatas']:
            source = Path(metadata['source']).name
            if source_filter and source_filter.lower() not in source.lower():
                continue
                
            df_data.append({
                'source': source,
                'pages': metadata.get('pages', 0),
                'chunk_id': metadata.get('chunk_id', 0),
                'total_chunks': metadata.get('total_chunks', 0)
            })
        
        df = pd.DataFrame(df_data)
        
        if not df.empty:
            # Group by source to get summary
            summary = df.groupby('source').agg({
                'pages': 'first',
                'total_chunks': 'first'
            }).reset_index()
            summary = summary.sort_values('source')
            
            return summary
        
        return df
    
    def search(self, query, n_results=5, search_type="hybrid", show_detailed=True):
        """
        Main search function with multiple options
        
        Args:
            query: Search query
            n_results: Number of results to return
            search_type: "semantic", "hybrid" (default)
            show_detailed: Whether to show detailed formatted results
            
        Returns:
            tuple: (results, formatted_output)
        """
        if not self.collection:
            if not self.load_collection():
                return [], "Error: Could not load collection"
        
        print(f"Searching for: '{query}'")
        print(f"Search type: {search_type}")
        print("-" * 50)
        
        if search_type == "semantic":
            semantic_results = self.semantic_search(query, n_results)
            if semantic_results['documents'][0]:
                results = []
                for i in range(len(semantic_results['documents'][0])):
                    results.append({
                        'id': semantic_results['ids'][0][i],
                        'document': semantic_results['documents'][0][i],
                        'metadata': semantic_results['metadatas'][0][i],
                        'distance': semantic_results['distances'][0][i],
                        'combined_score': 1 / (1 + semantic_results['distances'][0][i])
                    })
            else:
                results = []
        else:  # hybrid
            results = self.hybrid_search(query, n_results)
        
        if show_detailed:
            formatted_output = self.format_search_results(results, query)
            print(formatted_output)
            return results, formatted_output
        else:
            return results, None
    
    def get_citation(self, result):
        """
        Generate a proper citation for a search result
        
        Args:
            result: Search result dictionary
            
        Returns:
            str: Formatted citation
        """
        metadata = result['metadata']
        source = Path(metadata['source']).name
        chunk_info = f"Chunk {metadata.get('chunk_id', 0) + 1}"
        
        return f"Source: {source}, {chunk_info}"
    
    def answer_question(self, question, context_length=3):
        """
        Answer a question using the most relevant documents
        
        Args:
            question: Question to answer
            context_length: Number of top results to use as context
            
        Returns:
            dict: Answer with citations and source documents
        """
        results, _ = self.search(question, n_results=context_length, show_detailed=False)
        
        if not results:
            return {
                'question': question,
                'answer': "No relevant information found in the documents.",
                'citations': [],
                'confidence': 0.0
            }
        
        # Combine top results as context
        context_parts = []
        citations = []
        
        for i, result in enumerate(results):
            context_parts.append(f"[{i+1}] {result['document']}")
            citations.append({
                'index': i+1,
                'citation': self.get_citation(result),
                'relevance_score': result['combined_score'],
                'content_preview': result['document'][:200] + "..."
            })
        
        context = "\n\n".join(context_parts)
        avg_confidence = sum(r['combined_score'] for r in results) / len(results)
        
        return {
            'question': question,
            'context': context,
            'citations': citations,
            'confidence': avg_confidence,
            'num_sources': len(results)
        }

# # Usage Example and Interactive Interface
# def interactive_search():
#     """Interactive search interface"""
#     # Initialize retrieval system
#     retrieval_system = PDFRetrievalSystem(
#         # vector_db_path="./chroma_db",
#         embedding_model="all-MiniLM-L6-v2"
#     )
    
#     # Load collection
#     if not retrieval_system.load_collection():
#         print("Could not load collection. Make sure you've run the ingestion notebook first.")
#         return
    
#     # Show document info
#     print("\nDocument Information:")
#     doc_info = retrieval_system.get_document_info()
#     if not doc_info.empty:
#         print(doc_info.to_string(index=False))
#     else:
#         print("No documents found.")
    
#     print("\n" + "="*60)
#     print("PDF Question-Answering System")
#     print("Type 'quit' to exit, 'info' to see document info")
#     print("="*60)
    
#     while True:
#         query = input("\nEnter your question: ").strip()
        
#         if query.lower() in ['quit', 'exit', 'q']:
#             print("Goodbye!")
#             break
        
#         if query.lower() == 'info':
#             doc_info = retrieval_system.get_document_info()
#             print("\nDocument Information:")
#             print(doc_info.to_string(index=False))
#             continue
        
#         if not query:
#             continue
        
#         # Perform search
#         try:
#             results, formatted_output = retrieval_system.search(
#                 query, 
#                 n_results=5, 
#                 search_type="hybrid",
#                 show_detailed=True
#             )
            
#             # Also show the structured answer
#             answer_data = retrieval_system.answer_question(query, context_length=3)
#             print(f"\n{'='*60}")
#             print("STRUCTURED ANSWER:")
#             print(f"Question: {answer_data['question']}")
#             print(f"Confidence: {answer_data['confidence']:.3f}")
#             print(f"Sources used: {answer_data['num_sources']}")
#             print("\nCitations:")
#             for citation in answer_data['citations']:
#                 print(f"  [{citation['index']}] {citation['citation']} (Score: {citation['relevance_score']:.3f})")
            
#         except Exception as e:
#             print(f"Error during search: {str(e)}")




def interactive_search():
    """Interactive RAG search interface"""
    # Initialize retrieval system
    retrieval_system = PDFRetrievalSystem(
        embedding_model="all-MiniLM-L6-v2"
    )
    
    # Load collection
    if not retrieval_system.load_collection():
        print("Could not load collection. Make sure you've run the ingestion notebook first.")
        return
    
    # Show document info
    print("\nDocument Information:")
    doc_info = retrieval_system.get_document_info()
    if not doc_info.empty:
        print(doc_info.to_string(index=False))
    else:
        print("No documents found.")
    
    print("\n" + "="*60)
    print("PDF Question-Answering System (RAG)")
    print("Type 'quit' to exit, 'info' to see document info")
    print("="*60)

    # Load LM Studio model
    model = lms.llm("lfm2-1.2b")   # Or whichever model you loaded in LM Studio

    while True:
        query = input("\nEnter your question: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if query.lower() == 'info':
            doc_info = retrieval_system.get_document_info()
            print("\nDocument Information:")
            print(doc_info.to_string(index=False))
            continue
        
        if not query:
            continue
        
        # Perform search
        try:
            results, formatted_output = retrieval_system.search(
                query, 
                n_results=5, 
                search_type="hybrid",
                show_detailed=True
            )
            
            # Also show the structured answer metadata
            answer_data = retrieval_system.answer_question(query, context_length=3)
            print(f"\n{'='*60}")
            print("STRUCTURED ANSWER:")
            print(f"Question: {answer_data['question']}")
            print(f"Confidence: {answer_data['confidence']:.3f}")
            print(f"Sources used: {answer_data['num_sources']}")
            print("\nCitations:")
            for citation in answer_data['citations']:
                print(f"  [{citation['index']}] {citation['citation']} (Score: {citation['relevance_score']:.3f})")

            
            # print(results[0])

            # breakpoint()
            # 🔹 Combine retrieved chunks into a context for the LLM
            retrieved_texts = "\n\n".join([doc["document"] for doc in results])


            # 🔹 Build a system prompt for RAG
            chat = lms.Chat(
                "You are a helpful assistant. Use ONLY the provided context to answer. "
                "If the answer cannot be found in the context, say you don't know. "
                "Always cite relevant passages."
            )
            
            chat.add_user_message(
                f"Question: {query}\n\nContext:\n{retrieved_texts}\n\nAnswer:"
            )

            # 🔹 Generate final LLM response
            llm_answer = model.respond(chat, config={"temperature": 0.4, "maxTokens": 300})
            
            print(f"\n{'='*60}")
            print("LLM-GENERATED ANSWER (RAG):")
            print(llm_answer)
            
        except Exception as e:
            print(f"Error during search: {str(e)}")


# Main execution
if __name__ == "__main__":
    interactive_search()