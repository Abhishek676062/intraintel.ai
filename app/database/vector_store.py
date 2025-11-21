"""
FAISS Vector Store for medical notes
Handles embedding generation, indexing, and semantic search
"""
import os
import pickle
import numpy as np
import faiss
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
from datetime import datetime


class VectorStore:
    """FAISS-based vector store for medical notes"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", index_path: str = "./vector_store"):
        """
        Initialize vector store
        
        Args:
            model_name: Name of the sentence transformer model
            index_path: Path to save/load the vector index
        """
        self.model_name = model_name
        self.index_path = index_path
        self.encoder = SentenceTransformer(model_name)
        self.dimension = 384  # Dimension for all-MiniLM-L6-v2
        
        # Initialize FAISS index
        self.index = faiss.IndexFlatL2(self.dimension)
        
        # Store metadata
        self.metadata = []
        self.id_to_text = {}
        self.current_id = 0
        
        # Create index directory if it doesn't exist
        os.makedirs(index_path, exist_ok=True)
        
        # Load existing index if available
        self._load_index()
    
    def add_document(self, text: str, metadata: Dict = None) -> int:
        """
        Add a document to the vector store
        
        Args:
            text: Document text
            metadata: Optional metadata dictionary
            
        Returns:
            Document ID
        """
        # Generate embedding
        embedding = self.encoder.encode([text])[0]
        
        # Add to FAISS index
        self.index.add(np.array([embedding], dtype=np.float32))
        
        # Store metadata
        doc_id = self.current_id
        self.id_to_text[doc_id] = text
        
        if metadata is None:
            metadata = {}
        
        metadata.update({
            "id": doc_id,
            "text": text,
            "added_at": datetime.utcnow().isoformat()
        })
        
        self.metadata.append(metadata)
        self.current_id += 1
        
        return doc_id
    
    def add_documents(self, texts: List[str], metadatas: List[Dict] = None) -> List[int]:
        """
        Add multiple documents to the vector store
        
        Args:
            texts: List of document texts
            metadatas: Optional list of metadata dictionaries
            
        Returns:
            List of document IDs
        """
        if metadatas is None:
            metadatas = [{}] * len(texts)
        
        doc_ids = []
        for text, metadata in zip(texts, metadatas):
            doc_id = self.add_document(text, metadata)
            doc_ids.append(doc_id)
        
        return doc_ids
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search for similar documents
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of search results with metadata and scores
        """
        if self.index.ntotal == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.encoder.encode([query])[0]
        
        # Search in FAISS
        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(
            np.array([query_embedding], dtype=np.float32), k
        )
        
        # Prepare results
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.metadata):
                result = self.metadata[idx].copy()
                result['score'] = float(1 / (1 + distance))  # Convert distance to similarity score
                result['rank'] = i + 1
                results.append(result)
        
        return results
    
    def keyword_search(self, keyword: str, case_sensitive: bool = False) -> List[Dict]:
        """
        Simple keyword-based search
        
        Args:
            keyword: Keyword to search for
            case_sensitive: Whether to perform case-sensitive search
            
        Returns:
            List of matching documents
        """
        results = []
        
        for metadata in self.metadata:
            text = metadata.get('text', '')
            
            if not case_sensitive:
                text = text.lower()
                keyword = keyword.lower()
            
            if keyword in text:
                results.append(metadata.copy())
        
        return results
    
    def get_document(self, doc_id: int) -> Dict:
        """
        Get a document by ID
        
        Args:
            doc_id: Document ID
            
        Returns:
            Document metadata
        """
        if doc_id < len(self.metadata):
            return self.metadata[doc_id].copy()
        return None
    
    def get_all_documents(self) -> List[Dict]:
        """
        Get all documents
        
        Returns:
            List of all documents with metadata
        """
        return [m.copy() for m in self.metadata]
    
    def save_index(self):
        """Save the FAISS index and metadata to disk"""
        # Save FAISS index
        index_file = os.path.join(self.index_path, "faiss.index")
        faiss.write_index(self.index, index_file)
        
        # Save metadata
        metadata_file = os.path.join(self.index_path, "metadata.pkl")
        with open(metadata_file, 'wb') as f:
            pickle.dump({
                'metadata': self.metadata,
                'id_to_text': self.id_to_text,
                'current_id': self.current_id
            }, f)
    
    def _load_index(self):
        """Load the FAISS index and metadata from disk"""
        index_file = os.path.join(self.index_path, "faiss.index")
        metadata_file = os.path.join(self.index_path, "metadata.pkl")
        
        if os.path.exists(index_file) and os.path.exists(metadata_file):
            # Load FAISS index
            self.index = faiss.read_index(index_file)
            
            # Load metadata
            with open(metadata_file, 'rb') as f:
                data = pickle.load(f)
                self.metadata = data['metadata']
                self.id_to_text = data['id_to_text']
                self.current_id = data['current_id']
    
    def clear(self):
        """Clear all documents from the vector store"""
        self.index = faiss.IndexFlatL2(self.dimension)
        self.metadata = []
        self.id_to_text = {}
        self.current_id = 0
    
    def get_stats(self) -> Dict:
        """
        Get vector store statistics
        
        Returns:
            Dictionary with statistics
        """
        return {
            "total_documents": self.index.ntotal,
            "dimension": self.dimension,
            "model": self.model_name,
            "index_path": self.index_path
        }
