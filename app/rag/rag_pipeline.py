"""
RAG (Retrieval-Augmented Generation) Pipeline
Combines vector search with LLM generation for intelligent querying
"""
from typing import List, Dict, Optional
from app.database.vector_store import VectorStore
from app.llm.groq_client import GroqClient


class RAGPipeline:
    """RAG pipeline for medical notes querying"""
    
    def __init__(
        self,
        vector_store: VectorStore = None,
        groq_client: GroqClient = None,
        top_k: int = 5
    ):
        """
        Initialize RAG pipeline
        
        Args:
            vector_store: VectorStore instance
            groq_client: GroqClient instance
            top_k: Number of documents to retrieve
        """
        self.vector_store = vector_store or VectorStore()
        self.groq_client = groq_client or GroqClient()
        self.top_k = top_k
        
        self.system_prompt = """You are a helpful medical AI assistant with access to a database of clinical notes.

Your task is to answer questions based on the provided context from medical records.

Guidelines:
- Only use information from the provided context
- If the context doesn't contain enough information, say so
- Be precise and factual
- When mentioning patients, use their identifiers from the context
- Cite relevant information from the notes when applicable"""
    
    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        include_sources: bool = True
    ) -> Dict:
        """
        Query the RAG system
        
        Args:
            question: User's question
            top_k: Number of documents to retrieve (overrides default)
            include_sources: Whether to include source documents in response
            
        Returns:
            Dictionary with answer and optional sources
        """
        # Retrieve relevant documents
        k = top_k or self.top_k
        relevant_docs = self.vector_store.search(question, k=k)
        
        if not relevant_docs:
            return {
                "answer": "I don't have any relevant medical notes in the database to answer this question.",
                "sources": [],
                "question": question
            }
        
        # Build context from retrieved documents
        context = self._build_context(relevant_docs)
        
        # Generate answer using LLM
        prompt = f"""Based on the following medical notes context, please answer the question.

Context:
{context}

Question: {question}

Answer:"""
        
        answer = self.groq_client.generate(
            prompt=prompt,
            system_prompt=self.system_prompt,
            temperature=0.2
        )
        
        result = {
            "answer": answer,
            "question": question
        }
        
        if include_sources:
            result["sources"] = [
                {
                    "text": doc.get("text", "")[:200] + "...",
                    "score": doc.get("score", 0),
                    "metadata": {k: v for k, v in doc.items() if k not in ["text"]}
                }
                for doc in relevant_docs
            ]
        
        return result
    
    def _build_context(self, documents: List[Dict]) -> str:
        """
        Build context string from retrieved documents
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for i, doc in enumerate(documents, 1):
            text = doc.get("text", "")
            doc_id = doc.get("id", "unknown")
            
            context_parts.append(f"[Note {i} - ID: {doc_id}]\n{text}\n")
        
        return "\n".join(context_parts)
    
    def find_patients_with_condition(self, condition: str) -> Dict:
        """
        Find patients with a specific condition/diagnosis
        
        Args:
            condition: Condition or diagnosis to search for
            
        Returns:
            Dictionary with answer and patient list
        """
        question = f"Which patients had {condition}?"
        return self.query(question)
    
    def find_common_treatments(self, limit: int = 5) -> Dict:
        """
        Find most common treatments
        
        Args:
            limit: Number of treatments to return
            
        Returns:
            Dictionary with answer and treatment list
        """
        question = "What treatments were prescribed most frequently? List the most common ones."
        return self.query(question, top_k=limit * 2)
    
    def get_patient_history(self, patient_identifier: str) -> Dict:
        """
        Get medical history for a specific patient
        
        Args:
            patient_identifier: Patient name or ID
            
        Returns:
            Dictionary with patient history
        """
        question = f"What is the medical history for patient {patient_identifier}? Include all diagnoses, treatments, and follow-up information."
        return self.query(question)
    
    def analyze_trends(self, topic: str) -> Dict:
        """
        Analyze trends in medical notes
        
        Args:
            topic: Topic to analyze (e.g., "diabetes treatment", "hypertension")
            
        Returns:
            Dictionary with trend analysis
        """
        question = f"What trends or patterns do you see regarding {topic} in the medical notes?"
        return self.query(question, top_k=10)
    
    def conversational_query(
        self,
        question: str,
        conversation_history: List[Dict[str, str]] = None
    ) -> Dict:
        """
        Query with conversation history for follow-up questions
        
        Args:
            question: User's question
            conversation_history: Previous conversation messages
            
        Returns:
            Dictionary with answer and updated history
        """
        # Retrieve relevant documents
        relevant_docs = self.vector_store.search(question, k=self.top_k)
        
        if not relevant_docs:
            return {
                "answer": "I don't have any relevant medical notes in the database to answer this question.",
                "sources": [],
                "question": question
            }
        
        # Build context
        context = self._build_context(relevant_docs)
        
        # Build messages with history
        messages = []
        messages.append({
            "role": "system",
            "content": self.system_prompt
        })
        
        # Add context as system message
        messages.append({
            "role": "system",
            "content": f"Relevant medical notes context:\n{context}"
        })
        
        # Add conversation history
        if conversation_history:
            messages.extend(conversation_history)
        
        # Add current question
        messages.append({
            "role": "user",
            "content": question
        })
        
        # Generate answer
        answer = self.groq_client.chat(messages, temperature=0.2)
        
        # Update history
        new_history = (conversation_history or []).copy()
        new_history.append({"role": "user", "content": question})
        new_history.append({"role": "assistant", "content": answer})
        
        return {
            "answer": answer,
            "question": question,
            "conversation_history": new_history,
            "sources": [
                {
                    "text": doc.get("text", "")[:200] + "...",
                    "score": doc.get("score", 0)
                }
                for doc in relevant_docs
            ]
        }
