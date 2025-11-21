"""
Main FastAPI Application
Medical Notes RAG System with OCR, Summarization, and Chatbot
"""
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Optional
import os
import json
from datetime import datetime

from app.ocr.test_ocr import TestOCR
from app.database.vector_store import VectorStore
from app.llm.groq_client import GroqClient
from app.processors.summarizer import ClinicalSummarizer
from app.rag.rag_pipeline import RAGPipeline

# Initialize FastAPI app
app = FastAPI(
    title="Medical Notes RAG System",
    description="API for digitizing, summarizing, and querying medical notes using RAG",
    version="1.0.0"
)

# Initialize components
ocr = TestOCR()
vector_store = VectorStore()
groq_client = GroqClient()
summarizer = ClinicalSummarizer(groq_client)
rag_pipeline = RAGPipeline(vector_store, groq_client)

# Pydantic models for request/response
class NoteText(BaseModel):
    text: str
    metadata: Optional[Dict] = {}

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 5
    include_sources: Optional[bool] = True

class ConversationalQueryRequest(BaseModel):
    question: str
    conversation_history: Optional[List[Dict[str, str]]] = None

class SummarizeRequest(BaseModel):
    notes: List[str]


# ============================================================================
# TASK 1: Handwritten Notes Digitization & Indexing Endpoints
# ============================================================================

@app.get("/", tags=["General"])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Medical Notes RAG System API",
        "version": "1.0.0",
        "docs": "/docs",
        "tasks": {
            "task_1": "OCR & Indexing - /notes/upload, /notes/search",
            "task_2": "Summarization - /notes/summarize",
            "task_3": "RAG Chatbot - /chatbot/query, /chatbot/conversational",
            "task_4": "Deployment - Docker support included"
        }
    }

@app.post("/notes/upload", tags=["Task 1: OCR & Indexing"])
async def upload_note(file: UploadFile = File(...)):
    """
    Upload and digitize a handwritten note (simulated OCR)
    
    - Extracts text from uploaded file
    - Stores in FAISS vector database
    - Returns extracted text and document ID
    """
    try:
        # Read file content
        content = await file.read()
        text_content = content.decode('utf-8')
        
        # Extract text using OCR
        ocr_result = ocr.extract_text_from_content(text_content, file.filename)
        
        # Add to vector store
        doc_id = vector_store.add_document(
            text=ocr_result['text'],
            metadata={
                'file_name': file.filename,
                'extracted_at': ocr_result['extracted_at'],
                'confidence': ocr_result['confidence']
            }
        )
        
        # Save vector store
        vector_store.save_index()
        
        return {
            "status": "success",
            "document_id": doc_id,
            "file_name": file.filename,
            "extracted_text": ocr_result['text'],
            "confidence": ocr_result['confidence'],
            "message": "Note uploaded and indexed successfully"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/notes/upload-text", tags=["Task 1: OCR & Indexing"])
async def upload_note_text(note: NoteText):
    """
    Upload note as plain text (alternative to file upload)
    
    - Accepts text directly
    - Stores in FAISS vector database
    - Returns document ID
    """
    try:
        # Add to vector store
        doc_id = vector_store.add_document(
            text=note.text,
            metadata=note.metadata
        )
        
        # Save vector store
        vector_store.save_index()
        
        return {
            "status": "success",
            "document_id": doc_id,
            "message": "Note uploaded and indexed successfully"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/notes/search", tags=["Task 1: OCR & Indexing"])
async def search_notes(
    keyword: str = Query(..., description="Keyword to search for"),
    semantic: bool = Query(False, description="Use semantic search instead of keyword search"),
    limit: int = Query(5, description="Number of results to return")
):
    """
    Search notes by keyword or semantic similarity
    
    - keyword: Search term
    - semantic: If True, uses vector similarity; if False, uses keyword matching
    - limit: Maximum number of results
    """
    try:
        if semantic:
            results = vector_store.search(keyword, k=limit)
        else:
            results = vector_store.keyword_search(keyword)
            results = results[:limit]
        
        return {
            "status": "success",
            "query": keyword,
            "search_type": "semantic" if semantic else "keyword",
            "results_count": len(results),
            "results": results
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/notes/{doc_id}", tags=["Task 1: OCR & Indexing"])
async def get_note(doc_id: int):
    """Get a specific note by document ID"""
    try:
        document = vector_store.get_document(doc_id)
        
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        return {
            "status": "success",
            "document": document
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/notes", tags=["Task 1: OCR & Indexing"])
async def get_all_notes():
    """Get all notes from the database"""
    try:
        documents = vector_store.get_all_documents()
        
        return {
            "status": "success",
            "total_documents": len(documents),
            "documents": documents
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# TASK 2: Clinical Record Summarization Endpoints
# ============================================================================

@app.post("/notes/summarize", tags=["Task 2: Summarization"])
async def summarize_notes(request: SummarizeRequest):
    """
    Summarize clinical notes into structured JSON
    
    - Accepts list of note texts
    - Returns structured JSON with patient, diagnosis, treatment, follow-up
    """
    try:
        summaries = summarizer.batch_summarize(request.notes)
        
        return {
            "status": "success",
            "count": len(summaries),
            "summaries": summaries
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/notes/summarize/{doc_id}", tags=["Task 2: Summarization"])
async def summarize_note_by_id(doc_id: int):
    """
    Summarize a specific note from the database by ID
    """
    try:
        document = vector_store.get_document(doc_id)
        
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        text = document.get('text', '')
        summary = summarizer.summarize(text)
        
        return {
            "status": "success",
            "document_id": doc_id,
            "summary": summary
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/analysis/diagnoses", tags=["Task 2: Summarization"])
async def get_diagnoses():
    """
    Get all unique diagnoses from summarized notes
    """
    try:
        # Get all documents
        documents = vector_store.get_all_documents()
        texts = [doc.get('text', '') for doc in documents]
        
        # Summarize all
        summaries = summarizer.batch_summarize(texts)
        
        # Extract diagnoses
        diagnoses = summarizer.extract_diagnosis_list(summaries)
        
        return {
            "status": "success",
            "total_diagnoses": len(diagnoses),
            "diagnoses": diagnoses
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# TASK 3: Mini RAG Agent Endpoints
# ============================================================================

@app.post("/chatbot/query", tags=["Task 3: RAG Chatbot"])
async def query_chatbot(request: QueryRequest):
    """
    Query the RAG chatbot
    
    - Uses retrieval-augmented generation
    - Searches vector DB and generates contextual answers
    """
    try:
        result = rag_pipeline.query(
            question=request.question,
            top_k=request.top_k,
            include_sources=request.include_sources
        )
        
        return {
            "status": "success",
            **result
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chatbot/conversational", tags=["Task 3: RAG Chatbot"])
async def conversational_query(request: ConversationalQueryRequest):
    """
    Conversational query with history support
    
    - Maintains conversation context
    - Returns updated conversation history
    """
    try:
        result = rag_pipeline.conversational_query(
            question=request.question,
            conversation_history=request.conversation_history
        )
        
        return {
            "status": "success",
            **result
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chatbot/patients-with-diagnosis", tags=["Task 3: RAG Chatbot"])
async def find_patients_with_diagnosis(diagnosis: str = Query(..., description="Diagnosis to search for")):
    """
    Find patients with a specific diagnosis
    
    Example: "Which patients had diabetes?"
    """
    try:
        result = rag_pipeline.find_patients_with_condition(diagnosis)
        
        return {
            "status": "success",
            **result
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chatbot/common-treatments", tags=["Task 3: RAG Chatbot"])
async def get_common_treatments(limit: int = Query(5, description="Number of treatments to return")):
    """
    Get most common treatments prescribed
    
    Example: "What treatment was prescribed most frequently?"
    """
    try:
        result = rag_pipeline.find_common_treatments(limit=limit)
        
        return {
            "status": "success",
            **result
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chatbot/patient-history", tags=["Task 3: RAG Chatbot"])
async def get_patient_history(patient: str = Query(..., description="Patient name or identifier")):
    """
    Get medical history for a specific patient
    """
    try:
        result = rag_pipeline.get_patient_history(patient)
        
        return {
            "status": "success",
            **result
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# System Status & Stats Endpoints
# ============================================================================

@app.get("/status", tags=["General"])
async def get_status():
    """Get system status and statistics"""
    try:
        stats = vector_store.get_stats()
        
        return {
            "status": "operational",
            "vector_store": stats,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/admin/reset", tags=["Admin"])
async def reset_database():
    """Reset the vector database (clear all documents)"""
    try:
        vector_store.clear()
        vector_store.save_index()
        
        return {
            "status": "success",
            "message": "Database cleared successfully"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Run the application
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
