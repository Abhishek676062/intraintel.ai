"""
Test OCR module - Simulates text extraction from handwritten notes
Since we don't have AWS credentials, this provides a simple test implementation
"""
from typing import Dict, List
import os
from datetime import datetime


class TestOCR:
    """Simple OCR simulator for testing purposes"""
    
    def __init__(self):
        self.supported_formats = ['.txt', '.md']
    
    def extract_text_from_file(self, file_path: str) -> Dict[str, any]:
        """
        Extract text from a file (simulating OCR)
        
        Args:
            file_path: Path to the file to process
            
        Returns:
            Dictionary containing extracted text and metadata
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext not in self.supported_formats:
            # For unsupported files, return a dummy text
            return {
                "text": f"[Simulated OCR] This is extracted text from {os.path.basename(file_path)}",
                "confidence": 0.85,
                "file_name": os.path.basename(file_path),
                "extracted_at": datetime.utcnow().isoformat(),
                "status": "simulated"
            }
        
        # For text files, read the actual content
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        return {
            "text": text,
            "confidence": 1.0,
            "file_name": os.path.basename(file_path),
            "extracted_at": datetime.utcnow().isoformat(),
            "status": "success"
        }
    
    def extract_text_from_content(self, content: str, filename: str = "uploaded_file.txt") -> Dict[str, any]:
        """
        Extract text from uploaded content (simulating OCR)
        
        Args:
            content: Text content
            filename: Original filename
            
        Returns:
            Dictionary containing extracted text and metadata
        """
        return {
            "text": content,
            "confidence": 1.0,
            "file_name": filename,
            "extracted_at": datetime.utcnow().isoformat(),
            "status": "success"
        }
    
    def clean_text(self, text: str) -> str:
        """
        Clean extracted text
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = ' '.join(text.split())
        
        # Remove special characters that might interfere
        text = text.replace('\x00', '')
        
        return text.strip()
    
    def batch_process(self, file_paths: List[str]) -> List[Dict[str, any]]:
        """
        Process multiple files in batch
        
        Args:
            file_paths: List of file paths to process
            
        Returns:
            List of extraction results
        """
        results = []
        for file_path in file_paths:
            try:
                result = self.extract_text_from_file(file_path)
                result['text'] = self.clean_text(result['text'])
                results.append(result)
            except Exception as e:
                results.append({
                    "text": "",
                    "confidence": 0.0,
                    "file_name": os.path.basename(file_path),
                    "extracted_at": datetime.utcnow().isoformat(),
                    "status": "error",
                    "error": str(e)
                })
        
        return results
