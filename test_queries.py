"""
Script to test the RAG system with example queries
"""
import requests
import json

base_url = "http://localhost:8000"

def print_response(title, response):
    """Pretty print API response"""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    
    if response.status_code == 200:
        data = response.json()
        print(json.dumps(data, indent=2))
    else:
        print(f"Error: {response.status_code} - {response.text}")

def test_rag_queries():
    """Test various RAG queries"""
    
    print("\n🤖 Testing Medical Notes RAG System")
    print("="*60)
    
    # Test 1: General query
    print("\n1. GENERAL QUERY")
    query1 = {
        "question": "Which patients had diabetes?",
        "top_k": 5,
        "include_sources": True
    }
    response1 = requests.post(f"{base_url}/chatbot/query", json=query1)
    print_response("Query: Which patients had diabetes?", response1)
    
    # Test 2: Find patients with diagnosis
    print("\n2. FIND PATIENTS WITH DIAGNOSIS")
    response2 = requests.get(f"{base_url}/chatbot/patients-with-diagnosis?diagnosis=hypertension")
    print_response("Patients with hypertension", response2)
    
    # Test 3: Common treatments
    print("\n3. MOST COMMON TREATMENTS")
    response3 = requests.get(f"{base_url}/chatbot/common-treatments?limit=5")
    print_response("Top 5 most common treatments", response3)
    
    # Test 4: Patient history
    print("\n4. PATIENT HISTORY")
    response4 = requests.get(f"{base_url}/chatbot/patient-history?patient=Jane Smith")
    print_response("Medical history for Jane Smith", response4)
    
    # Test 5: Medication query
    print("\n5. MEDICATION QUERY")
    query5 = {
        "question": "What medications were prescribed for respiratory conditions?",
        "top_k": 5
    }
    response5 = requests.post(f"{base_url}/chatbot/query", json=query5)
    print_response("Medications for respiratory conditions", response5)
    
    # Test 6: Conversational query
    print("\n6. CONVERSATIONAL QUERY")
    conv_query = {
        "question": "Tell me about patients with pneumonia",
        "conversation_history": []
    }
    response6 = requests.post(f"{base_url}/chatbot/conversational", json=conv_query)
    print_response("Conversational: Patients with pneumonia", response6)
    
    print("\n" + "="*60)
    print("✅ All tests completed!")
    print("="*60 + "\n")

if __name__ == "__main__":
    # Check if server is running
    try:
        status = requests.get(f"{base_url}/status")
        if status.status_code == 200:
            print("✓ Server is running")
            test_rag_queries()
        else:
            print("✗ Server is not responding correctly")
    except requests.exceptions.ConnectionError:
        print("✗ Error: Cannot connect to server at", base_url)
        print("  Make sure the server is running: uvicorn main:app --reload")
