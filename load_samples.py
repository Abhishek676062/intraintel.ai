"""
Script to load all sample notes into the vector database
"""
import requests
import glob
import os

base_url = "http://localhost:8000"

def load_sample_notes():
    """Load all sample notes from sample_data/notes directory"""
    notes_path = "sample_data/notes/*.txt"
    note_files = glob.glob(notes_path)
    
    if not note_files:
        print("No sample notes found in sample_data/notes/")
        return
    
    print(f"Found {len(note_files)} sample notes\n")
    
    success_count = 0
    for note_file in sorted(note_files):
        try:
            with open(note_file, 'r', encoding='utf-8') as f:
                text = f.read()
            
            response = requests.post(
                f"{base_url}/notes/upload-text",
                json={
                    "text": text,
                    "metadata": {
                        "source": os.path.basename(note_file),
                        "type": "sample_data"
                    }
                }
            )
            
            if response.status_code == 200:
                result = response.json()
                print(f"✓ Loaded {os.path.basename(note_file)} - Doc ID: {result['document_id']}")
                success_count += 1
            else:
                print(f"✗ Failed to load {os.path.basename(note_file)}: {response.text}")
        
        except Exception as e:
            print(f"✗ Error loading {os.path.basename(note_file)}: {str(e)}")
    
    print(f"\n{success_count}/{len(note_files)} notes loaded successfully!")
    
    # Get status
    try:
        status_response = requests.get(f"{base_url}/status")
        if status_response.status_code == 200:
            status = status_response.json()
            print(f"\nVector Store Status:")
            print(f"  Total documents: {status['vector_store']['total_documents']}")
            print(f"  Model: {status['vector_store']['model']}")
    except:
        pass

if __name__ == "__main__":
    print("Loading sample medical notes...\n")
    load_sample_notes()
