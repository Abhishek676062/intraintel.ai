# Medical Notes RAG System 🏥

A comprehensive FastAPI application for digitizing, summarizing, and querying medical notes using RAG (Retrieval-Augmented Generation) with Groq LLM and FAISS vector database.

## 📋 Overview

This project implements all 4 tasks from the AI developer assessment:

1. **Task 1**: Handwritten Notes Digitization & Indexing (with Test OCR API)
2. **Task 2**: Clinical Record Summarization with Groq LLM
3. **Task 3**: Mini RAG Agent for Intelligent Querying
4. **Task 4**: Cloud-Native Deployment with Docker

## 🚀 Features

- **Test OCR API**: Simulates text extraction from medical notes (no AWS credentials required)
- **FAISS Vector Database**: Efficient semantic search and storage
- **Groq LLM Integration**: Fast, high-quality text generation
- **RAG Pipeline**: Combines retrieval and generation for accurate answers
- **RESTful API**: FastAPI with automatic documentation
- **Docker Support**: Easy containerization and deployment
- **Sample Data**: 11 realistic medical note examples included

## 🛠️ Installation

### Prerequisites

- Python 3.11+
- Docker (optional, for containerized deployment)
- Groq API Key (free at https://console.groq.com/)

### Local Setup

1. **Clone or navigate to the repository**
   ```bash
   cd d:\preperation\intraintel.ai
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` and add your Groq API key:
   ```
   GROQ_API_KEY=your_actual_groq_api_key_here
   ```

5. **Run the application**
   ```bash
   uvicorn main:app --reload
   ```

6. **Access the API**
   - Swagger UI: http://localhost:8000/docs
   - ReDoc: http://localhost:8000/redoc
   - API: http://localhost:8000

## 🐳 Docker Deployment

### Build and run with Docker Compose

```bash
# Set your Groq API key in .env file first
docker-compose up --build
```

### Or build manually

```bash
docker build -t medical-notes-api .
docker run -p 8000:8000 -e GROQ_API_KEY=your_key medical-notes-api
```

## 📚 API Endpoints

### Task 1: OCR & Indexing

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/notes/upload` | Upload file for OCR processing |
| POST | `/notes/upload-text` | Upload note as plain text |
| GET | `/notes/search?keyword=X` | Search notes by keyword |
| GET | `/notes/search?keyword=X&semantic=true` | Semantic search |
| GET | `/notes/{doc_id}` | Get specific note by ID |
| GET | `/notes` | Get all notes |

### Task 2: Summarization

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/notes/summarize` | Batch summarize notes to JSON |
| POST | `/notes/summarize/{doc_id}` | Summarize specific note |
| GET | `/analysis/diagnoses` | Get all unique diagnoses |

### Task 3: RAG Chatbot

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/chatbot/query` | Ask questions about medical notes |
| POST | `/chatbot/conversational` | Chat with conversation history |
| GET | `/chatbot/patients-with-diagnosis?diagnosis=X` | Find patients with diagnosis |
| GET | `/chatbot/common-treatments` | Get most common treatments |
| GET | `/chatbot/patient-history?patient=X` | Get patient medical history |

### System Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API information |
| GET | `/status` | System status and stats |
| POST | `/admin/reset` | Clear database |

## 💡 Usage Examples

### 1. Upload Notes (Task 1)

Upload single note as text:
```bash
curl -X POST "http://localhost:8000/notes/upload-text" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Patient: John Doe\nDiagnosis: Pneumonia\nTreatment: Antibiotics",
    "metadata": {"source": "test"}
  }'
```

Search notes:
```bash
# Keyword search
curl "http://localhost:8000/notes/search?keyword=diabetes"

# Semantic search
curl "http://localhost:8000/notes/search?keyword=blood%20sugar&semantic=true"
```

### 2. Summarize Notes (Task 2)

```bash
curl -X POST "http://localhost:8000/notes/summarize" \
  -H "Content-Type: application/json" \
  -d '{
    "notes": [
      "Patient: Jane Smith\nDiagnosis: Type 2 Diabetes\nTreatment: Metformin"
    ]
  }'
```

Response format:
```json
{
  "patient": "Jane Smith",
  "diagnosis": "Type 2 Diabetes",
  "treatment": "Metformin",
  "follow_up": "Not specified"
}
```

### 3. Query RAG System (Task 3)

Ask questions:
```bash
curl -X POST "http://localhost:8000/chatbot/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Which patients had diabetes?",
    "top_k": 5
  }'
```

Find most common treatments:
```bash
curl "http://localhost:8000/chatbot/common-treatments?limit=5"
```

## 📁 Project Structure

```
intraintel.ai/
├── app/
│   ├── api/              # API route handlers
│   ├── database/         # FAISS vector store
│   │   └── vector_store.py
│   ├── llm/              # Groq LLM client
│   │   └── groq_client.py
│   ├── ocr/              # Test OCR implementation
│   │   └── test_ocr.py
│   ├── processors/       # Clinical summarizer
│   │   └── summarizer.py
│   └── rag/              # RAG pipeline
│       └── rag_pipeline.py
├── sample_data/
│   ├── notes/            # 11 sample medical notes
│   └── outputs/          # Example outputs
├── main.py               # FastAPI application
├── requirements.txt      # Python dependencies
├── Dockerfile            # Docker configuration
├── docker-compose.yml    # Docker Compose setup
├── .env.example          # Environment variables template
└── README.md             # This file
```

## 🧪 Testing with Sample Data

### Load Sample Notes

A Python script to load all sample notes into the vector database:

```python
# load_samples.py
import requests
import glob

base_url = "http://localhost:8000"

# Load all sample notes
for note_file in glob.glob("sample_data/notes/*.txt"):
    with open(note_file, 'r') as f:
        text = f.read()
    
    response = requests.post(
        f"{base_url}/notes/upload-text",
        json={"text": text, "metadata": {"source": note_file}}
    )
    print(f"Loaded {note_file}: {response.json()}")
```

### Example Queries

1. **Find patients with specific condition:**
   ```
   GET /chatbot/patients-with-diagnosis?diagnosis=diabetes
   ```

2. **Most common treatments:**
   ```
   GET /chatbot/common-treatments?limit=5
   ```

3. **General medical query:**
   ```
   POST /chatbot/query
   {
     "question": "What medications were prescribed for hypertension?"
   }
   ```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GROQ_API_KEY` | Your Groq API key | Required |
| `APP_HOST` | API host | 0.0.0.0 |
| `APP_PORT` | API port | 8000 |
| `VECTOR_DB_PATH` | Vector store location | ./vector_store |
| `EMBEDDING_MODEL` | Sentence transformer model | all-MiniLM-L6-v2 |
| `LLM_MODEL` | Groq model | mixtral-8x7b-32768 |
| `LLM_TEMPERATURE` | Generation temperature | 0.3 |
| `LLM_MAX_TOKENS` | Max tokens | 2048 |

## 🎯 Design Decisions

### Why Test OCR Instead of AWS Textract?
- No AWS credentials required for demonstration
- Faster development and testing
- Focus on core RAG functionality
- Easy to swap with real OCR later

### Why Groq?
- Free tier available
- Fast inference speed
- High-quality models (Mixtral, LLaMA)
- Simple API

### Why FAISS?
- Efficient vector similarity search
- No external dependencies
- Easy persistence
- Good for prototyping

### Why FastAPI?
- Automatic API documentation
- Type validation with Pydantic
- Async support
- Modern Python framework

## 📊 Sample Data

The project includes 11 realistic medical notes covering:
- Pneumonia
- Type 2 Diabetes
- Hypertension
- Migraine
- Lower back pain
- Annual physical
- Asthma
- Urinary tract infection
- GERD
- Depression/Anxiety
- Allergies

## 🚦 Development Workflow

1. **Start the server**: `uvicorn main:app --reload`
2. **Load sample data**: Run the load_samples script
3. **Test endpoints**: Use Swagger UI at `/docs`
4. **Query the system**: Try example queries
5. **Monitor**: Check `/status` endpoint

## 📝 Example JSON Output

Summarization output format:
```json
{
  "patient": "John Doe",
  "diagnosis": "Community-Acquired Pneumonia",
  "treatment": "Azithromycin 500mg daily for 5 days, rest, increased fluids",
  "follow_up": "Return in 3 days if symptoms worsen, follow-up in 2 weeks, chest X-ray ordered",
  "date": "2024-01-15",
  "additional_notes": "Patient presented with productive cough and fever"
}
```

## 🐛 Troubleshooting

### Common Issues

1. **"GROQ_API_KEY not found"**
   - Make sure `.env` file exists and contains your API key
   - Check the key is valid at console.groq.com

2. **Import errors**
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Check Python version (3.11+ required)

3. **Vector store errors**
   - Delete `vector_store/` directory and restart
   - Check write permissions

4. **Docker build fails**
   - Ensure Docker is running
   - Check Dockerfile syntax
   - Try building without cache: `docker-compose build --no-cache`

## 🔐 Security Notes

- Never commit `.env` file with real API keys
- Use environment variables in production
- Implement authentication for production use
- Rate limit API endpoints
- Validate and sanitize all inputs

## 📈 Future Enhancements

- [ ] Add real AWS Textract integration
- [ ] Implement user authentication
- [ ] Add PostgreSQL for metadata storage
- [ ] Deploy to AWS Lambda/ECS
- [ ] Add comprehensive test suite
- [ ] Implement caching layer
- [ ] Add monitoring and logging
- [ ] Support multiple languages

## 📄 License

This project is created for assessment purposes.

## 👤 Author

**AI Developer Assessment Submission**

## 🙏 Acknowledgments

- Groq for LLM API
- FAISS for vector search
- FastAPI framework
- Sentence Transformers for embeddings

---

**Quick Start Command:**

```bash
# 1. Set up environment
cp .env.example .env
# Edit .env and add your GROQ_API_KEY

# 2. Install and run
pip install -r requirements.txt
uvicorn main:app --reload

# 3. Visit http://localhost:8000/docs
```

Enjoy exploring the Medical Notes RAG System! 🎉
