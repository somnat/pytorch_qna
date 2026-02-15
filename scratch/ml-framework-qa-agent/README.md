# ML Framework Q&A Agent 🤖

An intelligent agent powered by **Qwen-coder** for answering questions about PyTorch, NumPy, SciPy, and JAX using official documentation and high-quality GitHub projects (>3K stars).

## ✨ Features

- 🔥 **Powered by Qwen-coder** - Open-source LLM via Ollama (no API keys required!)
- 📚 **Knowledge Base** - Official docs + popular GitHub repos for PyTorch, NumPy, SciPy, JAX
- 🔍 **RAG Architecture** - Retrieval-Augmented Generation for accurate answers
- 🎯 **Framework Filtering** - Filter answers by specific framework
- 💬 **Chat Interface** - Premium dark-themed UI with conversation history
- 🌐 **100% Local** - All processing happens on your machine
- 📝 **Source Citations** - Every answer includes source references

## 📋 Prerequisites

- **Python 3.9+**
- **Ollama** - For running Qwen-coder locally
- **8GB+ RAM** recommended (for 7B model)
- **Linux/macOS/Windows** with bash/WSL

## 🚀 Quick Start

### 1. Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

For Windows, download from [ollama.com](https://ollama.com)

### 2. Pull Qwen-coder Model

```bash
ollama pull qwen2.5-coder:7b
```

### 3. Clone & Setup

```bash
cd /home/somnath/.gemini/antigravity/scratch/ml-framework-qa-agent

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Configure Environment

```bash
cp .env.example .env
# Edit .env if needed (default settings should work)
```

### 5. Ingest Documentation

**Sample Mode** (for quick testing - recommended first time):
```bash
python scripts/ingest_data.py --sample-mode
```

**Full Ingestion** (all documentation - takes longer):
```bash
python scripts/ingest_data.py
```

**Specific Frameworks**:
```bash
python scripts/ingest_data.py --frameworks pytorch numpy
```

### 6. Start the Application

```bash
# Start backend server
uvicorn backend.api:app --host 0.0.0.0 --port 8000 --reload
```

Then open your browser to: **http://localhost:8000**

## 📖 Usage

### Via Web Interface

1. Open http://localhost:8000
2. Select a framework filter (or use "All")
3. Ask your question!
4. View answers with source citations

### Example Questions

- "How do I create a tensor in PyTorch?"
- "What's the difference between NumPy and JAX for automatic differentiation?"
- "Show me how to use scipy.optimize for minimization"
- "What are JAX's key features compared to NumPy?"

### Via API

```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I use PyTorch tensors?", "framework": "pytorch"}'
```

## 🏗️ Architecture

```
┌──────────────────┐
│   Frontend UI    │  Premium dark theme, framework filters
│  (HTML/CSS/JS)   │  
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   FastAPI API    │  REST endpoints, CORS enabled
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   RAG Agent      │  Question → Retrieve → Generate
│  (Qwen-coder)    │  
└────┬────────┬────┘
     │        │
     ▼        ▼
┌─────────┐ ┌──────────────┐
│ChromaDB │ │Ollama/Qwen   │
│ Vector  │ │  LLM API     │
│ Store   │ └──────────────┘
└─────────┘
```

## 📁 Project Structure

```
ml-framework-qa-agent/
├── backend/
│   ├── agent.py              # RAG agent with Qwen-coder
│   ├── api.py                # FastAPI application
│   ├── data_sources.py       # Documentation & repo URLs
│   ├── document_processor.py # Text chunking & processing
│   ├── scraper.py            # Web scraping utilities
│   └── vector_store.py       # ChromaDB interface
├── frontend/
│   ├── index.html            # Main UI
│   ├── style.css             # Premium dark theme
│   └── app.js                # Frontend logic
├── scripts/
│   └── ingest_data.py        # Data ingestion script
├── data/
│   └── chroma_db/            # Vector database (created on first run)
├── config.py                 # Configuration management
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variables template
└── README.md                 # This file
```

## 🔧 Configuration

Edit `.env` to customize:

```env
# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5-coder:7b

# ChromaDB Configuration
CHROMA_PERSIST_DIRECTORY=./data/chroma_db

# Application Configuration
APP_HOST=0.0.0.0
APP_PORT=8000

# Document Processing
MAX_CHUNK_SIZE=1000
CHUNK_OVERLAP=200
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

## 📊 Data Sources

### Documentation
- **PyTorch**: pytorch.org/docs, pytorch.org/tutorials
- **NumPy**: numpy.org/doc
- **SciPy**: docs.scipy.org
- **JAX**: jax.readthedocs.io

### GitHub Repositories (>3K stars)
- **PyTorch**: pytorch/examples (23.7K), faster-rcnn.pytorch (6.3K)
- **NumPy**: numpy/numpy (28K)
- **SciPy**: scipy/scipy (13K)
- **JAX**: jax-ml/jax (34.8K)

## 🔍 API Endpoints

- `GET /` - Web interface
- `POST /api/ask` - Ask a question
- `GET /api/stats` - System statistics
- `GET /api/health` - Health check
- `POST /api/clear-history` - Clear chat history

## 🛠️ Development

### Run in Development Mode

```bash
uvicorn backend.api:app --reload --port 8000
```

### Clear Vector Store

```bash
python scripts/ingest_data.py --clear --sample-mode
```

### Update Documentation

```bash
python scripts/ingest_data.py --frameworks pytorch --clear
```

## 🐛 Troubleshooting

### "Model not found" error
```bash
# Make sure Qwen-coder is installed
ollama list
ollama pull qwen2.5-coder:7b
```

### "Connection refused" error
```bash
# Make sure Ollama is running
ollama serve
```

### No documents in vector store
```bash
# Run data ingestion
python scripts/ingest_data.py --sample-mode
```

### Port already in use
```bash
# Change port in .env or use different port
uvicorn backend.api:app --port 8001
```

## 📝 License

MIT License - feel free to use for your projects!

## 🤝 Contributing

This is a demonstration project. Feel free to fork and customize for your needs!

## 💡 Tips

- Use **sample mode** first to test the system quickly
- The 7B model requires ~8GB RAM; use a smaller quantized model if needed
- Add more GitHub repos or documentation sources in `backend/data_sources.py`
- Adjust chunk size in `.env` for different retrieval behavior
- Use framework filters for more focused answers

## 🎯 Recommended Workflow

1. Set this directory as your workspace:
   ```bash
   cd /home/somnath/.gemini/antigravity/scratch/ml-framework-qa-agent
   ```

2. First time setup with sample data:
   ```bash
   python scripts/ingest_data.py --sample-mode
   ```

3. Start the server and try it out:
   ```bash
   uvicorn backend.api:app --reload
   ```

4. Once satisfied, ingest full documentation:
   ```bash
   python scripts/ingest_data.py --clear
   ```

---

**Built with ❤️ using Qwen-coder, FastAPI, ChromaDB, and modern web technologies**
