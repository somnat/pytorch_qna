#!/bin/bash
# Startup script for ML Framework Q&A Agent

set -e

echo "🤖 ML Framework Q&A Agent - Starting..."
echo ""

# Check if Ollama is installed
if ! command -v ollama &> /dev/null; then
    echo "❌ Ollama is not installed!"
    echo "Please install Ollama first:"
    echo "  curl -fsSL https://ollama.com/install.sh | sh"
    exit 1
fi

# Check if Ollama is running
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "⚠️  Ollama is not running. Starting Ollama..."
    ollama serve &
    sleep 3
fi

# Check if Qwen-coder model is available
if ! ollama list | grep -q "qwen2.5-coder:1.5b"; then
    echo "📥 Qwen2.5-Coder model not found. Pulling model..."
    ollama pull qwen2.5-coder:1.5b
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "🔧 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies if needed
if [ ! -f ".deps_installed" ]; then
    echo "📦 Installing dependencies..."
    pip install -r requirements.txt
    touch .deps_installed
fi

# Check if .env exists
if [ ! -f ".env" ]; then
    echo "📝 Creating .env file..."
    cp .env.example .env
fi

# Check if vector store has data
if [ ! -d "data/chroma_db" ] || [ -z "$(ls -A data/chroma_db 2>/dev/null)" ]; then
    echo "📚 No data found in vector store."
    echo "Would you like to ingest sample data? (y/n)"
    read -r response
    if [ "$response" = "y" ]; then
        echo "🔄 Ingesting sample data..."
        python scripts/ingest_data.py --sample-mode
    else
        echo "⚠️  Skipping data ingestion. You can run it later with:"
        echo "   python scripts/ingest_data.py --sample-mode"
    fi
fi

echo ""
echo "✅ All checks passed!"
echo "🚀 Starting application..."
echo ""
echo "📱 Open your browser to: http://localhost:8000"
echo ""

# Start the application
uvicorn backend.api:app --host 0.0.0.0 --port 8000 --reload
