# SentioBot

AI-powered Opinion Mining & Aspect-Based Sentiment Intelligence System

## Features

- **Aspect Extraction**: Automatically identify product aspects from reviews
- **Opinion Mining**: Extract and link opinion words to specific aspects
- **Sentiment Analysis**: Aspect-level sentiment scores using BERT models
- **AI Chat**: Interactive chat powered by Groq LLM
- **Analytics Dashboard**: Real-time sentiment visualizations

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Groq API Key

**Windows:**
```bash
set GROQ_API_KEY=your_api_key_here
```

**Linux/Mac:**
```bash
export GROQ_API_KEY=your_api_key_here
```

Or use the provided batch file (Windows):
```bash
start.bat
```

### 3. Train Model (First Time)

```bash
python train_model.py
```

This will train the BERT sentiment model and save it to `models/bert_sentiment_model/`.
**Note**: Training takes 30-60 minutes depending on dataset size.

### 4. Start Server

```bash
python run_server_groq.py
```

Or:
```bash
python run_server.py
```

### 5. Access Application

- **Landing Page**: http://localhost:8000
- **Chat Interface**: http://localhost:8000/chat
- **Dashboard**: http://localhost:8000/dashboard
- **API Docs**: http://localhost:8000/docs

## API Endpoints

### Chat with AI
```bash
POST /api/chat/message
{
  "message": "Hello! What is SentioBot?",
  "history": []
}
```

### Analyze Review
```bash
POST /api/chat/analyze
{
  "review_text": "The battery is amazing but the camera is bad"
}
```

### Health Check
```bash
GET /api/health
```

## Project Structure

```
nlp-chir/
├── api/                # FastAPI backend
├── aspect_mining/      # Aspect extraction & opinion mining
├── preprocessing/      # Text preprocessing
├── training/           # Model training
├── evaluation/         # Model evaluation
├── frontend/           # Web interface (HTML/CSS/JS)
├── services/           # External service clients
├── models/             # Trained models (created after training)
├── data/               # Dataset
└── config.py           # Configuration
```

## Configuration

- **Groq Model**: `llama-3.1-8b-instant` (free tier)
- **BERT Model**: Fine-tuned BERT for sentiment analysis
- **API Port**: 8000 (configurable in `run_server.py`)

## Requirements

- Python 3.8+
- See `requirements.txt` for full list

## Fast Training Mode

For quick testing, use the fast training script:
```bash
python train_model_fast.py
```

This trains a smaller model in 5-10 minutes (vs 30-60 minutes for full training).

## License

This project is developed for academic/research purposes.

## GitHub

This project is GitHub-ready. Key files excluded from version control:
- Model files (`models/bert_sentiment_model/`, `*.pkl`)
- Data files (`*.csv`)
- Python cache (`__pycache__/`, `*.pyc`)
- Environment files (`.env`)

See `.gitignore` for complete list.
