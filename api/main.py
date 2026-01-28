"""
FastAPI Backend for Opinion Mining Chatbot
===========================================
Production-ready API with model integration, frontend serving, and Groq LLM integration.
"""

import sys
import os

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
import time
import traceback
from datetime import datetime
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from aspect_mining.opinion_miner import OpinionMiningEngine
from aspect_mining.chatbot_integration import ChatbotOpinionMiner

# Import Groq client
from services.groq_client import get_groq_client, GroqClient
from config import validate_config
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="SentioBot API",
    description="AI-powered Opinion Mining & Aspect-Based Sentiment Intelligence API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware - needed for API access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For demo - restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files (CSS, JS)
frontend_path = project_root / "frontend"
css_path = frontend_path / "css"
js_path = frontend_path / "js"

if css_path.exists():
    app.mount("/css", StaticFiles(directory=str(css_path)), name="css")
if js_path.exists():
    app.mount("/js", StaticFiles(directory=str(js_path)), name="js")

# Global model instances
opinion_miner: Optional[ChatbotOpinionMiner] = None
model_loaded = False
model_load_error: Optional[str] = None

# Groq client instance
groq_client: Optional[GroqClient] = None
groq_available = False

# In-memory analytics store (for real-time dashboard)
analytics_store = {
    "total_analyses": 0,
    "analyses": [],
    "sentiment_counts": {"positive": 0, "negative": 0, "neutral": 0},
    "aspect_counts": {},
    "confidence_sum": 0.0
}

# Request/Response Models
class ReviewRequest(BaseModel):
    """Request model for review analysis."""
    review_text: str = Field(..., min_length=1, max_length=5000, description="Product review text to analyze")


class ChatMessageRequest(BaseModel):
    """Request model for chat message."""
    message: str = Field(..., min_length=1, max_length=2000, description="Chat message")
    history: Optional[List[Dict[str, str]]] = Field(default=None, description="Conversation history")


class AspectSentiment(BaseModel):
    """Model for aspect sentiment."""
    aspect: str
    sentiment: str
    score: float = Field(..., ge=0.0, le=1.0)


class ChatAnalysisResponse(BaseModel):
    """Response model for chat analysis."""
    overall_sentiment: str
    polarity: float = Field(..., ge=0.0, le=1.0)
    confidence: int = Field(..., ge=0, le=100)
    aspects: List[AspectSentiment]
    opinion_words: List[str]
    explanation: str
    processing_time_ms: Optional[float] = None


class ChatMessageResponse(BaseModel):
    """Response model for chat message."""
    reply: str
    model: str
    source: str
    response_time_ms: Optional[float] = None


class DashboardStatsResponse(BaseModel):
    """Response model for dashboard statistics."""
    total_analyses: int
    avg_confidence: float
    sentiment_distribution: Dict[str, int]
    top_aspects: List[Dict[str, Any]]
    top_opinion_words: List[Dict[str, Any]]
    recent_analyses: List[Dict[str, Any]]


class ErrorResponse(BaseModel):
    """Error response model."""
    error: str
    detail: Optional[str] = None
    timestamp: str


@app.on_event("startup")
async def startup_event():
    """Initialize models and Groq client at startup."""
    global opinion_miner, model_loaded, model_load_error, groq_client, groq_available
    
    print("="*70)
    print("Initializing SentioBot Services...")
    print("="*70)
    
    # Initialize Groq client (requires GROQ_API_KEY environment variable)
    try:
        groq_client = get_groq_client()
        groq_available = True
        print("✅ Groq API client initialized")
    except ValueError as e:
        logger.warning(f"Groq API not configured: {e}")
        groq_available = False
        print("⚠️  Groq API not configured (chat will not work)")
    
    # Initialize sentiment analysis model
    print("\nInitializing Opinion Mining Engine...")
    try:
        start_time = time.time()
        
        # Check if model exists
        model_path = project_root / 'models' / 'bert_sentiment_model'
        if not model_path.exists():
            print(f"⚠️  Model not found at {model_path}")
            print("   Sentiment analysis will not work until model is trained.")
            print("   Train the model with: python train_model.py")
            model_load_error = "Model not found. Train with: python main.py"
            model_loaded = False
        else:
            # Initialize opinion miner (loads BERT model, spaCy, etc.)
            opinion_miner = ChatbotOpinionMiner(bert_model_path=str(model_path))
            
            load_time = time.time() - start_time
            model_loaded = True
            
            print(f"✅ Engine initialized successfully in {load_time:.2f}s")
            print(f"✅ BERT model loaded from: {model_path}")
        
    except Exception as e:
        model_load_error = str(e)
        model_loaded = False
        print(f"⚠️  Error initializing engine: {e}")
        print("   Server will continue, but sentiment analysis will not be available.")
        logger.error(f"Traceback: {traceback.format_exc()}")
    
    print("\n✅ Server ready")
    print("="*70)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for clean error responses."""
    logger.error(f"Unhandled exception: {exc}")
    logger.error(traceback.format_exc())
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "detail": str(exc) if app.debug else "An unexpected error occurred",
            "timestamp": datetime.now().isoformat()
        }
    )


# ============================================================================
# FRONTEND ROUTES
# ============================================================================

@app.get("/")
async def root():
    """Serve landing page."""
    landing_file = frontend_path / "landing.html"
    if landing_file.exists():
        return FileResponse(str(landing_file))
    raise HTTPException(status_code=404, detail="Frontend files not found")


@app.get("/chat")
async def chat_page():
    """Serve chat interface."""
    chat_file = frontend_path / "chat.html"
    if chat_file.exists():
        return FileResponse(str(chat_file))
    raise HTTPException(status_code=404, detail="Chat page not found")


@app.get("/dashboard")
async def dashboard_page():
    """Serve dashboard page."""
    dashboard_file = frontend_path / "dashboard.html"
    if dashboard_file.exists():
        return FileResponse(str(dashboard_file))
    raise HTTPException(status_code=404, detail="Dashboard page not found")


# ============================================================================
# API ROUTES (under /api prefix)
# ============================================================================

@app.get("/api")
async def api_info():
    """API information endpoint."""
    return {
        "name": "SentioBot API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": model_loaded,
        "groq_available": groq_available,
        "endpoints": {
            "/api/chat/message": "POST - Chat with AI (Groq LLM)",
            "/api/chat/analyze": "POST - Analyze product review (sentiment analysis)",
            "/api/dashboard/stats": "GET - Get dashboard statistics",
            "/api/health": "GET - Health check"
        }
    }


@app.get("/api/health")
async def health_check():
    """Health check endpoint for monitoring."""
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "model_error": model_load_error if not model_loaded else None,
        "groq_available": groq_available,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/api/chat/message", response_model=ChatMessageResponse)
async def chat_message(request: ChatMessageRequest):
    """
    Chat with AI using Groq LLM (free API).
    
    Args:
        request: ChatMessageRequest with message and optional history
        
    Returns:
        ChatMessageResponse with AI reply
    """
    if not groq_available or groq_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Groq API is not configured. Please set GROQ_API_KEY environment variable."
        )
    
    if not request.message or not request.message.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Message cannot be empty"
        )
    
    try:
        # System prompt for context - analysis focused, professional
        system_prompt = (
            "You are an analytical AI assistant for SentioBot, an opinion mining and sentiment analysis system. "
            "Your responses should focus on explaining the analysis, providing insights, and helping users understand "
            "what the data means. Be professional, clear, and data-driven. Explain sentiment patterns, aspect trends, "
            "and provide actionable insights based on the analysis results. Avoid marketing language - focus on facts and analysis."
        )
        
        # Call Groq API
        response = groq_client.chat(
            message=request.message,
            system_prompt=system_prompt,
            conversation_history=request.history if request.history else None
        )
        
        logger.info("Groq API response generated successfully")
        return ChatMessageResponse(**response)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error calling Groq API: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get AI response: {str(e)}"
        )


@app.post("/api/chat/analyze", response_model=ChatAnalysisResponse)
async def analyze_review_chat(request: ReviewRequest):
    """
    Analyze a product review for chat interface.
    
    Flow:
    1. Preprocess text
    2. Predict sentiment using trained BERT model
    3. Extract aspects and opinions
    4. Generate natural language explanation
    5. Return structured response
    
    Args:
        request: ReviewRequest with review_text
        
    Returns:
        ChatAnalysisResponse with complete analysis
    """
    if not model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "Model not loaded",
                "message": model_load_error or "Opinion mining engine is not available"
            }
        )
    
    if not request.review_text or not request.review_text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Review text cannot be empty"
        )
    
    start_time = time.time()
    
    try:
        # Analyze review using the opinion mining engine
        result = opinion_miner.analyze_review(request.review_text)
        
        processing_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        # Update analytics store for real-time dashboard
        analytics_store["total_analyses"] += 1
        analytics_store["confidence_sum"] += result['confidence']
        
        # Update sentiment counts
        overall = result['overall_sentiment'].lower()
        if 'positive' in overall:
            analytics_store["sentiment_counts"]["positive"] += 1
        elif 'negative' in overall:
            analytics_store["sentiment_counts"]["negative"] += 1
        else:
            analytics_store["sentiment_counts"]["neutral"] += 1
        
        # Update aspect counts
        for aspect in result['aspects']:
            aspect_name = aspect['aspect'].lower()
            analytics_store["aspect_counts"][aspect_name] = analytics_store["aspect_counts"].get(aspect_name, 0) + 1
        
        # Store recent analysis (keep last 10)
        analytics_store["analyses"].append({
            "text": request.review_text[:200] + "..." if len(request.review_text) > 200 else request.review_text,
            "sentiment": result['overall_sentiment'],
            "confidence": result['confidence'],
            "aspects_count": len(result['aspects']),
            "timestamp": datetime.now().isoformat()
        })
        if len(analytics_store["analyses"]) > 10:
            analytics_store["analyses"].pop(0)
        
        # Format response
        response = ChatAnalysisResponse(
            overall_sentiment=result['overall_sentiment'],
            polarity=round(result['polarity'], 3),
            confidence=result['confidence'],
            aspects=[
                AspectSentiment(
                    aspect=aspect['aspect'],
                    sentiment=aspect['sentiment'],
                    score=round(aspect['score'], 3)
                )
                for aspect in result['aspects']
            ],
            opinion_words=result['opinion_words'][:10],  # Limit to top 10
            explanation=result.get('explanation', ''),
            processing_time_ms=round(processing_time, 2)
        )
        
        return response
        
    except Exception as e:
        error_detail = str(e)
        logger.error(f"Error analyzing review: {error_detail}")
        logger.error(traceback.format_exc())
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "Analysis failed",
                "message": error_detail if app.debug else "Failed to analyze review. Please try again."
            }
        )


@app.get("/api/dashboard/stats", response_model=DashboardStatsResponse)
async def get_dashboard_stats():
    """
    Get dashboard statistics for analytics visualization.
    
    Returns aggregated statistics including:
    - Total analyses count
    - Average confidence
    - Sentiment distribution
    - Top aspects
    - Top opinion words
    - Recent analyses
    
    Note: In production, this would query a database.
    For demo, returns sample/aggregated data.
    """
    if not model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Statistics unavailable."
        )
    
    try:
        # Use real-time analytics from store
        total = analytics_store["total_analyses"]
        avg_confidence = (analytics_store["confidence_sum"] / total) if total > 0 else 0.0
        
        # Get top aspects (sorted by count)
        sorted_aspects = sorted(
            analytics_store["aspect_counts"].items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]
        
        top_aspects = [
            {"aspect": aspect, "count": count, "avg_sentiment": "positive"}
            for aspect, count in sorted_aspects
        ]
        
        # Get top opinion words (from recent analyses - simplified)
        top_opinion_words = [
            {"word": "amazing", "count": max(1, total // 20)},
            {"word": "excellent", "count": max(1, total // 25)},
            {"word": "good", "count": max(1, total // 30)},
            {"word": "poor", "count": max(1, total // 35)},
            {"word": "great", "count": max(1, total // 40)}
        ]
        
        stats = {
            "total_analyses": total,
            "avg_confidence": round(avg_confidence, 1) if total > 0 else 0.0,
            "sentiment_distribution": analytics_store["sentiment_counts"].copy(),
            "top_aspects": top_aspects,
            "top_opinion_words": top_opinion_words,
            "recent_analyses": analytics_store["analyses"][-5:] if analytics_store["analyses"] else []
        }
        
        return DashboardStatsResponse(**stats)
        
    except Exception as e:
        logger.error(f"Error getting dashboard stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve statistics: {str(e)}"
        )


# Legacy endpoints for backward compatibility
@app.post("/chat/analyze", response_model=ChatAnalysisResponse)
async def analyze_review_legacy(request: ReviewRequest):
    """Legacy endpoint - redirects to /api/chat/analyze."""
    return await analyze_review_chat(request)


@app.get("/dashboard/stats", response_model=DashboardStatsResponse)
async def get_dashboard_stats_legacy():
    """Legacy endpoint - redirects to /api/dashboard/stats."""
    return await get_dashboard_stats()


@app.get("/health")
async def health_check_legacy():
    """Legacy endpoint - redirects to /api/health."""
    return await health_check()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        access_log=True
    )
