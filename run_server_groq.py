"""
Start FastAPI Server with Groq Integration
===========================================
Starts the API server. Set GROQ_API_KEY environment variable before running.
"""

import os
import sys
from pathlib import Path

def main():
    """Start server. Requires GROQ_API_KEY in environment."""
    print("="*70)
    print("SentioBot Server")
    print("="*70)
    print()
    
    if os.getenv("GROQ_API_KEY"):
        print("✅ Groq API key found")
    else:
        print("⚠️  GROQ_API_KEY not set — chat will not work until you set it")
    print()
    print("Starting server...")
    print("📍 Frontend: http://localhost:8000")
    print("📍 API Docs: http://localhost:8000/docs")
    print()
    print("Press Ctrl+C to stop")
    print("="*70)
    print()
    
    try:
        # Import and run uvicorn
        import uvicorn
        from api.main import app
        
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=8000,
            log_level="info",
            access_log=True
        )
    except KeyboardInterrupt:
        print("\n\nServer stopped by user.")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
