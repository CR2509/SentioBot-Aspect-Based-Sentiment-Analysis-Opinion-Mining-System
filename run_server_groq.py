"""
Start FastAPI Server with Groq Integration
===========================================
Sets environment variable and starts the API server.
"""

import os
import sys
import subprocess
from pathlib import Path

def main():
    """Start server with Groq API key."""
    print("="*70)
    print("SentioBot Server")
    print("="*70)
    print()
    
    # Get API key from environment variable
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        print("✅ Groq API configured from environment variable")
    else:
        print("⚠️  GROQ_API_KEY not set. Chat functionality will be limited.")
        print("   Set it with: export GROQ_API_KEY=your_key_here")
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
