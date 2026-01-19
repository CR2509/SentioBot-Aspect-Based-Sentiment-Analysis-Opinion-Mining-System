"""
Run SentioBot API Server
=========================
Start the FastAPI server.
"""

import os
import sys

# Change to project root
os.chdir(os.path.dirname(os.path.abspath(__file__)))

print("="*70)
print("SentioBot API Server")
print("="*70)
print()
print("Starting server...")
print()
print("📍 Frontend: http://localhost:8000")
print("📍 API Docs: http://localhost:8000/docs")
print()
print("Press Ctrl+C to stop")
print("="*70)
print()

try:
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )
except KeyboardInterrupt:
    print("\n\nServer stopped.")
except Exception as e:
    print(f"\nError: {e}")
    import traceback
    traceback.print_exc()
