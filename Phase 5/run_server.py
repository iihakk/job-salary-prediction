"""Starts the model service:  python run_server.py   (http://127.0.0.1:8000, web client at /, API docs at /docs)

Settings (environment variables):
  PORT=8000  HOST=127.0.0.1
  ADMIN_TOKEN=admin-demo      token for POST /retrain and the demo endpoints
  RETRAIN_EVERY_S=86400       how often the server checks for new feedback (86400 = daily at midnight)
  MIN_NEW_FEEDBACK=100        new feedback rows needed before a retraining starts
"""
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    import uvicorn
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    uvicorn.run("server.app:app", host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)), log_level="warning")
