"""Serve the built Netcast dashboard and API from one loopback address."""
import argparse
from pathlib import Path
import uvicorn
from fastapi.staticfiles import StaticFiles
from backend.main import create_app

ROOT = Path(__file__).resolve().parent
app = create_app()
app.mount("/", StaticFiles(directory=ROOT / "frontend/dist", html=True), name="dashboard")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port)
