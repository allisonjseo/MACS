"""Meal photo -> calorie estimate web app.

Run from the repository root:
    .venv/bin/uvicorn webapp.app:app --port 8000
"""

import asyncio
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import UnidentifiedImageError

from webapp.model import DEFAULT_MODEL, MODELS, Registry

MAX_BYTES = 20 * 1024 * 1024
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="MACS Meal Calorie Estimator")
registry = Registry()
lock = asyncio.Lock()  # One inference at a time; the models are not thread-safe on CPU.


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/models")
def models():
    return {"device": str(registry.device), "models": registry.available()}


@app.post("/api/estimate")
async def estimate(photo: UploadFile = File(...), model: str = Form(DEFAULT_MODEL)):
    if model not in MODELS:
        raise HTTPException(400, f"Unknown model {model!r}")
    if not MODELS[model].checkpoint.exists():
        raise HTTPException(503, f"Checkpoint for {model} is not downloaded")
    data = await photo.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "Empty upload")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Photo is larger than 20 MB")
    async with lock:
        try:
            return await asyncio.to_thread(lambda: registry.get(model).predict(data))
        except UnidentifiedImageError:
            raise HTTPException(415, "Could not read that file as an image") from None
