import time
import json
import logging
from datetime import datetime
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import pipeline
from starlette.responses import Response
import uvicorn

# --- 1. SETUP LOGGING ---
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[
        logging.FileHandler("api_debug.log"), # Saves to this file
        logging.StreamHandler()               # Also prints to terminal
    ]
)
logger = logging.getLogger("emotion-logger")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. LOAD MODEL ---
model_path = "/mnt/disks/data/mycode/mental-health-roberta-v1/"
classifier = pipeline("text-classification", model=model_path, top_k=None)

class EmotionRequest(BaseModel):
    text: str

# --- 3. LOGGING MIDDLEWARE ---
@app.middleware("http")
async def log_requests(request: Request, call_next):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Capture Request Body
    body = await request.body()
    request_json = body.decode("utf-8") if body else "EMPTY"
    
    # Start timer
    start_time = time.time()
    
    # Process the request
    response = await call_next(request)
    
    # Calculate duration
    duration = round(time.time() - start_time, 4)
    
    # Capture Response Body
    # Note: We have to reconstruct the response because the stream is consumed
    response_body = [chunk async for chunk in response.body_iterator]
    response.body_iterator = iterate_in_threadpool(iter(response_body))
    response_json = response_body[0].decode("utf-8")
    
    # LOG FORMAT
    log_msg = (
        f"\n[{timestamp}] {'='*50}\n"
        f"REQUEST:  {request.method} {request.url.path}\n"
        f"BODY:     {request_json}\n"
        f"RESPONSE: {response.status_code} ({duration}s)\n"
        f"DATA:     {response_json}\n"
        f"{'='*60}\n"
    )
    logger.info(log_msg)
    
    return response

# Helper for response body reading
from starlette.concurrency import iterate_in_threadpool

@app.post("/")
async def get_emotions(req: EmotionRequest):
    results = classifier(req.text)[0]
    return {item['label']: item['score'] for item in results}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=4000)
