import time
import uuid
import logging
from typing import List
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from api.schemas import GenerateRequest, GenerateResponse, HealthResponse, BenchmarkResponse
from api.model_loader import load_model, get_model, get_tokenizer, get_model_path, ModelNotLoadedError
from scripts.evaluate import generate_answer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Curriculum Q&A API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request ID & Logging Middleware
@app.middleware("http")
async def request_middleware(request: Request, call_next):
    """Middleware to add request ID and log latency."""
    request_id = str(uuid.uuid4())
    start_time = time.time()
    
    # Process request
    response = await call_next(request)
    
    process_time_ms = (time.time() - start_time) * 1000
    
    logger.info(f"[{request_id}] {request.method} {request.url.path} - Latency: {process_time_ms:.2f}ms")
    
    response.headers["X-Request-ID"] = request_id
    return response

@app.on_event("startup")
async def startup_event():
    """Startup event to load the model."""
    logger.info("Loading model on startup...")
    try:
        load_model()
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load model on startup: {e}")

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    try:
        model_path = get_model_path()
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_path=model_path
        )
    except ModelNotLoadedError:
        return HealthResponse(
            status="error",
            model_loaded=False,
            model_path=""
        )

@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    """Generate answer for a single question."""
    if not req.question:
        raise HTTPException(status_code=422, detail="Question cannot be empty")
        
    try:
        model = get_model()
        tokenizer = get_tokenizer()
        
        start_time = time.time()
        answer = generate_answer(model, tokenizer, req.question, req.max_new_tokens)
        latency_ms = (time.time() - start_time) * 1000
        
        return GenerateResponse(
            answer=answer,
            latency_ms=latency_ms,
            model_version=get_model_path()
        )
    except ModelNotLoadedError:
        raise HTTPException(status_code=503, detail="Model not loaded")
    except Exception as e:
        logger.error(f"Generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch", response_model=List[GenerateResponse])
async def batch_generate(reqs: List[GenerateRequest]):
    """Generate answers for a batch of questions."""
    if len(reqs) > 10:
        raise HTTPException(status_code=422, detail="Maximum 10 questions allowed in batch")
        
    results = []
    for req in reqs:
        try:
            model = get_model()
            tokenizer = get_tokenizer()
            
            start_time = time.time()
            answer = generate_answer(model, tokenizer, req.question, req.max_new_tokens)
            latency_ms = (time.time() - start_time) * 1000
            
            results.append(GenerateResponse(
                answer=answer,
                latency_ms=latency_ms,
                model_version=get_model_path()
            ))
        except ModelNotLoadedError:
            raise HTTPException(status_code=503, detail="Model not loaded")
        except Exception as e:
            logger.error(f"Batch generation error: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    return results

@app.get("/benchmark", response_model=BenchmarkResponse)
async def benchmark():
    """Run an internal benchmark."""
    from scripts.evaluate import measure_latency
    try:
        model = get_model()
        tokenizer = get_tokenizer()
        prompts = [f"### Question: Test question {i}?\n### Answer:" for i in range(20)]
        stats = measure_latency(model, tokenizer, prompts)
        
        return BenchmarkResponse(
            num_samples=20,
            avg_latency_ms=stats["p50"], # Using p50 as a proxy for avg in this context
            p95_latency_ms=stats["p95"],
            tokens_per_second=1000.0 / stats["p50"] if stats["p50"] > 0 else 0
        )
    except ModelNotLoadedError:
        raise HTTPException(status_code=503, detail="Model not loaded")
    except Exception as e:
        logger.error(f"Benchmark error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
