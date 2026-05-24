from pydantic import BaseModel

class GenerateRequest(BaseModel):
    """Schema for generation requests."""
    question: str
    max_new_tokens: int = 200
    temperature: float = 0.7

class GenerateResponse(BaseModel):
    """Schema for generation responses."""
    answer: str
    latency_ms: float
    model_version: str

class HealthResponse(BaseModel):
    """Schema for health status responses."""
    status: str
    model_loaded: bool
    model_path: str

class BenchmarkResponse(BaseModel):
    """Schema for benchmark responses."""
    num_samples: int
    avg_latency_ms: float
    p95_latency_ms: float
    tokens_per_second: float
