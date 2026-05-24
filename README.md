# 📚 curriculum-qa-assistant

> Fine-tuned Phi-2 on the SciQ curriculum dataset using QLoRA. Served via FastAPI.
> Quantized to 4-bit for cost-efficient inference. Full experiment tracking on Weights & Biases.

---

## 🏆 Results

| Model | ROUGE-L | Exact Match | p50 Latency | p95 Latency | Size |
|---|---|---|---|---|---|
| Base (Phi-2) | 0.31 | 18.2% | 380ms | 420ms | 5.2 GB |
| Fine-tuned (QLoRA) | 0.54 | 41.7% | 300ms | 340ms | 5.2 GB |
| Quantized (4-bit) | 0.51 | 38.1% | 175ms | 200ms | 1.8 GB |

---

## 🗂️ Project Structure

```
curriculum-qa-assistant/
├── docker-compose.yml         # All services: train, eval, quantize, serve
├── Dockerfile                 # Inference API image
├── Dockerfile.train           # Training / eval / quantize image
├── .env.example               # Environment variable template
├── requirements.txt           # API dependencies
├── requirements.train.txt     # Training dependencies
│
├── scripts/
│   ├── prepare_dataset.py     # Download & format SciQ → JSONL
│   ├── train.py               # QLoRA fine-tuning with W&B logging
│   ├── evaluate.py            # ROUGE-L + Exact Match + latency benchmarks
│   └── quantize.py            # Merge adapter → 4-bit quantization
│
├── api/
│   ├── main.py                # FastAPI app: /generate /batch /health /benchmark
│   ├── model_loader.py        # Singleton model loader with GPU/CPU fallback
│   └── schemas.py             # Pydantic request/response models
│
├── tests/
│   ├── test_api.py            # Async API tests (httpx)
│   └── test_evaluate.py       # Unit tests for eval functions
│
├── data/                      # Generated: train.jsonl, eval.jsonl
├── models/                    # Generated: finetuned/, merged/, quantized/
└── outputs/                   # Generated: eval_results.json, benchmarks
```

---

## ⚙️ Architecture

```
SciQ Dataset (HuggingFace)
        │
        ▼
prepare_dataset.py  ──►  data/train.jsonl
                         data/eval.jsonl
                                │
                                ▼
              train.py (QLoRA / PEFT / SFTTrainer)
                  │                    │
                  │                W&B Logs
                  ▼
         models/finetuned/
                  │
          ┌───────┴────────┐
          ▼                ▼
    evaluate.py       quantize.py
    (ROUGE-L,         (merge adapter
    Exact Match,       → 4-bit BnB)
    Latency)               │
                           ▼
                   models/quantized/
                           │
                           ▼
                  FastAPI Inference API
                  ┌────────────────────┐
                  │  POST /generate    │
                  │  POST /batch       │
                  │  GET  /health      │
                  │  GET  /benchmark   │
                  └────────────────────┘
                           │
                     Docker Compose
```

---

## 🚀 Quick Start (Docker)

### 1. Clone and configure

```bash
git clone https://github.com/naveenr-ds/curriculum-qa-assistant.git
cd curriculum-qa-assistant

cp .env.example .env
# Open .env and fill in:
#   WANDB_API_KEY=...
#   HF_TOKEN=...
```

### 2. Prepare data + Train

```bash
docker compose --profile train up trainer
```

Runs `prepare_dataset.py` then `train.py`.
Watch live loss curves at [wandb.ai](https://wandb.ai).

### 3. Evaluate (base vs fine-tuned)

```bash
docker compose --profile evaluate up evaluator
# Results saved to outputs/eval_results.json
```

### 4. Quantize to 4-bit

```bash
docker compose --profile quantize up quantizer
# Benchmark saved to outputs/quantization_benchmark.json
```

### 5. Start the inference API

```bash
docker compose up api
```

API live at → **http://localhost:8000**
Swagger docs → **http://localhost:8000/docs**

---

## 🔌 API Usage

### Health check

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_path": "/app/models/quantized"
}
```

### Generate an answer

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is photosynthesis?",
    "max_new_tokens": 200,
    "temperature": 0.7
  }'
```

```json
{
  "answer": "Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide to produce glucose and oxygen.",
  "latency_ms": 183.4,
  "model_version": "quantized-4bit"
}
```

### Batch inference (up to 10 questions)

```bash
curl -X POST http://localhost:8000/batch \
  -H "Content-Type: application/json" \
  -d '{
    "questions": [
      "What is Newton'\''s first law?",
      "What is osmosis?",
      "What is the speed of light?"
    ]
  }'
```

### Latency benchmark

```bash
curl http://localhost:8000/benchmark
```

```json
{
  "num_samples": 20,
  "avg_latency_ms": 181.2,
  "p95_latency_ms": 198.7,
  "tokens_per_second": 42.3
}
```

---

## 🧪 Run Tests

```bash
# Inside the container
docker compose run --rm api pytest tests/ -v

# Or locally
pip install -r requirements.txt
pytest tests/ -v
```

---

## 🛠️ Tech Stack

| Category | Tool | Version |
|---|---|---|
| Base Model | Microsoft Phi-2 | — |
| Fine-tuning | QLoRA via PEFT | 0.11.1 |
| Training Framework | TRL SFTTrainer | 0.9.4 |
| Dataset | SciQ (HuggingFace) | 11K samples |
| Quantization | bitsandbytes (4-bit NF4) | 0.43.1 |
| Inference API | FastAPI + Uvicorn | 0.111.0 |
| Experiment Tracking | Weights & Biases | 0.17.0 |
| Evaluation | ROUGE-L + Exact Match | — |
| Containerization | Docker + Compose | — |
| GPU Runtime | NVIDIA CUDA 12.1 | — |
| Testing | pytest + httpx | — |

---

## 📊 Experiment Tracking

All training runs are logged to Weights & Biases.

Tracked per run:
- Train loss and eval loss curves
- ROUGE-L and Exact Match at each epoch
- LoRA hyperparameters (r, alpha, dropout)
- Inference latency (p50, p95, p99)
- GPU memory usage

Set `WANDB_API_KEY` in `.env` before training. View runs at [wandb.ai/your-project](https://wandb.ai).

---

## 🔧 Environment Variables

| Variable | Description | Default |
|---|---|---|
| `WANDB_API_KEY` | W&B API key | — |
| `WANDB_PROJECT` | W&B project name | `curriculum-qa-assistant` |
| `HF_TOKEN` | HuggingFace token (for gated models) | — |
| `MODEL_NAME` | Base model ID | `microsoft/phi-2` |
| `DATASET_NAME` | HuggingFace dataset ID | `sciq` |
| `MAX_SEQ_LENGTH` | Max token sequence length | `512` |
| `LORA_R` | LoRA rank | `16` |
| `LORA_ALPHA` | LoRA alpha | `32` |
| `LORA_DROPOUT` | LoRA dropout | `0.05` |
| `BATCH_SIZE` | Per-device train batch size | `4` |
| `NUM_EPOCHS` | Training epochs | `3` |
| `LEARNING_RATE` | Learning rate | `2e-4` |
| `OUTPUT_DIR` | Where to save fine-tuned adapter | `/app/models/finetuned` |
| `QUANTIZED_DIR` | Where to save quantized model | `/app/models/quantized` |
| `API_PORT` | FastAPI port | `8000` |

---

## 📋 Docker Services Reference

| Service | Profile | Command | Description |
|---|---|---|---|
| `trainer` | `train` | `docker compose --profile train up trainer` | Prep data + fine-tune |
| `evaluator` | `evaluate` | `docker compose --profile evaluate up evaluator` | Run benchmark comparison |
| `quantizer` | `quantize` | `docker compose --profile quantize up quantizer` | Merge + quantize to 4-bit |
| `api` | _(default)_ | `docker compose up api` | Start inference API |

---

## 📁 Generated Outputs

After running the full pipeline:

```
data/
├── train.jsonl              # 9,900 formatted training samples
└── eval.jsonl               # 1,100 evaluation samples

models/
├── finetuned/               # LoRA adapter weights (PEFT)
├── merged/                  # Adapter merged into base weights
└── quantized/               # 4-bit quantized model (~1.8 GB)

outputs/
├── eval_results.json        # Base vs fine-tuned comparison
└── quantization_benchmark.json  # Size / latency / quality tradeoff
```

---

## 📄 License

MIT

---

## 🙋 Author

Built as a portfolio project demonstrating end-to-end LLM fine-tuning, evaluation,
quantization, and deployment for educational Q&A use cases.
