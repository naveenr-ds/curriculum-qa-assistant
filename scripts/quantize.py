import os
import json
import torch
import shutil
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from scripts.evaluate import measure_latency, evaluate_model

def get_dir_size(path: str) -> float:
    """Get the size of a directory in GB."""
    total_size = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                total_size += os.path.getsize(fp)
    return total_size / (1024 ** 3)

def main() -> None:
    """Main quantization script."""
    load_dotenv()
    
    base_model_name = os.getenv("MODEL_NAME", "microsoft/phi-2")
    finetuned_dir = os.getenv("OUTPUT_DIR", "/app/models/finetuned")
    merged_dir = "/app/models/merged" if "OUTPUT_DIR" in os.environ else "models/merged"
    quantized_dir = os.getenv("QUANTIZED_DIR", "/app/models/quantized")
    
    print(f"Loading finetuned model from {finetuned_dir}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )
    model = PeftModel.from_pretrained(base_model, finetuned_dir)
    
    print("Merging adapter weights...")
    merged_model = model.merge_and_unload()
    
    os.makedirs(merged_dir, exist_ok=True)
    print(f"Saving merged model to {merged_dir}...")
    merged_model.save_pretrained(merged_dir)
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(merged_dir)
    
    del merged_model
    del model
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    print("Loading merged model and quantizing to 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16
    )
    
    quantized_model = AutoModelForCausalLM.from_pretrained(
        merged_dir,
        quantization_config=bnb_config,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True
    )
    
    os.makedirs(quantized_dir, exist_ok=True)
    print(f"Saving quantized model to {quantized_dir}...")
    quantized_model.save_pretrained(quantized_dir)
    tokenizer.save_pretrained(quantized_dir)
    
    # Benchmarking
    print("Benchmarking...")
    prompts = [f"### Question: Describe process {i}.\n### Answer:" for i in range(50)]
    
    # Mock some eval data for ROUGE-L
    eval_data = [{"text": "### Question: Test?\n### Answer: Yes"}] * 100
    if os.path.exists("data/eval.jsonl"):
        eval_data = []
        with open("data/eval.jsonl", "r") as f:
            for i, line in enumerate(f):
                if i >= 100:
                    break
                eval_data.append(json.loads(line))
                
    # Quantized benchmark
    q_stats = measure_latency(quantized_model, tokenizer, prompts)
    q_eval = evaluate_model(quantized_model, tokenizer, eval_data, 100)
    q_size = get_dir_size(quantized_dir)
    
    del quantized_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    # Reload merged (fp16) for benchmark
    fp16_model = AutoModelForCausalLM.from_pretrained(
        merged_dir,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )
    fp16_stats = measure_latency(fp16_model, tokenizer, prompts)
    fp16_eval = evaluate_model(fp16_model, tokenizer, eval_data, 100)
    fp16_size = get_dir_size(merged_dir)
    
    print("\nBenchmark Results:")
    print(f"{'Version':<15} | {'Size':<5} | {'p50 Latency':<11} | {'p95 Latency':<11} | {'ROUGE-L'}")
    print("-" * 65)
    print(f"{'Fine-tuned fp16':<15} | {fp16_size:.1f}GB | {fp16_stats['p50']:.0f}ms       | {fp16_stats['p95']:.0f}ms       | {fp16_eval['rouge_l']:.2f}")
    print(f"{'Quantized 4-bit':<15} | {q_size:.1f}GB | {q_stats['p50']:.0f}ms       | {q_stats['p95']:.0f}ms       | {q_eval['rouge_l']:.2f}")
    
    results = {
        "fp16": {
            "size_gb": fp16_size,
            "p50_latency_ms": fp16_stats['p50'],
            "p95_latency_ms": fp16_stats['p95'],
            "rouge_l": fp16_eval['rouge_l']
        },
        "quantized_4bit": {
            "size_gb": q_size,
            "p50_latency_ms": q_stats['p50'],
            "p95_latency_ms": q_stats['p95'],
            "rouge_l": q_eval['rouge_l']
        }
    }
    
    out_file = "outputs/quantization_benchmark.json"
    os.makedirs("outputs", exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved benchmark results to {out_file}")

if __name__ == "__main__":
    main()
