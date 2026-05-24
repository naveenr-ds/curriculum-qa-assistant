import argparse
import json
import os
import time
import numpy as np
from typing import Tuple, List, Dict, Any
from dotenv import load_dotenv
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from rouge_score import rouge_scorer

def load_model_and_tokenizer(model_path: str, is_peft: bool = False) -> Tuple[Any, Any]:
    """
    Load model and tokenizer.
    
    Args:
        model_path (str): The path or name of the model.
        is_peft (bool): Whether the model is a PEFT model.
        
    Returns:
        Tuple[Any, Any]: The loaded model and tokenizer.
    """
    base_model_name = os.getenv("MODEL_NAME", "microsoft/phi-2")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if is_peft:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name, 
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
        model = PeftModel.from_pretrained(base_model, model_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
        
    return model, tokenizer

def generate_answer(model: Any, tokenizer: Any, question: str, max_new_tokens: int = 150) -> str:
    """
    Generate an answer for a given question.
    
    Args:
        model (Any): The model to generate with.
        tokenizer (Any): The tokenizer to use.
        question (str): The question string.
        max_new_tokens (int): Max tokens to generate.
        
    Returns:
        str: The generated answer.
    """
    prompt = f"### Question: {question}\n### Answer:"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id
        )
        
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Extract only the answer part
    if "### Answer:" in generated:
        return generated.split("### Answer:")[1].strip()
    return generated.strip()

def compute_exact_match(predictions: List[str], references: List[str]) -> float:
    """
    Compute exact match score.
    
    Args:
        predictions (List[str]): List of predicted answers.
        references (List[str]): List of reference answers.
        
    Returns:
        float: The exact match ratio.
    """
    matches = sum(1 for p, r in zip(predictions, references) if p.strip().lower() == r.strip().lower())
    return matches / len(predictions) if predictions else 0.0

def compute_rouge_l(predictions: List[str], references: List[str]) -> float:
    """
    Compute ROUGE-L score.
    
    Args:
        predictions (List[str]): List of predicted answers.
        references (List[str]): List of reference answers.
        
    Returns:
        float: The average ROUGE-L f-measure.
    """
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = [scorer.score(r, p)['rougeL'].fmeasure for p, r in zip(predictions, references)]
    return float(np.mean(scores)) if scores else 0.0

def measure_latency(model: Any, tokenizer: Any, prompts: List[str]) -> Dict[str, float]:
    """
    Measure generation latency.
    
    Args:
        model (Any): The model.
        tokenizer (Any): The tokenizer.
        prompts (List[str]): A list of prompts to measure.
        
    Returns:
        Dict[str, float]: Dictionary with p50, p95, p99 latencies in ms.
    """
    latencies = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        start = time.time()
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=50, pad_token_id=tokenizer.eos_token_id)
        if device == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.time() - start) * 1000)
        
    if not latencies:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        
    return {
        "p50": float(np.percentile(latencies, 50)),
        "p95": float(np.percentile(latencies, 95)),
        "p99": float(np.percentile(latencies, 99))
    }

def evaluate_model(model: Any, tokenizer: Any, eval_data: List[Dict[str, Any]], num_samples: int) -> Dict[str, float]:
    """
    Evaluate a model on the eval dataset.
    
    Args:
        model (Any): The model to evaluate.
        tokenizer (Any): The tokenizer.
        eval_data (List[Dict[str, Any]]): The evaluation dataset.
        num_samples (int): Max samples to evaluate.
        
    Returns:
        Dict[str, float]: Dictionary of evaluation metrics.
    """
    predictions = []
    references = []
    prompts = []
    
    for item in eval_data[:num_samples]:
        text = item.get("text", "")
        if "### Answer:" in text:
            parts = text.split("### Answer:")
            question_part = parts[0].replace("### Question:", "").strip()
            answer_part = parts[1].strip()
            
            prompts.append(f"### Question: {question_part}\n### Answer:")
            references.append(answer_part)
            pred = generate_answer(model, tokenizer, question_part)
            predictions.append(pred)
            
    em = compute_exact_match(predictions, references)
    rouge_l = compute_rouge_l(predictions, references)
    latency_stats = measure_latency(model, tokenizer, prompts[:min(len(prompts), 50)])
    
    return {
        "rouge_l": rouge_l,
        "exact_match": em,
        "p50_latency": latency_stats["p50"],
        "p95_latency": latency_stats["p95"]
    }

def main() -> None:
    """Main evaluation function."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate base and finetuned models.")
    parser.add_argument("--base-model", type=str, default=os.getenv("MODEL_NAME", "microsoft/phi-2"))
    parser.add_argument("--finetuned-model", type=str, default=os.getenv("OUTPUT_DIR", "/app/models/finetuned"))
    parser.add_argument("--eval-data", type=str, default="data/eval.jsonl")
    parser.add_argument("--output-file", type=str, default="outputs/eval_results.json")
    parser.add_argument("--num-samples", type=int, default=200)
    args = parser.parse_args()

    eval_data = []
    if os.path.exists(args.eval_data):
        with open(args.eval_data, "r") as f:
            for line in f:
                eval_data.append(json.loads(line))
    
    if not eval_data:
        print(f"Warning: No eval data found at {args.eval_data}")
        eval_data = [{"text": "### Question: Test?\n### Answer: Yes"}] * args.num_samples

    print("Evaluating Base Model...")
    base_model, tokenizer = load_model_and_tokenizer(args.base_model, is_peft=False)
    base_results = evaluate_model(base_model, tokenizer, eval_data, args.num_samples)
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    print("Evaluating Fine-tuned Model...")
    if os.path.exists(args.finetuned_model):
        ft_model, ft_tokenizer = load_model_and_tokenizer(args.finetuned_model, is_peft=True)
        ft_results = evaluate_model(ft_model, ft_tokenizer, eval_data, args.num_samples)
        del ft_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print("Fine-tuned model not found, skipping.")
        ft_results = {"rouge_l": 0, "exact_match": 0, "p50_latency": 0, "p95_latency": 0}
        
    # Print comparison
    print(f"\n{'Model':<15} | {'ROUGE-L':<7} | {'Exact Match':<11} | {'p50 Latency':<11} | {'p95 Latency'}")
    print("-" * 65)
    print(f"{'Base (' + args.base_model.split('/')[-1] + ')':<15} | {base_results['rouge_l']:.2f}    | {base_results['exact_match']*100:.1f}%       | {base_results['p50_latency']:.0f}ms       | {base_results['p95_latency']:.0f}ms")
    print(f"{'Fine-tuned':<15} | {ft_results['rouge_l']:.2f}    | {ft_results['exact_match']*100:.1f}%       | {ft_results['p50_latency']:.0f}ms       | {ft_results['p95_latency']:.0f}ms")
    
    # Save output
    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    with open(args.output_file, "w") as f:
        json.dump({"base": base_results, "finetuned": ft_results}, f, indent=2)

if __name__ == "__main__":
    main()
