import argparse
import json
import logging
import os
from datasets import load_dataset
from typing import Dict, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def format_sample(sample: Dict[str, Any]) -> Dict[str, str]:
    """
    Format a dataset sample into an instruction-based format.
    
    Args:
        sample (Dict[str, Any]): A single dataset sample.
        
    Returns:
        Dict[str, str]: The formatted sample with 'text' key.
    """
    question = sample.get('question', '')
    answer = sample.get('correct_answer', '')
    
    formatted_text = f"### Question: {question}\n### Answer: {answer}"
    return {"text": formatted_text}

def main():
    """Main function to prepare and save the dataset."""
    parser = argparse.ArgumentParser(description="Prepare SciQ dataset for training.")
    parser.add_argument("--output-dir", type=str, default="data", help="Directory to save the formatted datasets.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    logging.info("Loading sciq dataset from Hugging Face...")
    dataset = load_dataset("sciq")
    
    # We will use the 'train' split and split it ourselves into 90/10, or use the provided train/test.
    # The instructions say "Splits into train (90%) and eval (10%) sets".
    # SciQ usually has train, validation, test. Let's merge and split or just use train and split.
    # Let's concatenate all available splits first, then split to be sure, or just use train.
    # To be perfectly compliant with 90/10:
    combined_dataset = dataset['train']
    split_dataset = combined_dataset.train_test_split(test_size=0.1, seed=42)
    train_data = split_dataset['train']
    eval_data = split_dataset['test']
    
    def save_jsonl(data, filename: str):
        """Helper function to save dataset to JSONL."""
        path = os.path.join(args.output_dir, filename)
        total_len = len(data)
        total_tokens = 0
        with open(path, 'w', encoding='utf-8') as f:
            for i, sample in enumerate(data):
                formatted = format_sample(sample)
                f.write(json.dumps(formatted) + "\n")
                # rough token estimate: words count
                total_tokens += len(formatted["text"].split())
                
                if (i + 1) % 1000 == 0:
                    logging.info(f"Processed {i + 1}/{total_len} samples for {filename}")
        return total_len, total_tokens / total_len if total_len > 0 else 0

    logging.info("Saving training data...")
    train_size, train_avg_len = save_jsonl(train_data, "train.jsonl")
    
    logging.info("Saving evaluation data...")
    eval_size, eval_avg_len = save_jsonl(eval_data, "eval.jsonl")
    
    total_samples = train_size + eval_size
    logging.info(f"Total samples: {total_samples}")
    logging.info(f"Train size: {train_size}")
    logging.info(f"Eval size: {eval_size}")
    logging.info(f"Avg token length (words) - Train: {train_avg_len:.2f}, Eval: {eval_avg_len:.2f}")

if __name__ == "__main__":
    main()
