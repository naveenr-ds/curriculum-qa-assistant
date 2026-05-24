import os
import torch
import wandb
from dotenv import load_dotenv
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

def main() -> None:
    """Main training function."""
    load_dotenv()
    
    # Load env vars
    model_name = os.getenv("MODEL_NAME", "microsoft/phi-2")
    output_dir = os.getenv("OUTPUT_DIR", "/app/models/finetuned")
    batch_size = int(os.getenv("BATCH_SIZE", "4"))
    num_epochs = int(os.getenv("NUM_EPOCHS", "3"))
    learning_rate = float(os.getenv("LEARNING_RATE", "2e-4"))
    max_seq_length = int(os.getenv("MAX_SEQ_LENGTH", "512"))
    lora_r = int(os.getenv("LORA_R", "16"))
    lora_alpha = int(os.getenv("LORA_ALPHA", "32"))
    lora_dropout = float(os.getenv("LORA_DROPOUT", "0.05"))
    wandb_project = os.getenv("WANDB_PROJECT", "curriculum-qa-assistant")
    
    # Initialize W&B
    wandb.init(
        project=wandb_project,
        config={
            "model_name": model_name,
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "learning_rate": learning_rate,
            "max_seq_length": max_seq_length,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout
        }
    )
    
    # Load dataset
    print("Loading datasets...")
    train_dataset = load_dataset("json", data_files="data/train.jsonl", split="train")
    eval_dataset = load_dataset("json", data_files="data/eval.jsonl", split="train")
    
    # Quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16
    )
    
    print(f"Loading model {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        trust_remote_code=True,
        device_map="auto"
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    # LoRA config
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_epochs,
        learning_rate=learning_rate,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="wandb",
        logging_steps=10,
        fp16=True
    )
    
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        tokenizer=tokenizer,
        args=training_args,
    )
    
    print("Starting training...")
    trainer.train()
    
    # Save adapter
    os.makedirs(output_dir, exist_ok=True)
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"Training complete. Adapter saved to {output_dir}")

if __name__ == "__main__":
    main()
