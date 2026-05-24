import os
import logging
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

logger = logging.getLogger(__name__)

class ModelNotLoadedError(Exception):
    """Exception raised when the model has not been loaded."""
    pass

class ModelLoader:
    """Singleton to load and hold the model and tokenizer."""
    _instance = None
    _model = None
    _tokenizer = None
    _model_path = None

    def __new__(cls) -> 'ModelLoader':
        """Singleton pattern."""
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance

    def load(self) -> None:
        """Load model and tokenizer."""
        if self._model is not None:
            return

        base_model_name = os.getenv("MODEL_NAME", "microsoft/phi-2")
        finetuned_dir = os.getenv("OUTPUT_DIR", "/app/models/finetuned")
        quantized_dir = os.getenv("QUANTIZED_DIR", "/app/models/quantized")

        # Determine path
        if os.path.exists(quantized_dir) and os.listdir(quantized_dir):
            self._model_path = quantized_dir
            logger.info(f"Loading quantized model from {quantized_dir}")
        elif os.path.exists(finetuned_dir) and os.listdir(finetuned_dir):
            self._model_path = finetuned_dir
            logger.info(f"Loading finetuned model from {finetuned_dir}")
        else:
            self._model_path = base_model_name
            logger.info(f"Loading base model {base_model_name}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")

        # Load tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        # Load model
        if self._model_path == quantized_dir:
            self._model = AutoModelForCausalLM.from_pretrained(
                self._model_path,
                device_map="auto" if device == "cuda" else None,
                trust_remote_code=True
            )
        elif self._model_path == finetuned_dir:
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                device_map="auto" if device == "cuda" else None,
                trust_remote_code=True,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32
            )
            self._model = PeftModel.from_pretrained(base_model, finetuned_dir)
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                self._model_path,
                device_map="auto" if device == "cuda" else None,
                trust_remote_code=True,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32
            )

        if device == "cuda":
            allocated_memory = torch.cuda.memory_allocated() / (1024**3)
            logger.info(f"Model loaded. GPU memory allocated: {allocated_memory:.2f} GB")

    def get_model(self) -> AutoModelForCausalLM:
        """Get the loaded model."""
        if self._model is None:
            raise ModelNotLoadedError("Model is not loaded. Call load() first.")
        return self._model

    def get_tokenizer(self) -> AutoTokenizer:
        """Get the loaded tokenizer."""
        if self._tokenizer is None:
            raise ModelNotLoadedError("Tokenizer is not loaded. Call load() first.")
        return self._tokenizer
        
    def get_model_path(self) -> str:
        """Get the loaded model path."""
        return self._model_path or ""

# Global instance functions
_loader = ModelLoader()

def get_model() -> AutoModelForCausalLM:
    """Get the singleton model."""
    return _loader.get_model()

def get_tokenizer() -> AutoTokenizer:
    """Get the singleton tokenizer."""
    return _loader.get_tokenizer()

def load_model() -> None:
    """Load the model via the singleton."""
    _loader.load()

def get_model_path() -> str:
    """Get the model path from the singleton."""
    return _loader.get_model_path()
