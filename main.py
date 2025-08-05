import logging
import os
from typing import Optional
from peft import LoraConfig, get_peft_model, AutoPeftModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer


class LoRAModelManager:
    """A class to manage LoRA model operations with proper logging."""
    
    def __init__(self, model_name: str = "gpt2", save_dir: str = "gpt-lora"):
        """
        Initialize the LoRA Model Manager.
        
        Args:
            model_name (str): Name of the base model to use
            save_dir (str): Directory to save the LoRA model
        """
        self.model_name = model_name
        self.save_dir = save_dir
        self.logger = self._setup_logging()
        self.base_model = None
        self.lora_model = None
        self.tokenizer = None
    
    def _setup_logging(self) -> logging.Logger:
        """Set up logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('lora_model.log'),
                logging.StreamHandler()
            ]
        )
        return logging.getLogger(__name__)
    
    def load_base_model(self) -> None:
        """Load the base model for LoRA fine-tuning."""
        try:
            self.logger.info(f"Loading base model: {self.model_name}")
            self.base_model = AutoModelForCausalLM.from_pretrained(self.model_name)
            self.logger.info("Base model loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load base model: {e}")
            raise
    
    def create_lora_config(self, r: int = 8, lora_alpha: int = 32, 
                          lora_dropout: float = 0.1) -> LoraConfig:
        """
        Create LoRA configuration.
        
        Args:
            r (int): LoRA rank
            lora_alpha (int): LoRA alpha parameter
            lora_dropout (float): LoRA dropout rate
            
        Returns:
            LoraConfig: The LoRA configuration object
        """
        self.logger.info(f"Creating LoRA config with r={r}, alpha={lora_alpha}, dropout={lora_dropout}")
        return LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM"
        )
    
    def apply_lora(self, config: Optional[LoraConfig] = None) -> None:
        """
        Apply LoRA to the base model.
        
        Args:
            config (Optional[LoraConfig]): LoRA configuration. If None, uses default config.
        """
        if self.base_model is None:
            raise ValueError("Base model not loaded. Call load_base_model() first.")
        
        if config is None:
            config = self.create_lora_config()
        
        try:
            self.logger.info("Applying LoRA to base model")
            self.lora_model = get_peft_model(self.base_model, config)
            self.logger.info("LoRA applied successfully")
            
            # Print trainable parameters
            trainable_params = self.lora_model.print_trainable_parameters()
            self.logger.info("Trainable parameters information logged")
            
        except Exception as e:
            self.logger.error(f"Failed to apply LoRA: {e}")
            raise
    
    def save_lora_model(self) -> None:
        """Save the LoRA model to disk."""
        if self.lora_model is None:
            raise ValueError("LoRA model not created. Call apply_lora() first.")
        
        try:
            self.logger.info(f"Saving LoRA model to: {self.save_dir}")
            self.lora_model.save_pretrained(self.save_dir)
            self.logger.info("LoRA model saved successfully")
        except Exception as e:
            self.logger.error(f"Failed to save LoRA model: {e}")
            raise
    
    def load_lora_model(self) -> None:
        """Load a previously saved LoRA model."""
        if not os.path.exists(self.save_dir):
            raise FileNotFoundError(f"LoRA model directory not found: {self.save_dir}")
        
        try:
            self.logger.info(f"Loading LoRA model from: {self.save_dir}")
            self.lora_model = AutoPeftModelForCausalLM.from_pretrained(self.save_dir)
            self.logger.info("LoRA model loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load LoRA model: {e}")
            raise
    
    def load_tokenizer(self) -> None:
        """Load the tokenizer for the model."""
        try:
            self.logger.info(f"Loading tokenizer for: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Add padding token if it doesn't exist
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            self.logger.info("Tokenizer loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load tokenizer: {e}")
            raise
    
    def generate_text(self, prompt: str, max_new_tokens: int = 10, 
                     use_lora: bool = True) -> str:
        """
        Generate text using the model.
        
        Args:
            prompt (str): Input prompt for text generation
            max_new_tokens (int): Maximum number of new tokens to generate
            use_lora (bool): Whether to use LoRA model or base model
            
        Returns:
            str: Generated text
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer not loaded. Call load_tokenizer() first.")
        
        model_to_use = self.lora_model if use_lora else self.base_model
        if model_to_use is None:
            model_type = "LoRA" if use_lora else "base"
            raise ValueError(f"{model_type} model not loaded.")
        
        try:
            self.logger.info(f"Generating text with prompt: '{prompt}'")
            inputs = self.tokenizer(prompt, return_tensors="pt")
            
            with self.tokenizer.as_target_tokenizer():
                outputs = model_to_use.generate(
                    input_ids=inputs["input_ids"],
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            self.logger.info("Text generation completed")
            return generated_text
            
        except Exception as e:
            self.logger.error(f"Failed to generate text: {e}")
            raise


def main():
    """Main function to orchestrate the LoRA model workflow."""
    # Initialize the LoRA manager
    lora_manager = LoRAModelManager(model_name="gpt2", save_dir="gpt-lora")
    
    try:
        # Load base model and apply LoRA
        lora_manager.load_base_model()
        lora_manager.apply_lora()
        
        # Save the LoRA model
        lora_manager.save_lora_model()
        
        # Load the saved LoRA model (simulating loading from disk)
        lora_manager.load_lora_model()
        
        # Load tokenizer
        lora_manager.load_tokenizer()
        
        # Generate text
        prompt = "Hello, my name is "
        generated_text = lora_manager.generate_text(prompt, max_new_tokens=10)
        print(f"Generated text: {generated_text}")
        
        # Compare with base model
        lora_manager.load_base_model()  # Reload base model for comparison
        base_generated = lora_manager.generate_text(prompt, max_new_tokens=10, use_lora=False)
        print(f"Base model text: {base_generated}")
        
    except Exception as e:
        lora_manager.logger.error(f"Error in main workflow: {e}")
        raise


if __name__ == "__main__":
    main()
