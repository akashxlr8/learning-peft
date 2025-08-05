import logging
import os
from typing import Optional
from peft import LoraConfig, get_peft_model, AutoPeftModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import Config


class LoRAModelManager:
    """A class to manage LoRA model operations with proper logging and configuration."""
    
    def __init__(self, config_path: str = "config.json"):
        """
        Initialize the LoRA Model Manager.
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config = Config(config_path)
        self.logger = self._setup_logging()
        self.base_model = None
        self.lora_model = None
        self.tokenizer = None
    
    def _setup_logging(self) -> logging.Logger:
        """Set up logging configuration based on config file."""
        log_level = getattr(logging, self.config.get('logging.level', 'INFO'))
        log_file = self.config.get('logging.log_file', 'lora_model.log')
        
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        return logging.getLogger(__name__)
    
    def load_base_model(self) -> None:
        """Load the base model for LoRA fine-tuning."""
        model_name = self.config.get('model.base_model_name')
        try:
            self.logger.info(f"Loading base model: {model_name}")
            self.base_model = AutoModelForCausalLM.from_pretrained(model_name)
            self.logger.info("Base model loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load base model: {e}")
            raise
    
    def create_lora_config(self) -> LoraConfig:
        """
        Create LoRA configuration from config file.
            
        Returns:
            LoraConfig: The LoRA configuration object
        """
        lora_params = {
            'r': self.config.get('lora.r'),
            'lora_alpha': self.config.get('lora.lora_alpha'),
            'lora_dropout': self.config.get('lora.lora_dropout'),
            'bias': self.config.get('lora.bias'),
            'task_type': self.config.get('lora.task_type')
        }
        
        self.logger.info(f"Creating LoRA config with parameters: {lora_params}")
        return LoraConfig(**lora_params)
    
    def apply_lora(self, config: Optional[LoraConfig] = None) -> None:
        """
        Apply LoRA to the base model.
        
        Args:
            config (Optional[LoraConfig]): LoRA configuration. If None, uses config from file.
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
            self.lora_model.print_trainable_parameters()
            self.logger.info("Trainable parameters information displayed")
            
        except Exception as e:
            self.logger.error(f"Failed to apply LoRA: {e}")
            raise
    
    def save_lora_model(self) -> None:
        """Save the LoRA model to disk."""
        if self.lora_model is None:
            raise ValueError("LoRA model not created. Call apply_lora() first.")
        
        save_dir = self.config.get('model.save_directory')
        try:
            self.logger.info(f"Saving LoRA model to: {save_dir}")
            self.lora_model.save_pretrained(save_dir)
            self.logger.info("LoRA model saved successfully")
        except Exception as e:
            self.logger.error(f"Failed to save LoRA model: {e}")
            raise
    
    def load_lora_model(self) -> None:
        """Load a previously saved LoRA model."""
        save_dir = self.config.get('model.save_directory')
        if not os.path.exists(save_dir):
            raise FileNotFoundError(f"LoRA model directory not found: {save_dir}")
        
        try:
            self.logger.info(f"Loading LoRA model from: {save_dir}")
            self.lora_model = AutoPeftModelForCausalLM.from_pretrained(save_dir)
            self.logger.info("LoRA model loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load LoRA model: {e}")
            raise
    
    def load_tokenizer(self) -> None:
        """Load the tokenizer for the model."""
        model_name = self.config.get('model.base_model_name')
        try:
            self.logger.info(f"Loading tokenizer for: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # Add padding token if it doesn't exist
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            self.logger.info("Tokenizer loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load tokenizer: {e}")
            raise
    
    def generate_text(self, prompt: str, use_lora: bool = True, **kwargs) -> str:
        """
        Generate text using the model.
        
        Args:
            prompt (str): Input prompt for text generation
            use_lora (bool): Whether to use LoRA model or base model
            **kwargs: Additional generation parameters (overrides config)
            
        Returns:
            str: Generated text
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer not loaded. Call load_tokenizer() first.")
        
        model_to_use = self.lora_model if use_lora else self.base_model
        if model_to_use is None:
            model_type = "LoRA" if use_lora else "base"
            raise ValueError(f"{model_type} model not loaded.")
        
        # Get generation parameters from config and override with kwargs
        gen_params = {
            'max_new_tokens': self.config.get('generation.max_new_tokens'),
            'temperature': self.config.get('generation.temperature'),
            'do_sample': self.config.get('generation.do_sample'),
            'pad_token_id': None  # Will be set below
        }
        gen_params.update(kwargs)
        
        try:
            self.logger.info(f"Generating text with prompt: '{prompt[:50]}{'...' if len(prompt) > 50 else ''}'")
            inputs = self.tokenizer(prompt, return_tensors="pt")
            
            gen_params['pad_token_id'] = self.tokenizer.eos_token_id
            
            outputs = model_to_use.generate(
                input_ids=inputs["input_ids"],
                **gen_params
            )
            
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            self.logger.info("Text generation completed successfully")
            return generated_text
            
        except Exception as e:
            self.logger.error(f"Failed to generate text: {e}")
            raise
    
    def compare_models(self, prompt: str, **kwargs) -> tuple[str, str]:
        """
        Compare generation between base model and LoRA model.
        
        Args:
            prompt (str): Input prompt for text generation
            **kwargs: Additional generation parameters
            
        Returns:
            tuple[str, str]: (base_model_output, lora_model_output)
        """
        self.logger.info("Comparing base model and LoRA model outputs")
        
        base_output = self.generate_text(prompt, use_lora=False, **kwargs)
        lora_output = self.generate_text(prompt, use_lora=True, **kwargs)
        
        return base_output, lora_output


def create_sample_config():
    """Create a sample configuration file if it doesn't exist."""
    config = Config()
    config.save_config()
    print("Sample configuration created at config.json")


def main():
    """Main function to orchestrate the LoRA model workflow."""
    # Create sample config if needed
    if not os.path.exists("config.json"):
        create_sample_config()
    
    # Initialize the LoRA manager
    lora_manager = LoRAModelManager()
    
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
        
        # Generate and compare text
        prompt = "Hello, my name is "
        base_text, lora_text = lora_manager.compare_models(prompt)
        
        print(f"\nPrompt: {prompt}")
        print(f"Base model output: {base_text}")
        print(f"LoRA model output: {lora_text}")
        
        # Additional examples with different prompts
        test_prompts = [
            "The weather today is",
            "In the future, artificial intelligence will",
            "My favorite hobby is"
        ]
        
        print("\n" + "="*50)
        print("Additional comparison examples:")
        print("="*50)
        
        for test_prompt in test_prompts:
            try:
                base_text, lora_text = lora_manager.compare_models(test_prompt)
                print(f"\nPrompt: {test_prompt}")
                print(f"Base: {base_text}")
                print(f"LoRA: {lora_text}")
            except Exception as e:
                lora_manager.logger.error(f"Error generating for prompt '{test_prompt}': {e}")
        
    except Exception as e:
        print(f"Error in main workflow: {e}")
        raise


if __name__ == "__main__":
    main()
