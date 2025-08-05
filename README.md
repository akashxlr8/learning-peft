# LoRA Model Manager

A modular Python framework for Parameter-Efficient Fine-Tuning (PEFT) using LoRA (Low-Rank Adaptation) with comprehensive logging and configuration management.

## Features

- **Modular Design**: Clean separation of concerns with dedicated classes for model management and configuration
- **Comprehensive Logging**: Detailed logging to both console and file with configurable log levels
- **Configuration Management**: JSON-based configuration system for easy parameter tuning
- **Error Handling**: Robust error handling with informative error messages
- **Model Comparison**: Built-in functionality to compare base model vs LoRA model outputs
- **Command Line Interface**: Utility script for common operations
- **Type Hints**: Full type annotations for better code documentation and IDE support

## Project Structure

```
├── main.py                 # Original simple implementation
├── main_with_config.py     # Enhanced modular implementation with configuration
├── config.py              # Configuration management system
├── utils.py               # Command-line utility script
├── requirements.txt       # Python dependencies
├── config.json            # Configuration file (auto-generated)
├── lora_model.log         # Log file (auto-generated)
└── gpt-lora/              # LoRA model directory
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── README.md
```

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Create a sample configuration file:
```python
python utils.py config
```

## Usage

### Basic Usage

```python
from main_with_config import LoRAModelManager

# Initialize the manager
manager = LoRAModelManager()

# Load and prepare models
manager.load_base_model()
manager.apply_lora()
manager.save_lora_model()

# Load tokenizer and generate text
manager.load_tokenizer()
text = manager.generate_text("Hello, my name is")
print(text)
```

### Command Line Interface

Train a new LoRA model:
```bash
python utils.py train
```

Generate text with comparison:
```bash
python utils.py generate "Hello, my name is" --compare --max-tokens 20
```

Generate text with base model only:
```bash
python utils.py generate "The weather today is" --use-base --temperature 0.8
```

### Configuration

The system uses a JSON configuration file (`config.json`) that allows you to customize:

- **Model Settings**: Base model name, save directory
- **LoRA Parameters**: Rank (r), alpha, dropout, bias, task type
- **Generation Settings**: Max tokens, temperature, sampling
- **Logging**: Log level, log file location

Example configuration:
```json
{
  "model": {
    "base_model_name": "gpt2",
    "save_directory": "gpt-lora"
  },
  "lora": {
    "r": 8,
    "lora_alpha": 32,
    "lora_dropout": 0.1,
    "bias": "none",
    "task_type": "CAUSAL_LM"
  },
  "generation": {
    "max_new_tokens": 10,
    "temperature": 0.7,
    "do_sample": true
  },
  "logging": {
    "level": "INFO",
    "log_file": "lora_model.log"
  }
}
```

## Classes and Methods

### LoRAModelManager

Main class for managing LoRA operations:

- `load_base_model()`: Load the base transformer model
- `create_lora_config()`: Create LoRA configuration from settings
- `apply_lora()`: Apply LoRA adaptation to the base model
- `save_lora_model()`: Save the trained LoRA model
- `load_lora_model()`: Load a previously saved LoRA model
- `load_tokenizer()`: Load the tokenizer for text processing
- `generate_text()`: Generate text using base or LoRA model
- `compare_models()`: Compare outputs from both models

### Config

Configuration management class:

- `get(key_path, default)`: Get configuration value using dot notation
- `update(key_path, value)`: Update configuration value
- `save_config()`: Save current configuration to file

## Logging

The system provides comprehensive logging with:

- **Console Output**: Real-time feedback during operations
- **File Logging**: Persistent log storage for debugging
- **Configurable Levels**: DEBUG, INFO, WARNING, ERROR
- **Structured Messages**: Timestamp, logger name, level, and message

Log messages include:
- Model loading/saving operations
- LoRA application progress
- Text generation requests
- Error conditions with stack traces

## Error Handling

Robust error handling includes:

- **Model Loading Errors**: Clear messages for missing models or files
- **Configuration Errors**: Validation of configuration parameters
- **Generation Errors**: Handling of tokenization and generation failures
- **File System Errors**: Proper handling of missing directories or files

## Advanced Usage

### Custom LoRA Configuration

```python
from peft import LoraConfig

# Create custom LoRA config
custom_config = LoraConfig(
    r=16,  # Higher rank for more parameters
    lora_alpha=64,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

manager = LoRAModelManager()
manager.load_base_model()
manager.apply_lora(custom_config)
```

### Batch Text Generation

```python
prompts = [
    "The future of AI is",
    "Climate change will",
    "Technology helps us"
]

manager = LoRAModelManager()
manager.load_lora_model()
manager.load_tokenizer()

for prompt in prompts:
    output = manager.generate_text(prompt, max_new_tokens=20)
    print(f"Prompt: {prompt}")
    print(f"Output: {output}\n")
```

### Configuration Updates

```python
from config import Config

config = Config()
# Update LoRA rank
config.update('lora.r', 16)
# Update generation temperature
config.update('generation.temperature', 0.9)
# Save changes
config.save_config()
```

## Dependencies

- `torch`: PyTorch deep learning framework
- `transformers`: Hugging Face transformers library
- `peft`: Parameter-Efficient Fine-Tuning library
- `accelerate`: Hugging Face acceleration library
- `safetensors`: Safe tensor serialization

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add comprehensive logging to new features
4. Update configuration schema if needed
5. Add type hints to all functions
6. Submit a pull request

## License

This project is open source and available under the MIT License.
