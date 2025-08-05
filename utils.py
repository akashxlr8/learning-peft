#!/usr/bin/env python3
"""
Utility script for LoRA model operations.
Provides command-line interface for common tasks.
"""

import argparse
import sys
from main_with_config import LoRAModelManager, create_sample_config


def train_model(args):
    """Train a new LoRA model."""
    print(f"Training LoRA model with config: {args.config}")
    
    manager = LoRAModelManager(args.config)
    manager.load_base_model()
    manager.apply_lora()
    manager.save_lora_model()
    
    print("Training completed successfully!")


def generate_text(args):
    """Generate text using trained model."""
    print(f"Generating text: '{args.prompt}'")
    
    manager = LoRAModelManager(args.config)
    
    if args.compare:
        # Load both models for comparison
        manager.load_base_model()
        manager.load_lora_model()
        manager.load_tokenizer()
        
        base_text, lora_text = manager.compare_models(
            args.prompt, 
            max_new_tokens=args.max_tokens,
            temperature=args.temperature
        )
        
        print(f"\nPrompt: {args.prompt}")
        print(f"Base model: {base_text}")
        print(f"LoRA model: {lora_text}")
    else:
        # Generate with selected model
        if args.use_base:
            manager.load_base_model()
            use_lora = False
        else:
            manager.load_lora_model()
            use_lora = True
            
        manager.load_tokenizer()
        
        generated = manager.generate_text(
            args.prompt,
            use_lora=use_lora,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature
        )
        
        model_type = "Base" if args.use_base else "LoRA"
        print(f"\n{model_type} model output: {generated}")


def create_config(args):
    """Create a sample configuration file."""
    create_sample_config()
    print(f"Configuration file created at: {args.output}")


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(description="LoRA Model Utility")
    parser.add_argument("--config", "-c", default="config.json", 
                       help="Path to configuration file")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train a new LoRA model")
    
    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate text")
    gen_parser.add_argument("prompt", help="Text prompt for generation")
    gen_parser.add_argument("--max-tokens", type=int, default=10,
                           help="Maximum new tokens to generate")
    gen_parser.add_argument("--temperature", type=float, default=0.7,
                           help="Sampling temperature")
    gen_parser.add_argument("--use-base", action="store_true",
                           help="Use base model instead of LoRA")
    gen_parser.add_argument("--compare", action="store_true",
                           help="Compare base and LoRA model outputs")
    
    # Config command
    config_parser = subparsers.add_parser("config", help="Create sample configuration")
    config_parser.add_argument("--output", default="config.json",
                              help="Output configuration file path")
    
    args = parser.parse_args()
    
    if args.command == "train":
        train_model(args)
    elif args.command == "generate":
        generate_text(args)
    elif args.command == "config":
        create_config(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
