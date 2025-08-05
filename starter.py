# main.py
# Ensure you have the necessary libraries installed:
# pip install transformers torch peft accelerate

import torch
from peft import LoraConfig, get_peft_model, AutoPeftModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

# --- 1. Setup and Configuration ---
# Define the base model and the directory to save our LoRA adapter
base_model_id = "gpt2"
lora_adapter_dir = "gpt2-lora-adapter"

print("Step 1: Setting up LoRA configuration...")
# Create a LoRA configuration.
# r: the dimension of the low-rank matrices
# lora_alpha: the scaling factor for the LoRA matrices
# target_modules: the specific modules (like attention layers) to apply LoRA to.
#                 For GPT-2, 'c_attn' is a common choice for attention weights.
# lora_dropout: dropout probability for LoRA layers
# bias: specifies if the bias parameters should be trained. 'none' means no bias training.
config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["c_attn"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
print("LoRA Config created.")

# --- 2. Load Base Model and Apply LoRA ---
print("\nStep 2: Loading base model and applying LoRA...")
# Load the pre-trained base model (GPT-2)
# We use device_map="auto" to automatically place the model on available hardware (GPU/CPU)
model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    device_map="cuda" if torch.cuda.is_available() else "cpu"
)
print(f"Base model '{base_model_id}' loaded.")

# Apply the LoRA configuration to the base model to create the PEFT model
lora_model = get_peft_model(model, config)
print("PEFT model with LoRA created.")

# --- 3. Verify Trainable Parameters ---
print("\nStep 3: Verifying trainable parameters...")
# This function is a key feature of PEFT. It shows how many parameters are
# actually being trained. With LoRA, this number is a tiny fraction of the total.
lora_model.print_trainable_parameters()

# --- 4. Save the LoRA Adapter ---
print(f"\nStep 4: Saving the LoRA adapter to '{lora_adapter_dir}'...")
# This saves only the LoRA adapter weights (the new, small matrices),
# not the entire base model. This is why LoRA is so efficient for storage.
lora_model.save_pretrained(lora_adapter_dir)
print("Adapter saved successfully.")

# It's good practice to free up memory if you're done with a model
del model
del lora_model
torch.cuda.empty_cache() # Clear GPU cache if using CUDA

# --- 5. Load the Saved LoRA Model for Inference ---
print("\nStep 5: Loading the model with the LoRA adapter for inference...")
# This class method automatically loads the base model and then injects
# the saved LoRA adapter weights into it.
# We again use device_map="auto" for automatic hardware placement.
inference_model = AutoPeftModelForCausalLM.from_pretrained(
    lora_adapter_dir,
    device_map="cuda" if torch.cuda.is_available() else "cpu"
)
print("Inference model loaded successfully.")

# --- 6. Generate Text ---
print("\nStep 6: Generating text with the LoRA-adapted model...")
# Load the tokenizer associated with the base model
tokenizer = AutoTokenizer.from_pretrained(base_model_id)
# Set a padding token if it doesn't have one. GPT-2 doesn't, so we use the EOS token.
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# Prepare the input prompt
prompt = "Hello, my name is "
print(f"Input Prompt: '{prompt}'")
# Move inputs to the same device as the model
device = inference_model.device
inputs = tokenizer(prompt, return_tensors="pt").to(device)

# Generate text. Note that we are using `inference_model.generate`,
# not the original `model.generate`.
# max_new_tokens: The maximum number of new tokens to generate.
# eos_token_id: The token ID that signals the end of a sequence.
outputs = inference_model.generate(
    **inputs,
    max_new_tokens=200,
    eos_token_id=tokenizer.eos_token_id
)

# Decode the generated tokens into a string and print it
generated_text = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
print("\n--- Generated Output ---")
print(generated_text)
print("------------------------")

