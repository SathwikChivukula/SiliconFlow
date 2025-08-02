# finetune_deepseek.py

import torch
import gc
import json
import os
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
from huggingface_hub import login

# ==============================================================================
# 1. CONFIGURATION PARAMETERS (OPTIMIZED FOR 4GB VRAM)
# ==============================================================================
print("--- Step 1: Defining Configuration ---")

# Model and Dataset
MODEL_NAME = "deepseek-ai/deepseek-coder-1.3b-base"
HF_DATASET_NAME = "bnadimi/PyraNet-Verilog"
HF_DATASET_SPLIT = "train[:10000]"
PROMPT_FIELD = "instruction"
COMPLETION_FIELD = "output"

# Tokenizer Configuration
MAX_LENGTH = 256

# QLoRA / Quantization Configuration
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# LoRA Configuration
LORA_R = 4
LORA_ALPHA = 4
LORA_DROPOUT = 0.05
TARGET_MODULES = "all-linear"

# Training Hyperparameters
NUM_EPOCHS = 3
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 64
LEARNING_RATE = 2e-4
OPTIMIZER = "paged_adamw_8bit"
PRECISION = "fp16"
SAVE_STEPS = 500
EVAL_STEPS = 500
WARMUP_STEPS = 100
MAX_GRAD_NORM = 0.3
OUTPUT_DIR = "./deepseek-coder-1.3b-verilog-finetune"

# ==============================================================================
# 2. HUGGING FACE LOGIN
# ==============================================================================
print("\n--- Step 2: Logging into Hugging Face ---")
login()

# ==============================================================================
# 3. LOAD AND PREPROCESS DATASET
# ==============================================================================
print(f"\n--- Step 3: Loading and Preprocessing Dataset: {HF_DATASET_NAME} ---")

dataset = load_dataset(HF_DATASET_NAME, split=HF_DATASET_SPLIT)

def parse_instruction_field(example):
    """Parses the JSON string in the 'description' field."""
    try:
        instruction_json = json.loads(example['description'])
        example[PROMPT_FIELD] = instruction_json.get("description", "")
        example[COMPLETION_FIELD] = example['code']
    except json.JSONDecodeError:
        example[PROMPT_FIELD] = ""
        example[COMPLETION_FIELD] = example['code']
    return example

dataset = dataset.map(parse_instruction_field, remove_columns=['code', 'description'])
print(f"Dataset loaded with {len(dataset)} examples.")

# ==============================================================================
# 4. TOKENIZE DATASET
# ==============================================================================
print("\n--- Step 4: Tokenizing Dataset ---")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

def create_prompt(instruction, output):
    """Creates the prompt in the official DeepSeek Coder format."""
    return f"### Instruction:\n{instruction}\n### Response:\n{output}{tokenizer.eos_token}"

original_size = len(dataset)
dataset = dataset.filter(
    lambda example: len(tokenizer(create_prompt(example[PROMPT_FIELD], example[COMPLETION_FIELD])).input_ids) <= MAX_LENGTH
)
print(f"Filtered dataset from {original_size} to {len(dataset)} examples to fit MAX_LENGTH={MAX_LENGTH}.")

def tokenize_function(examples):
    """Tokenizes the dataset using the new prompt format."""
    formatted_texts = [create_prompt(inst, out) for inst, out in zip(examples[PROMPT_FIELD], examples[COMPLETION_FIELD])]

    tokenized_output = tokenizer(
        formatted_texts,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length"
    )
    tokenized_output["labels"] = tokenized_output["input_ids"].copy()
    return tokenized_output

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=[PROMPT_FIELD, COMPLETION_FIELD])

train_test_split = tokenized_dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = train_test_split["train"]
eval_dataset = train_test_split["test"]

print(f"Training set size: {len(train_dataset)}")
print(f"Validation set size: {len(eval_dataset)}")

# ==============================================================================
# 5. LOAD MODEL AND APPLY PEFT (QLORA)
# ==============================================================================
print("\n--- Step 5: Loading Model with 4-bit Quantization (QLoRA) ---")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    use_safetensors=True, # ADDED: Forces use of secure safetensors file to bypass vulnerability check
)
model.config.use_cache = False
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=TARGET_MODULES,
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# ==============================================================================
# 6. CONFIGURE AND RUN TRAINING
# ==============================================================================
print("\n--- Step 6: Setting up Training ---")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    optim=OPTIMIZER,
    learning_rate=LEARNING_RATE,
    fp16=(PRECISION == "fp16"),
    bf16=(PRECISION == "bf16"),
    max_grad_norm=MAX_GRAD_NORM,
    warmup_steps=WARMUP_STEPS,
    logging_dir=f"{OUTPUT_DIR}/logs",
    logging_strategy="steps",
    logging_steps=10,
    save_strategy="steps",
    save_steps=SAVE_STEPS,
    eval_strategy="steps",
    eval_steps=EVAL_STEPS,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    report_to="tensorboard",
)

trainer = Trainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    args=training_args,
    tokenizer=tokenizer,
)

gc.collect()
torch.cuda.empty_cache()

print("\n--- Starting Training ---")
trainer.train()
print("--- Training Complete! ---")

# ==============================================================================
# 7. SAVE FINAL MODEL
# ==============================================================================
print(f"\n--- Step 7: Saving Final Model to {OUTPUT_DIR}/final_checkpoint ---")
trainer.save_model(f"{OUTPUT_DIR}/final_checkpoint")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final_checkpoint")
print("--- Model and tokenizer saved successfully. ---")