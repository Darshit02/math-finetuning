from unsloth import FastLanguageModel
import torch

MAX_SEQ_LENGTH = 2048
DTYPE = None         
LOAD_IN_4BIT = True  

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Phi-3-mini-4k-instruct",
    max_seq_length = MAX_SEQ_LENGTH,
    dtype = DTYPE,
    load_in_4bit = LOAD_IN_4BIT,
)
print("Model loaded!")
print(f"GPU memory used: {torch.cuda.memory_allocated()/1e9:.2f} GB")

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,  
    lora_alpha = 16,    
    lora_dropout = 0.05,
    target_modules = [ 
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    bias = "none",
    use_gradient_checkpointing = True,
    random_state = 42,
)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable:,} ({100*trainable/total:.2f}% of total)")

from datasets import load_dataset

dataset = load_dataset("json", data_files="math_train.jsonl", split="train")
PROMPT_TEMPLATE = """Below is a math problem. Solve it step by step.

### Problem:
{}

### Solution:
{}"""

EOS_TOKEN = tokenizer.eos_token

def format_examples(examples):
    instructions = examples["instruction"]
    outputs      = examples["output"]
    texts = []
    for inst, out in zip(instructions, outputs):
        text = PROMPT_TEMPLATE.format(inst, out) + EOS_TOKEN
        texts.append(text)
    return {"text": texts}

dataset = dataset.map(format_examples, batched=True)
split    = dataset.train_test_split(test_size=0.1, seed=42)
train_ds = split["train"]
val_ds   = split["test"]

print(f"Train: {len(train_ds)} examples")
print(f"Val:   {len(val_ds)} examples")
print("\nSample formatted example:")
print(train_ds[0]["text"][:500])

from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model           = model,
    tokenizer       = tokenizer,
    train_dataset   = train_ds,
    eval_dataset    = val_ds,
    dataset_text_field = "text",
    max_seq_length  = MAX_SEQ_LENGTH,
    args = TrainingArguments(
        output_dir              = "./math_lora_model",
        num_train_epochs        = 3,           # increase to 5 for better results
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,       # effective batch = 2×4 = 8
        warmup_steps            = 20,
        learning_rate           = 2e-4,
        fp16                    = True,
        logging_steps           = 10,
        evaluation_strategy     = "steps",
        eval_steps              = 50,
        save_steps              = 100,
        save_total_limit        = 2,
        load_best_model_at_end  = True,
        report_to               = "none",
    ),
)
gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"Total GPU memory: {gpu_mem:.1f} GB")
print(f"Used before training: {torch.cuda.memory_allocated()/1e9:.2f} GB")
print("\nStarting training...")

trainer_stats = trainer.train()

print(f"\nTraining complete!")
print(f"Time: {trainer_stats.metrics['train_runtime']/60:.1f} minutes")
print(f"Final loss: {trainer_stats.metrics['train_loss']:.4f}")

