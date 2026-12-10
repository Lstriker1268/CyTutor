import torch
from pathlib import Path
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

MODEL_ID = "meta-llama/Meta-Llama-3-8B"
BASE_DIR = Path.home() / "cytutor-baseline"
TRAIN_FILE = BASE_DIR / "train.jsonl"
OUTPUT_DIR = BASE_DIR / "llama3-8b-fp16-lora"

# --------------------------------------------------
# 1. Load tokenizer
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --------------------------------------------------
# 2. Load model in plain FP16 (no quantization), so this
#    is a fair comparison against the QLoRA fine-tune of
#    the same base checkpoint
# --------------------------------------------------

print("Loading Llama 3 8B in FP16 (no quantization) for LoRA fine-tuning...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map={"": 0},
)

# Gradient checkpointing needs this when the base model is frozen,
# otherwise backprop into the LoRA adapters has no grad path.
model.enable_input_require_grads()

# --------------------------------------------------
# 3. LoRA configuration (same as the quantized fine-tune)
# --------------------------------------------------

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "v_proj",
    ],
)

# --------------------------------------------------
# 4. Load dataset and format it to match the
#    "Question: ...\nAnswer: ..." prompt used by the
#    baseline/quantized evaluation scripts
# --------------------------------------------------

dataset = load_dataset("json", data_files=str(TRAIN_FILE), split="train")


def format_example(example):
    messages = example["messages"]
    question = next(m["content"] for m in messages if m["role"] == "user")
    answer = next(m["content"] for m in messages if m["role"] == "assistant")
    return {"text": f"Question: {question}\nAnswer: {answer}{tokenizer.eos_token}"}


dataset = dataset.map(format_example, remove_columns=dataset.column_names)

# --------------------------------------------------
# 5. Training configuration
#    - gradient_checkpointing is on to keep activation
#      memory down, since the full FP16 weights alone
#      already use most of a 16GB GPU
#    - trainer-level fp16/bf16 mixed precision is left
#      off (same fix as the quantized fine-tune): the
#      model's own weights are already float16
# --------------------------------------------------

training_args = SFTConfig(
    output_dir=str(OUTPUT_DIR),
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="epoch",
    fp16=False,
    bf16=False,
    max_length=512,
    dataset_text_field="text",
    gradient_checkpointing=True,
    report_to="none",
)

# --------------------------------------------------
# 6. Trainer
# --------------------------------------------------

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=lora_config,
)

# --------------------------------------------------
# 7. Train
# --------------------------------------------------

print("Starting Llama 3 8B FP16 LoRA fine-tuning...", flush=True)

trainer.train()

# --------------------------------------------------
# 8. Save adapter
# --------------------------------------------------

trainer.save_model(str(OUTPUT_DIR))

print("Training complete!")
print(f"Adapter saved to: {OUTPUT_DIR}")
