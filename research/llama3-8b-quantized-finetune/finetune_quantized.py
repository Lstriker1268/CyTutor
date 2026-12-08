import torch
from pathlib import Path
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

MODEL_ID = "meta-llama/Meta-Llama-3-8B"
BASE_DIR = Path.home() / "cytutor-baseline"
TRAIN_FILE = BASE_DIR / "train.jsonl"
OUTPUT_DIR = BASE_DIR / "llama3-8b-int4-lora"

# --------------------------------------------------
# 1. Load tokenizer
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --------------------------------------------------
# 2. Configure 4-bit QLoRA (same quantization as the
#    quantized baseline, so the fine-tune starts from
#    the exact model that was evaluated)
# --------------------------------------------------

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# --------------------------------------------------
# 3. Load model
# --------------------------------------------------

print("Loading Llama 3 8B in 4-bit for QLoRA fine-tuning...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)

model = prepare_model_for_kbit_training(model)

# --------------------------------------------------
# 4. LoRA configuration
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
# 5. Load dataset and format it to match the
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
# 6. Training configuration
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
    report_to="none",
)

# --------------------------------------------------
# 7. Trainer
# --------------------------------------------------

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=lora_config,
)

# --------------------------------------------------
# 8. Train
# --------------------------------------------------

print("Starting Llama 3 8B QLoRA fine-tuning...", flush=True)

trainer.train()

# --------------------------------------------------
# 9. Save adapter
# --------------------------------------------------

trainer.save_model(str(OUTPUT_DIR))

print("Training complete!")
print(f"Adapter saved to: {OUTPUT_DIR}")
