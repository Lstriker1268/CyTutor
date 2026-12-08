import json
import time
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

MODEL_ID = "meta-llama/Meta-Llama-3-8B"
BASE_DIR = Path.home() / "cytutor-baseline"
ADAPTER_DIR = BASE_DIR / "llama3-8b-int4-lora"
EVAL_FILE = BASE_DIR / "networking_eval.jsonl"
OUTPUT_FILE = BASE_DIR / "quantized_finetuned_results_int4.jsonl"
SUMMARY_FILE = BASE_DIR / "quantized_finetuned_results_int4_summary.json"

print("Loading tokenizer...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

print("Loading base model in 4-bit (NF4)...", flush=True)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)

print(f"Loading LoRA adapter from {ADAPTER_DIR}...", flush=True)
model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
model.eval()

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
total_start = time.perf_counter()

with EVAL_FILE.open(encoding="utf-8") as f:
    questions = [json.loads(line) for line in f if line.strip()]

with OUTPUT_FILE.open("w", encoding="utf-8") as out:
    for i, item in enumerate(questions, 1):
        question_start = time.perf_counter()
        prompt = f"Question: {item['question']}\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(model.get_input_embeddings().weight.device)
                  for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=60,
                do_sample=False,
                repetition_penalty=1.1,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - question_start

        answer = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

        result = {
            "question": item["question"],
            "reference": item["reference"],
            "prediction": answer,
            "generation_seconds": round(elapsed, 3),
        }
        out.write(json.dumps(result, ensure_ascii=False) + "\n")
        out.flush()
        print(f"\nQuestion {i}: {item['question']}")
        print(f"Model answer: {answer}")
        print(f"Generation time: {elapsed:.2f} seconds", flush=True)

if torch.cuda.is_available():
    torch.cuda.synchronize()
total_elapsed = time.perf_counter() - total_start

summary = {
    "model_id": MODEL_ID,
    "precision": "INT4 (NF4, bitsandbytes) + LoRA fine-tuned",
    "adapter_path": str(ADAPTER_DIR),
    "max_new_tokens": 60,
    "do_sample": False,
    "repetition_penalty": 1.1,
    "question_count": len(questions),
    "total_runtime_seconds": round(total_elapsed, 3),
    "peak_gpu_memory_allocated_gib": (
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        if torch.cuda.is_available() else None
    ),
}
SUMMARY_FILE.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

print(f"\nFine-tuned quantized results saved to: {OUTPUT_FILE}")
print(f"Summary saved to: {SUMMARY_FILE}")
print(json.dumps(summary, indent=2), flush=True)
