# Llama 3 8B: FP16 Base vs. INT4 Quantized vs. INT4 Quantized + Fine-Tuned

## Overview

This experiment extends the repo's existing FP16-vs-INT8 comparison (`research/llama3-8b-fp16-vs-int8/comparison.md`) in two ways:

1. It compares the FP16 base model against a 4-bit (NF4) quantized version, including **answer quality** (BLEU-4), which the earlier write-up flagged as missing.
2. It then QLoRA fine-tunes the quantized model on the repo's existing 114-example cybersecurity dataset (`OllamaModel/data/train.jsonl`) and re-evaluates, to see what fine-tuning recovers or changes.

All three runs used the same five-question networking evaluation set (`research/llama3-8b-evaluation/networking_eval.jsonl`) and the same generation settings, on the same GPU model as the original FP16 baseline.

## Experimental Setup

| Setting | Value |
|---|---|
| Model | meta-llama/Meta-Llama-3-8B |
| Dataset (eval) | networking_eval.jsonl (5 questions) |
| Dataset (fine-tune) | OllamaModel/data/train.jsonl (114 cybersecurity Q&A pairs) |
| Maximum new tokens | 60 |
| Sampling | Disabled (greedy) |
| Repetition penalty | 1.1 |
| GPU | NVIDIA Tesla V100-SXM2-16GB |
| FP16 precision | FP16, unquantized |
| Quantized precision | 4-bit NF4, bitsandbytes, double quantization, float16 compute dtype |
| Fine-tuning method | QLoRA (LoRA r=8, alpha=16, dropout=0.05, target_modules=[q_proj, v_proj]) |
| Fine-tuning schedule | 3 epochs, batch size 1, gradient accumulation 8, lr 2e-4 |

## Results

| Metric | FP16 base | INT4 quantized | INT4 quantized + fine-tuned |
|---|---:|---:|---:|
| Total runtime | 211.133 s | 21.996 s | 11.847 s |
| Peak GPU memory allocated | 12.945 GiB | 5.444 GiB | 5.457 GiB |
| Mean BLEU-4 (vs. reference) | 0.0697 | 0.0794 | **0.1405** |
| Questions evaluated | 5 | 5 | 5 |

## Per-Question BLEU-4

| Question | FP16 base | INT4 quantized | INT4 quantized + fine-tuned |
|---|---:|---:|---:|
| 1 | 0.0843 | 0.0425 | 0.1461 |
| 2 | 0.0000 | 0.0466 | 0.1805 |
| 3 | 0.1850 | 0.0686 | 0.1471 |
| 4 | 0.0505 | 0.0447 | 0.1392 |
| 5 | 0.0285 | 0.1947 | 0.0896 |

## Performance Differences

- **Quantization (FP16 → INT4):** total runtime dropped 89.6% (211.133 s → 21.996 s) and peak GPU memory dropped 58.0% (12.945 GiB → 5.444 GiB). Mean BLEU-4 was essentially unchanged (0.0697 → 0.0794) on this small 5-question set — quantizing to 4-bit did not visibly hurt answer overlap with the reference text here.
- **Fine-tuning the quantized model:** mean BLEU-4 roughly doubled again (0.0794 → 0.1405), and total runtime fell further (21.996 s → 11.847 s) at essentially the same peak memory (5.444 → 5.457 GiB, the small increase being the LoRA adapter's extra parameters).

## Interpretation

The runtime drop after fine-tuning is **not a quantization or speed effect** — generation settings (`max_new_tokens=60`, greedy decoding, repetition_penalty=1.1) were identical across all three runs. The fine-tuned model's answers are simply shorter and hit the end-of-sequence token earlier, because the 114-example training set consists of short, direct Q&A pairs. For example, post-fine-tune Question 2 ("What does the client send in the first step...") produced just *"The client sends a SYN packet."* in 0.75 s, versus longer, more exploratory generations before fine-tuning.

The BLEU-4 gain is consistent with this: the training data's concise style matches the networking eval's concise references more closely than the base model's more verbose, sometimes off-topic completions (e.g., the base/quantized models occasionally drifted into unrelated explanations). Fine-tuning on only 114 general-cybersecurity examples (not networking-specific) still improved networking-eval BLEU-4, suggesting the gain is partly a style/length effect (learning to answer briefly and directly) rather than purely injected factual knowledge.

Not every answer improved uniformly — Question 5 scored lower after fine-tuning than the quantized baseline (0.0896 vs. 0.1947), and manual inspection of the fine-tuned Question 3 answer shows a factual hallucination (it describes a challenge-response authentication exchange instead of the TCP SYN-ACK step), despite partially overlapping reference wording. BLEU-4 rewards word overlap, not correctness, so these mean scores should be read as a text-similarity signal, not a certification of factual accuracy.

## Answer Quality and Limitations

- Five questions is a very small evaluation set; these results are directional, not statistically robust.
- BLEU-4 measures n-gram overlap with a single short reference answer, not factual correctness — a fluent, correct answer phrased differently from the reference can score lower than a shorter, incorrect one that happens to reuse reference wording (see Question 3 above).
- The fine-tuning dataset is general cybersecurity Q&A, not networking-specific, so these results say more about general instruction-style transfer than about domain knowledge injection.
- No held-out validation during fine-tuning was used (matching the repo's existing `OllamaModel/train.py` approach); the model was evaluated only on the same 5 networking questions used throughout the repo's prior experiments.

## Implementation Notes

A few environment issues came up getting QLoRA fine-tuning working for a *base* (non-instruct) Llama 3 checkpoint, worth recording for future runs:

- `trl`'s `SFTTrainer` auto-detects a `messages` column and tries to apply the tokenizer's chat template. The base Llama 3 8B tokenizer has no `chat_template` set, so the `messages` column from `OllamaModel/data/train.jsonl` had to be dropped (`remove_columns`) after reformatting examples into plain `"Question: ...\nAnswer: ..."` text, to match the prompt format used by the evaluation scripts.
- Llama 3 8B's non-quantized layers (embeddings, lm_head) default to `bfloat16`. Combined with the trainer's own fp16 mixed-precision (gradient scaler), this raised `_amp_foreach_non_finite_check_and_unscale_cuda ... not implemented for 'BFloat16'`. Disabling the trainer's own AMP (`fp16=False, bf16=False` in `SFTConfig`) resolved it, since the 4-bit compute dtype (`bnb_4bit_compute_dtype=torch.float16`) already runs the quantized matmuls in float16.

## Conclusion

On this five-question networking evaluation using an NVIDIA Tesla V100 16GB GPU: 4-bit quantization cut Llama 3 8B's runtime by ~90% and memory by ~58% versus FP16, with no apparent loss in BLEU-4 answer-overlap quality. QLoRA fine-tuning the quantized model on a small, general cybersecurity dataset roughly doubled mean BLEU-4 again and further reduced generation time, primarily by teaching the model to answer more concisely — though at least one fine-tuned answer was fluent but factually wrong, underscoring that BLEU-4 alone is not sufficient evidence of correctness. A larger evaluation set and manual review of answers would be needed before drawing broader conclusions.

## Reproducibility

Scripts: `research/llama3-8b-quantized-finetune/{run_quantized_baseline.py, finetune_quantized.py, run_finetuned_eval.py, calculate_metrics.py}`

Result files (in `~/cytutor-baseline/` on the HPC used for this run):
- FP16 base: `baseline_results_v3.jsonl`, `baseline_results_v3_summary.json`
- INT4 quantized: `quantized_results_int4.jsonl`, `quantized_results_int4_summary.json`
- INT4 quantized + fine-tuned: `quantized_finetuned_results_int4.jsonl`, `quantized_finetuned_results_int4_summary.json`, LoRA adapter at `llama3-8b-int4-lora/`
