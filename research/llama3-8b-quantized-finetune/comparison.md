# Llama 3 8B: FP16 vs. INT4 Quantized, Before and After Fine-Tuning

## Overview

This experiment compares four variants of Llama 3 8B on the repo's five-question networking evaluation set (`research/llama3-8b-evaluation/networking_eval.jsonl`):

1. **FP16 base** — unquantized, no fine-tuning.
2. **FP16 base + fine-tuned** — unquantized, LoRA fine-tuned.
3. **INT4 quantized** — 4-bit NF4 (bitsandbytes), no fine-tuning.
4. **INT4 quantized + fine-tuned** — 4-bit NF4, QLoRA fine-tuned.

Both fine-tunes used the same LoRA setup (r=8, alpha=16, target_modules=[q_proj, v_proj], 3 epochs) on the repo's existing 114-example cybersecurity dataset (`OllamaModel/data/train.jsonl`). This isolates two variables separately: **quantization** (FP16 vs. INT4, rows 1 vs. 3, 2 vs. 4) and **fine-tuning** (base vs. fine-tuned, rows 1 vs. 2, 3 vs. 4).

Generation settings (max 60 new tokens, greedy decoding, repetition_penalty=1.1) and GPU (NVIDIA Tesla V100-SXM2-16GB) were identical across all four runs. Inference speed is not reported here, since it was already established in the repo's earlier FP16-vs-INT8 comparison (`research/llama3-8b-fp16-vs-int8/comparison.md`) — quantization's speed/memory benefit is not in question; this write-up focuses on **answer quality**.

## Results (BLEU-4)

| Metric | FP16 base | FP16 + fine-tuned | INT4 quantized | INT4 + fine-tuned |
|---|---:|---:|---:|---:|
| Mean BLEU-4 | 0.0697 | 0.1293 | 0.0794 | **0.1405** |

| Question | FP16 base | FP16 + fine-tuned | INT4 quantized | INT4 + fine-tuned |
|---|---:|---:|---:|---:|
| 1 | 0.0843 | 0.1423 | 0.0425 | 0.1461 |
| 2 | 0.0000 | 0.1805 | 0.0466 | 0.1805 |
| 3 | 0.1850 | 0.1290 | 0.0686 | 0.1471 |
| 4 | 0.0505 | 0.1037 | 0.0447 | 0.1392 |
| 5 | 0.0285 | 0.0911 | 0.1947 | 0.0896 |

**Key finding: fine-tuning drives the BLEU improvement, not quantization.** FP16+fine-tuned (0.1293) and INT4+fine-tuned (0.1405) land within 0.011 of each other — close enough on a 5-question set to be noise. Quantizing to INT4 by itself (rows 1→3) barely changed BLEU (0.0697→0.0794). The ~2x BLEU jump in both columns comes entirely from fine-tuning, independent of precision.

## Why BLEU-4 is low across the board (investigated per instructor feedback)

Overall BLEU-4 scores (0.07–0.14) look low even after fine-tuning. Breaking each score down into its 1–4 gram precisions and brevity penalty (BP) shows two separate, opposite mechanisms are suppressing the score — this is a property of the metric and the 5-question/single-reference setup, not purely of model quality:

**1. Un-tuned models ramble, which dilutes n-gram precision.** The base Llama 3 8B (not instruction-tuned) keeps generating past the answer — bullet lists, hallucinated follow-up Q&A, extra paragraphs. Example (FP16 base, Q1, 46-word prediction vs. 14-word reference):

`ref_words=14, pred_words=46, 1-4gram_prec=[0.191, 0.087, 0.067, 0.045], BP=1.0, BLEU-4=0.0843`

Only ~4.5% of 4-grams match, not because the content is wrong (the first sentence is basically correct) but because 32 extra words of continuation dilute the match ratio. This pattern holds across FP16 base and INT4 quantized (pre-fine-tune): precisions in the 0.02–0.07 range at 4-grams despite largely correct openings.

**2. Fine-tuned (concise) models get hit by the brevity penalty instead.** Example (INT4 + fine-tuned, Q2):

`ref_words=15, pred_words=6, 1-4gram_prec=[0.857, 0.833, 0.8, 0.75], BP=0.223, BLEU-4=0.1805`

*"The client sends a SYN packet."* — 4-gram precision of 0.75 means it's using almost exactly the reference's wording, just fewer words. But because it's 6 words against a 15-word reference, BP=0.223 drags an otherwise near-perfect precision down to 0.18. The reference answers in `networking_eval.jsonl` are more elaborative than a minimally correct answer needs to be, so concise (and arguably better) answers are structurally penalized.

**Net effect:** BLEU-4 here rewards a narrow band of answer length close to the reference's own length, and punishes both over- and under-length answers for different reasons. With only 5 questions, there's no averaging-out of this effect.

## A real quality issue BLEU-4 doesn't surface on its own

Both fine-tuned variants independently hallucinate on Question 3 ("What does the server send in the second step, and what does it acknowledge?" — the SYN-ACK step):

- INT4 + fine-tuned: *"The server sends a challenge, which is a random value. The client responds with a response that is derived from the password and the challenge."* (describes a challenge-response auth exchange, not TCP)
- FP16 + fine-tuned: *"The client sends a certificate request. The server responds with a certificate."* (describes a TLS-like exchange, not TCP)

Both score moderately on BLEU-4 (0.147 and 0.129) because they're similar *length* and share some vocabulary with the reference, despite being factually wrong. This is independent evidence (beyond the precision/BP mechanics above) that **BLEU-4 is not a reliable stand-alone signal of correctness** — it should be paired with manual review or a factuality-oriented check, especially since both fine-tunes converge on a similar (wrong) pattern-completion here, suggesting the 114-example general-cybersecurity training set doesn't actually cover this specific networking fact and the model is filling the gap with unrelated security concepts it already knows.

## Answer Quality and Limitations

- Five questions is a very small evaluation set; all numbers above are directional, not statistically robust.
- BLEU-4 measures n-gram overlap with a single short reference, not factual correctness (see Question 3 above).
- The fine-tuning dataset (`OllamaModel/data/train.jsonl`) is general cybersecurity Q&A, not networking-specific, so the BLEU gain from fine-tuning is partly a style/length-matching effect (learning to answer briefly and directly, like the training examples) rather than injected domain knowledge about TCP specifically.
- No held-out validation during fine-tuning was used (matching the repo's existing `OllamaModel/train.py` approach).

## Implementation Notes

Getting LoRA fine-tuning working for a *base* (non-instruct) Llama 3 8B checkpoint surfaced a few environment issues, worth recording:

- `trl`'s `SFTTrainer` auto-detects a `messages` column and tries to apply the tokenizer's chat template. The base Llama 3 8B tokenizer has no `chat_template` set, so the `messages` column had to be dropped (`remove_columns`) after reformatting examples into plain `"Question: ...\nAnswer: ..."` text.
- With 4-bit (QLoRA) fine-tuning: Llama 3 8B's non-quantized layers (embeddings, lm_head) default to `bfloat16`. Combined with the trainer's own fp16 mixed-precision (gradient scaler), this raised `_amp_foreach_non_finite_check_and_unscale_cuda ... not implemented for 'BFloat16'`. Fix: disable the trainer's own AMP (`fp16=False, bf16=False` in `SFTConfig`), since the 4-bit compute dtype (`bnb_4bit_compute_dtype=torch.float16`) already runs quantized matmuls in float16.
- With full FP16 (LoRA, no quantization) fine-tuning: the unquantized model (~16 GiB) is right at the edge of the V100's 16 GiB. `device_map="auto"` auto-offloaded a few layers to CPU to fit, which both breaks backprop through those layers and triggered an unrelated `trl` internal bug (`_patch_chunked_ce_lm_head` assumes a plain bound method, but `accelerate`'s CPU-offload hook wraps the forward in a `functools.partial`, raising `AttributeError: 'functools.partial' object has no attribute '__func__'`). Fix: force the whole model onto the GPU (`device_map={"": 0}`) with `gradient_checkpointing=True` to keep activation memory down — this fit (peak 14.988 GiB at eval time) without needing CPU offload at all. This is itself a relevant finding: full FP16 fine-tuning of an 8B model is right at the capacity limit of a 16 GiB GPU, which is the practical case for using QLoRA/4-bit in the first place.

## Conclusion

On this five-question networking evaluation, **fine-tuning — not quantization — is responsible for essentially all of the BLEU-4 improvement observed** (quantized: 0.0794→0.1405, FP16: 0.0697→0.1293; the two fine-tuned variants are within 0.011 of each other). Quantizing to INT4 by itself did not meaningfully change answer-overlap quality. The absolute BLEU-4 scores remain low in all four conditions, but detailed per-question breakdowns show this is substantially explained by the metric itself: un-tuned models get penalized by low n-gram precision from rambling past the answer, while fine-tuned models get penalized by the brevity penalty for answering more concisely than the single reference. Independent of BLEU, both fine-tuned variants hallucinate on the same question (describing an unrelated challenge-response/certificate exchange instead of TCP's SYN-ACK), which BLEU-4 does not clearly flag — a sign that a larger evaluation set and a correctness-oriented check (manual review, keyword/fact matching, or an LLM-judge) would be more informative than BLEU-4 alone for future iterations of this project.

## Reproducibility

Scripts: `research/llama3-8b-quantized-finetune/{run_quantized_baseline.py, finetune_quantized.py, run_finetuned_eval.py, finetune_fp16.py, run_finetuned_eval_fp16.py, calculate_metrics.py}`

Result files (in `~/cytutor-baseline/` on the HPC used for this run):
- FP16 base: `baseline_results_v3.jsonl`, `baseline_results_v3_summary.json`
- FP16 base + fine-tuned: `fp16_finetuned_results.jsonl`, `fp16_finetuned_results_summary.json`, LoRA adapter at `llama3-8b-fp16-lora/`
- INT4 quantized: `quantized_results_int4.jsonl`, `quantized_results_int4_summary.json`
- INT4 quantized + fine-tuned: `quantized_finetuned_results_int4.jsonl`, `quantized_finetuned_results_int4_summary.json`, LoRA adapter at `llama3-8b-int4-lora/`
