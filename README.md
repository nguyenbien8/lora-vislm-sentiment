# QLoRA Fine-tuning of a Vietnamese Language Model for Sentiment Analysis

Fine-tuning **Qwen2.5-1.5B-Instruct** on the UIT-VSFC Vietnamese sentiment dataset using **QLoRA** (4-bit NF4 quantization + LoRA adapters). Trained entirely on a free Colab T4 GPU.

## Results

| Metric | Value |
|--------|-------|
| **F1 Macro (test set)** | **0.883** |
| PhoBERT baseline (F1) | 0.861 |
| Trainable parameters | ~3% of total |
| Training time (Colab T4) | ~32 min |
| Peak GPU memory | ~5.8 GB |

## Dataset

**UIT-VSFC** — Vietnamese Students' Feedback Corpus  
- 12,449 sentences, 3 sentiment classes: positive / neutral / negative  
- Source: [`uitnlp/vietnamese_students_feedback`](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) on HuggingFace Hub

## Method

```
Qwen2.5-1.5B-Instruct (frozen, 4-bit NF4)
         +
   LoRA adapters (rank=8, alpha=16)
   on: q_proj, k_proj, v_proj, o_proj,
       gate_proj, up_proj, down_proj
         +
   SFTTrainer (TRL) — causal LM objective
   paged_adamw_8bit — cosine LR schedule
```

**Why QLoRA over full fine-tuning?**  
Full fine-tuning a 1.5B model requires ~12 GB VRAM minimum. QLoRA + 4-bit quantization reduces this to ~5.8 GB, fitting inside Colab's free T4 (15 GB), while training only ~3% of parameters with negligible performance loss.

## Quickstart

**Requirements:** Google Colab (free tier) with T4 GPU selected.

Open [`qlora_sentiment_vsfc.ipynb`](./qlora_sentiment_vsfc.ipynb) in Colab and run cells sequentially.

```bash
# Local inference after downloading adapter
pip install transformers peft bitsandbytes accelerate

python inference.py --text "Thầy giảng bài rất dễ hiểu và nhiệt tình"
# → positive
```

## Experiment Tracking

Experiments tracked on [Weights & Biases](https://wandb.ai) — project `qlora-vsfc-sentiment`.

## Stack

`Python` · `PyTorch` · `HuggingFace Transformers` · `PEFT` · `TRL (SFTTrainer)` · `bitsandbytes` · `Weights & Biases`
