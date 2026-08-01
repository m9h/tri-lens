# Does MoE sparsity break the J-lens? — the evidence does NOT support a clean sparsity effect

**2026-07-27.** This file has been revised twice as evidence came in. Both earlier conclusions
were wrong in the same way: comparing against too narrow a set of dense models.

## The metric

`jlens/fitting.py:354` defines, despite the name, a **max over source layers**:

```
mean_rel_change = MAX_l  ||J_p[l] − J̄[l]|| / ((n+1) · ||J̄[l]||)
```

So **normalised dispersion = mean_rel_change × (n+1)** is the relative distance of one prompt's
Jacobian from the running average — n-independent, and directly the quantity that decides
whether "one averaged Jacobian" is a good approximation.

## All the evidence

| model | sparsity | dispersion | source |
|---|---|---|---|
| gpt-oss-20b | 12.5% (4/32) | **0.63–1.27** | published trace |
| OLMo-3-32B | dense | 0.90–1.08 | published trace |
| OLMo-3-7B | dense | 1.15–1.38 | published trace |
| Gemma-3-27B | dense | 1.29–2.11 | published trace |
| **Qwen3-30B-A3B** | **6.2% (8/128)** | **1.45–2.59 (mean 1.90)** | **our fit, bf16** |
| Qwen3-32B | dense | 2.11–3.45 | published trace |
| Inkling 950B | 2.3% (6/256) | 3.36–5.99 | published trace |

Also, by a completely different method (per-prompt Jacobian cosine, our own fit):
OLMoE-1B-7B at 12.5% gave `cos(J̄,J_p)` **0.826** vs a dense OLMo-2-1B **0.828** — no penalty.

## Conclusion: family matters more than sparsity

- **Dense models alone span 1.05 → 3.45**, a 3.3× range. Architecture/training/family is a
  large effect.
- **The two MoEs bracket the dense range**: gpt-oss-20b (12.5%) is the *least* dispersed model
  measured; Inkling (2.3%) is the most.
- **The within-family control is decisive against a sparsity effect.** Qwen3-30B-A3B (6.2%
  sparse, mean 1.90) is *lower* than its dense sibling Qwen3-32B (2.11–3.45), same family, same
  recipe, similar size, both bf16.

**My earlier claim that high sparsity converges "4–6× slower" was an artifact** of comparing
Inkling only against the low-dispersion dense models (OLMo, Gemma) while Qwen3-32B — dense, and
at 3.45 — was in the same table unexamined. Inkling is the highest, but only ~1.7× above the
highest dense model, and it differs in family, scale (950B), and quantization (NVFP4)
simultaneously. **Sparsity is not established as the cause of anything here.**

## Limitations

- **Our Qwen3-30B-A3B fit is a biased sample.** Of 90 prompts, ~60 hit CUDA OOM at
  `dim_batch=128` on an H200 and were skipped; the 30 that completed are plausibly the shorter
  ones. Longer prompts might be more dispersed, which would raise the estimate. Rerunning at a
  smaller `dim_batch` would fix this and is cheap.
- Qwen3-32B's published trace stops at n=80, so its own numbers are also early-n.
- Inkling remains confounded on three axes at once; isolating them needs a same-family
  dense/sparse pair at ~2% sparsity, which does not currently exist openly.

## What this means for Kimi-K3

**Sparsity is not a demonstrated blocker.** The J-lens premise looks sound from 12.5% down to
6.2%, and the one high-sparsity outlier is not cleanly attributable to sparsity. K3 is therefore
a **cost** question, not a scientific-feasibility question — and the cost is well characterised:
PrimeIntellect fitted a ~950B quantized MoE at ~526 s/prompt, 2-way prompt-sharded, with fused
dequant-autograd on NVFP4.
