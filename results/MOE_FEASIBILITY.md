# Does the averaged-Jacobian (J-lens) premise survive MoE sparsity? — GO

**2026-07-27** · 24 wikitext prompts, `max_seq_len` 128, per-prompt Jacobians via Anthropic's
`jlens.fitting.jacobian_for_prompt` · Modal H100 · ~$3.

The J-lens assumes **one averaged Jacobian** approximates the model. In a sparse mixture of
experts the effective linear map changes per token with routing, so the average might not be
representative. This was raised as the go/no-go before contemplating a lens on Kimi-K3
(16 of 896 experts active). Tested on a model we can afford instead.

The decisive metric is **not** identity distance but **dispersion**: how mutually similar the
*per-prompt* Jacobians are, and how well the mean represents them.

| layer (depth) | MoE pairwise cos | MoE cos(J̄,J_p) | dense pairwise cos | dense cos(J̄,J_p) |
|---|---|---|---|---|
| 4 (25%) | 0.412 | 0.660 | 0.521 | 0.735 |
| 8 (50%) | 0.717 | **0.854** | 0.658 | 0.819 |
| 12 (75%) | 0.927 | **0.965** | 0.860 | 0.930 |
| **mean** | | **0.826** | | **0.828** |

`allenai/OLMoE-1B-7B-0924` (8 of 64 experts active) vs `allenai/OLMo-2-0425-1B` (dense),
identical protocol, both 16 layers, d_model 2048.

## Verdict: the concern is not supported

**0.826 vs 0.828 — indistinguishable.** The MoE is marginally worse at 25% depth (0.660 vs
0.735) and marginally *better* at 50% and 75%. There is no systematic sparsity penalty. Routing
does not make the averaged Jacobian meaningfully less representative at this sparsity level.

**What dominates instead is depth.** Per-prompt Jacobians are highly dispersed early (pairwise
cos 0.41–0.52) and converge late (0.86–0.93), in *both* architectures. This is the same pattern
as the independent-refit floor measured against Neuronpedia's OLMo-3-7B lens (cos 0.88 at layer
0 rising to 0.9998 at layer 30): **early-layer J-space statements are weakly determined; late
layers are stable.** Depth is the variable that matters, not MoE-vs-dense.

## The honest limit — this does not clear Kimi-K3

OLMoE activates **8 of 64 experts = 12.5%**. Kimi-K3 activates **16 of 896 = 1.8%** — roughly
**7× sparser**. This result shows the premise survives *moderate* sparsity; K3's regime is
untested and the extrapolation is not free. What it does establish is that sparsity *per se*
does not break the method, which was the specific objection.

Also note the identity distances here (0.83–1.90) are **not** comparable to the 0.2209 anchor:
these are deliberately unconverged 24-prompt fits at intermediate layers, whereas the anchor is
a converged final-layer lens. They are reported for completeness, not as a quality claim.

## What this changes for K3

The blocker is no longer scientific, it is logistical: 1.42 TB of MXFP4 weights (≥2 nodes just
to hold), backward passes needing either a dequantised BF16 copy (~5.6 TB) or a custom VJP,
`trust_remote_code` with a novel KDA/Gated-MLA layer mix, and the Kimi K3 License to read before
publishing any derived lens. Order $2k–10k, against ~$250 spent on everything to date.

A cheaper next probe, if the sparsity question is worth pushing: find an open MoE closer to
K3's expert count and re-run this exact script. That would cost tens of dollars and would either
extend the GO or locate the boundary.
