# RETRACTED — and now VERIFIED GREEN against the published reference

> **Final status (2026-07-27):** the red-green suite passes. In-distribution `fve_nrm` = **0.839**
> against the published reference **0.821**, and the mismatch null now shows a large excess
> (matched **0.839** vs mismatched **−0.179**). The NLA round-trip *does* carry item-specific
> information. The earlier negative was entirely a reproduction bug — two of them. Detail below.

## The verified result

| case | mse_nrm | fve_nrm |
|---|---|---|
| REFERENCE (published) | 0.010 | **0.821** |
| **GREEN** in-distribution (pos ≥ 50) | 0.009 | **0.839** |
| RED out-of-distribution (pos < 5) | 0.209 | −2.608 |
| RED wrong layer `hs[41]` | 0.011 | 0.810 |
| RED with √d divide | 0.101 | −0.737 |
| RED mismatched activation | 0.068 | −0.179 |

`G1 PASS · G2 PASS · G4-vs-reference PASS · RED cases degrade PASS` → **SUITE: GREEN**.

The in-distribution verbalization is content-correct: *"a listicle/FAQ pattern explaining global
fame of Paris, building toward specific categories of things it's famous for."*

**Two bugs, both caught by the harness and neither by reasoning:**

1. **Token position.** `min_position=50` in their datagen; our prompts were 10–20 tokens, so we
   sampled a regime the AV was never trained on.
2. **Scaling direction.** G1 verified that HF scales `inputs_embeds` internally — and we
   *reasoned* from that to divide the injected vector by √d. Wrong: dividing gives fve −0.737,
   not dividing gives 0.839. The anchor decides, not the argument. This is the more instructive
   error, because the premise was correct and separately verified.

**One honest limitation of the suite:** the wrong-layer red case (`hs[41]`, off by one) scores
0.810 against green's 0.839 — it degrades, but barely. The metric cannot strongly discriminate
adjacent residual streams, so this harness verifies the *pipeline*, not the exact layer index.
The layer is pinned by the reference file instead.

---

## (Original retraction notes follow)


**Date:** 2026-07-27 · supersedes the earlier version of this file, which overclaimed.

An earlier draft here reported that "NLA round-trip fidelity does not survive a mismatch null"
and that the released repo "ships no evaluation suite, no baselines and no nulls." **Both claims
were wrong.** They were produced without a positive control — no test that *passes* when the
pipeline is correct — so a pipeline bug was indistinguishable from a property of the method.
The reference file `examples/gemma27b_layer41_step6000.txt` in the NLA repo settles it.

## What the reference shows

**1. The authors document the low-variance problem themselves**, verbatim from their file:

> ⚠ LOW-VARIANCE LAYER: this model/layer has Var(v_nrm)=0.0579 — activations are highly
> concentrated around their mean. mse_nrm/cos compress into a narrow range (everything looks
> ~0.99 cos). fve_nrm is the informative metric here.

So "raw cosine is uninformative at this layer" is **their own published caveat, not our
finding**, and they supply the fix: `fve_nrm = 1 − mse_nrm / 0.0579`, whose denominator is the
**predict-the-mean baseline** from the training set. That is precisely a baseline-relative
metric — the thing we claimed was absent. Retracted.

**2. The extraction point is pinned, and it is not ambiguous:**

> Extraction: layer 41 residual stream (= HF hidden_states[42], output of block 41)

Our original `stage_a.py` hook (output of block 41) was **correct**. The follow-up
`diag_recon_null.py` used `hidden_states[41]`, which is the output of block 40 — off by one.

**3. The NLA works well on in-distribution positions.** At reply position 171 (`' basilica'`)
the explanation is specific and correct — it identifies Sacré-Cœur, the Montmartre setting, and
the expected continuation. Reference summary over the sequence: `mse_nrm` mean **0.010**,
median 0.009; `fve_nrm` mean **0.821**, median **0.848**.

## The actual bug: token position, not layer or injection

The reference states:

> SYSTEM PROMPT positions (first 4) are under-sampled in training — datagen uses
> **min_position=50**

Our prompts were 10–20 tokens and we extracted at the **final token** — i.e. position ~10–20,
far below the `min_position=50` used to generate training data. **We were reading activations
from a position regime the AV was never trained on.** That fully explains the generic
"structured educational/listicle" outputs, and it explains why they were insensitive to content
while still varying between prompts.

Notably, the *reference's own* early-position decodes (`<bos>`, `<start_of_turn>`, `user`) are
equally generic and unrelated — one of them scores `fve_nrm = −8.371`. Our outputs looked
broken because we sampled only from that regime.

## What survives

Only this, and it is not novel: layer-41 residuals of `gemma-3-27b-it` are ~0.955 mutually
cosine-similar across unrelated prompts, consistent with the authors' `Var(v_nrm)=0.0579`. It
is a reason to use `fve_nrm` rather than cosine — which they already say.

## The methodological lesson

We ran a mismatch null (good) but no **positive control** (bad). A null-only design cannot
distinguish "the method fails" from "our reproduction is wrong," and we defaulted to the
former, which is the more interesting and less likely explanation. The fix is red-green: an
end-to-end test that *fails* on a deliberately broken pipeline and *passes* against published
reference numbers, before any negative result is reported. See `tests/test_nla_reference.py`.

This is the same error our own curriculum warns about in `PITFALLS.md` — measuring in a regime
where the phenomenon does not live, then trusting the confident null that results.
