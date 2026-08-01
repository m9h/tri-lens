# Tri-lens: do three interpretability instruments agree about the same activation?

**Model:** `google/gemma-3-27b-it`, **layer 41** (of 62).
**Status:** design + code; not yet run.

## Why this model and this layer

Three 2025–26 instruments each claim to read what a model is internally holding. All three
exist for this model, and they align at one layer — which is what makes the comparison
possible at all:

| instrument | thread | artifact | layer |
|---|---|---|---|
| **Jacobian lens** | global workspace (GWT) | `neuronpedia/jacobian-lens` → `gemma-3-27b-it` | all |
| **Natural Language Autoencoder** | NLA (Anthropic, May 2026) | `kitft/nla-gemma3-27b-L41-{av,ar}` | **41** |
| **Sparse autoencoder + steering** | societies of thought (SoT) | `google/gemma-scope-2-27b-it` | 0–61 |

NLA is trained at layer 41. Gemma Scope 2 publishes weights for every layer in
`resid_post_all/`, and Neuronpedia publishes feature *labels* for only five layers —
16, 31, 40, **41**, 53. Layer 41 is in both sets. Labels are required, because comparing an
SAE readout to NLA prose means comparing *descriptions*, not indices.

Sharp edge inherited from `sot/sources.py`: layer 41 is absent from the flagship directory, so
`l0="medium"` (our default elsewhere) does **not** exist here. Use `l0` ∈ {small, big},
width ∈ {16k, 262k}. `gemma_sae_location()` raises rather than 404s — do not override it.

## The question nobody has asked

Each paper validates its own instrument in isolation. No one has run several on the *same
activations of the same model* and asked whether they agree. If the J-lens says a residual is
poised to report X, the NLA writes prose about Y, and the SAE fires features labelled Z, then
either they are reading one underlying thing — or at least one of them is telling a story.

## Phase 1 — observational agreement, with a mismatch null

For N prompts, take the layer-41 residual `h` at the final token and produce three readouts:

- **J-lens:** top-k tokens of `unembed(J_41 @ h)`
- **NLA:** `AV(h)` → prose (activation injected as a single token embedding per the checkpoint's
  `nla_meta.yaml`; never hardcode the template or `injection_scale`)
- **SAE:** top-k active features → their Neuronpedia labels

Score pairwise semantic agreement. **The control — and the whole point:** re-score with
readouts drawn from *different* prompts. Fluent instruments will always produce plausible-
looking overlap; only agreement that exceeds the mismatched baseline is evidence they read a
shared signal.

## Phase 2 — SAE steering as ground truth (the strong version)

Phase 1 is correlational: agreement could mean shared content or shared priors. Steering fixes
that, because it gives us **known** content.

Inject a chosen SAE feature into `h` at layer 41 at its own natural activation scale, then ask
the other two instruments whether they report it:

- Does the J-lens surface the feature's tokens?
- Does the NLA verbalize the concept in its label?

**Controls:** (a) a random direction of matched norm — neither should report the concept;
(b) the feature's negation; (c) unsteered baseline. This is the rung-5 discipline applied to
instrument validation rather than to a feature.

This converts "do they agree" into "do two independent readers detect a *known* injected
content, and stay quiet when nothing was injected" — with ground truth, which observational
agreement can never have.

## What each thread gets back

- **GWT / J-space:** convergent validity for "verbalizable content". If a *trained verbalizer*
  and a *linear readout* independently surface the same content above a null, "verbalizable" is
  a property of the representation, not of either instrument.
- **NLA:** the faithfulness control it ships without. The released repo has no evaluation suite,
  no baselines, no nulls. Phase 2 supplies an external, ground-truthed one.
- **SoT:** their steering becomes a *measurement* instrument. Our replication found the paper's
  accuracy claim reverses across benchmarks; showing that the same steering demonstrably injects
  readable content is a stronger and more defensible use of the same machinery.

## Compute

RunPod, not Modal, and not local. Modal is unauthenticated here and is built for serverless
fan-out of many short jobs; this is one big box loading three 27B models with ~160 GB of
downloads. `societies-of-thought/scripts/runpod.py` already has profiles and a working deploy
path. Run the stages **sequentially** — target → AV → AR — so one 80 GB GPU suffices instead of
holding 81B parameters at once. NLA inference needs an SGLang server (it posts `input_embeds`,
not `input_ids`).

Estimated: H100 80 GB, disk ≥ 300 GB, ~5 h ≈ $15.

## Honest risks

- **NLA hallucinates** — the authors say so. That is the hypothesis under test, not a flaw in
  the design; a null result here is a real result.
- **Semantic agreement scoring needs its own validation.** Comparing prose to token lists is a
  judgement call; the mismatch null is what keeps the metric honest, and it must be computed the
  same way for matched and mismatched pairs.
- **One model, one layer.** Layer 41 is the only layer where all three align with labels. This
  is a case study, not a survey.
