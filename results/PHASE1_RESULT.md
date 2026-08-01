# Phase 1 — do three instruments agree about the same activation?

**2026-07-27** · `google/gemma-3-27b-it`, layer 41 (`hidden_states[42]`) · 48 items from 12
topically-disjoint prompts, positions ≥ 50 (the AV's in-distribution regime) · Modal H100.
Pipeline verified green first (`fve_nrm` 0.839 vs published 0.821).

Three instruments read the **same** residual vector:
**J-lens** (global-workspace work) → top-12 tokens · **NLA** (Anthropic) → prose ·
**Gemma Scope 2 SAE** → top-8 features → Neuronpedia labels.

Scored by content-word overlap against a **mismatch null**: readouts re-paired across
*different prompts*. `frac>null` is the fraction of items beating **every** cross-prompt
mispairing (~40 of them), so chance ≈ 0.024.

| pair | n | matched | mismatched | excess | z | frac>null |
|---|---|---|---|---|---|---|
| **J-lens vs NLA** | 48 | **0.298** | **0.007** | **+0.291** | **+8.05** | **0.79** |
| NLA vs SAE | 44 | 0.121 | 0.032 | +0.089 | +1.05 | 0.14 |
| J-lens vs SAE | 44 | 0.011 | 0.001 | +0.010 | +0.35 | 0.05 |

## The result: J-lens and NLA converge, decisively

Matched agreement is **42× the mismatched baseline**, z = +8.05, and **79% of items beat every
one of ~40 cross-prompt mispairings** against a 2.4% chance rate.

This matters because the two instruments share no machinery. The J-lens is a **linear** readout
— an averaged forward Jacobian projected through the unembedding. The NLA is a **trained
neural verbalizer** optimised by RL on a reconstruction reward. They were built by different
efforts for different purposes, and they independently recover the same content from the same
vector. That is convergent validity for "verbalizable content" being a property of the
**representation**, not an artifact of either instrument — a claim neither paper can make alone.

Qualitatively they line up too. For the volcano prompt the J-lens reads
`BEFORE 🌋 before magma قبل 慢慢 slowly` and the NLA writes *"structured explanatory article …
promising a clear explanation of volcanic eruptions."*

## The SAE comparison is INCONCLUSIVE — a coverage artifact, not a finding

Do **not** read the weak SAE rows as "SAEs disagree with the others."

Neuronpedia published **2,048 labels for a 16,384-feature SAE — 12.5% coverage.** Unlabelled
features contribute an empty string, so most SAE readouts are mostly blank, and a blank string
cannot overlap anything. The low numbers measure label coverage, not representational
agreement. NLA-vs-SAE still reaches 6× chance on `frac>null`, which is if anything encouraging
given the handicap.

Two fixes for the next run, both cheap: restrict to features that *have* labels before taking
the top-k, and report SAE coverage per item alongside the score.

## Other limitations, stated plainly

- **The metric handicaps the J-lens.** Its readout is short and often multilingual or emoji
  (`🌋 قبل 慢慢`), scored against English prose by word overlap. J-lens↔NLA cleared the bar
  anyway, which makes that result stronger, not weaker — but a shared-embedding-space metric
  would be fairer to all three.
- **One model, one layer, 12 prompts, 4 positions each.** Layer 41 is the only layer where all
  three instruments plus labels coexist, so this is a case study.
- **Correlational.** Phase 2 (SAE steering as ground truth) is what converts "they agree" into
  "they both detect a *known* injected content, and stay quiet when nothing was injected."
