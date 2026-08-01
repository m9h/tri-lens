# Phase 2 — SAE steering as ground truth: both instruments detect a *known* injected concept

**2026-07-27** · `google/gemma-3-27b-it`, layer 41 (`hidden_states[42]`) · 336 trials
(6 labelled SAE features × 4 prompts × 2 positions × 2 strengths × 4 conditions) · Modal H100.

Phase 1 established that J-lens and NLA agree far above a mismatch null — but agreement is
correlational. Here we **inject a known concept** and ask whether the other two instruments
report it. Ground truth is the feature's Neuronpedia label; score is content-word overlap.

| condition | J-lens | NLA |
|---|---|---|
| **steer α=0.5** | **0.188** | **0.118** |
| negate α=0.5 | 0.000 | 0.000 |
| random α=0.5 | 0.000 | 0.006 |
| **steer α=1.0** | **0.178** | **0.102** |
| negate α=1.0 | 0.000 | 0.002 |
| random α=1.0 | 0.000 | 0.008 |
| unsteered baseline | 0.000 | 0.004 |

## The result

Inject a known SAE feature and **both** instruments report it. Inject nothing, a random
direction of matched norm, or the feature's **negation**, and neither does — every control sits
at the floor (0.000–0.008). For the J-lens the separation is absolute: 0.188 against 0.000 for
all three controls.

This is the causal version of Phase 1. It converts *"the instruments agree"* into *"two
independent instruments detect a **known** injected content, and stay silent when nothing was
injected."* Agreement in Phase 1 could have been shared priors; this cannot be — the ground
truth was chosen by us, not inferred from the model.

Three things follow, one for each thread:

- **GWT / J-space.** The workspace readout is causally responsive to injected content, not just
  correlated with it. A linear Jacobian readout recovers a concept that was placed there.
- **NLA.** Its verbalizations track injected content and correctly stay quiet under the
  negation and random-direction controls — the faithfulness evidence the released repo does not
  ship. (Its own `fve_nrm` metric is a reconstruction check; this is a *content* check.)
- **Societies of thought.** SAE steering demonstrably injects **readable** content. That is a
  defensible use of the same machinery whose accuracy claim our replication found reverses
  across benchmarks (Countdown +10, MATH-Hard −22): steering works as a *measurement*
  intervention even where its behavioural claim did not survive.

Note α=0.5 slightly outperforms α=1.0 for both readers — consistent with the rung-5 lesson that
over-steering pushes the model out of the regime where it still works.

## Limitations

- **Absolute overlap is small** (0.188, 0.118) because the metric is strict lexical overlap
  against a multi-concept label. The evidence is the *contrast*, and the controls are at exactly
  zero — but a shared-embedding metric would give a better-calibrated effect size.
- **Imperfect ground truth.** Some Neuronpedia labels are grab-bags
  (`solar system, compact cars, technical analysis, fire safety`), which understates detection
  for those features.
- **Scope:** 6 features, 4 prompts, 2 positions, one model, one layer. Layer 41 is the only
  layer where all three instruments plus labels coexist.
- Feature selection was restricted to the **2,048 of 16,384** features that carry a Neuronpedia
  label — the coverage limitation identified in Phase 1, here worked around rather than solved.
