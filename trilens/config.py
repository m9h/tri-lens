"""Pinned identifiers for the tri-lens run. Layer 41 is the only layer of gemma-3-27b-it where
NLA weights, Gemma Scope 2 SAE weights, AND Neuronpedia feature labels all exist."""
TARGET   = "google/gemma-3-27b-it"
LAYER    = 41
NLA_AV   = "kitft/nla-gemma3-27b-L41-av"
NLA_AR   = "kitft/nla-gemma3-27b-L41-ar"
JLENS_REPO = "neuronpedia/jacobian-lens"
JLENS_PATH = "gemma-3-27b-it/jlens/Salesforce-wikitext/gemma-3-27b-it_jacobian_lens.pt"
SAE_REPO = "google/gemma-scope-2-27b-it"
# layer 41 is NOT in the flagship dir, so l0='medium' does not exist -- see sot/sources.py
SAE_WIDTH, SAE_L0 = "16k", "big"
NP_MODEL_ID = "gemma-3-27b-it"          # for Neuronpedia label export
SMOKE_TARGET = "google/gemma-3-270m-it" # cheap plumbing check (J-lens exists; no NLA)
