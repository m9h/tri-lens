"""Stage A -- capture layer-41 residuals and the J-lens readout for each prompt.

Runs with only the TARGET model in memory. Writes activations (for the NLA and SAE stages,
which load different 27B models) plus J-lens top tokens.

  python scripts/stage_a.py --out results/stage_a.pt
  python scripts/stage_a.py --smoke                # gemma-3-270m-it, plumbing only
"""
import argparse, json, sys
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trilens import config as C
from trilens.prompts import PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/stage_a.pt")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--topk", type=int, default=12)
a = ap.parse_args()

target = C.SMOKE_TARGET if a.smoke else C.TARGET
layer = 4 if a.smoke else C.LAYER
print(f"target={target} layer={layer}", flush=True)

tok = AutoTokenizer.from_pretrained(target)
hf = AutoModelForCausalLM.from_pretrained(target, dtype=torch.bfloat16, device_map="cuda").eval()

# Gemma-3 nests its text stack (Gemma3ForConditionalGeneration -> .model -> .language_model),
# and the exact path differs between releases. Rather than guess, find the longest ModuleList
# of decoder blocks anywhere in the tree, and take the final norm that sits beside it.
def find_stack(m):
    best = None
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) >= 8:
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    if best is None:
        raise RuntimeError("no decoder ModuleList found")
    parent_path = best[0].rsplit(".", 1)[0]
    parent = m.get_submodule(parent_path) if parent_path else m
    return best[0], best[1], parent

stack_name, blocks, root = find_stack(hf)
print(f"decoder blocks: {len(blocks)} at {stack_name!r}; parent={type(root).__name__}", flush=True)
assert layer < len(blocks), f"layer {layer} >= {len(blocks)} blocks"

grab = {}
h = blocks[layer].register_forward_hook(
    lambda m, i, o: grab.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))

acts, meta = [], []
with torch.no_grad():
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids.to(hf.device)
        hf(ids)
        acts.append(grab["h"][0, -1].float().cpu())     # final-token residual, resid_post
        meta.append({"prompt": p, "n_tokens": int(ids.shape[1])})
h.remove()
A = torch.stack(acts)
print(f"activations: {tuple(A.shape)}", flush=True)

# --- J-lens readout: unembed(J_layer @ h) -----------------------------------------------
jl = None
if not a.smoke:
    try:
        import jlens
        from jlens import JacobianLens
        lp = hf_hub_download(C.JLENS_REPO, C.JLENS_PATH)
        lens = JacobianLens.from_file(lp) if hasattr(JacobianLens, "from_file") \
               else JacobianLens.from_pretrained(C.JLENS_REPO, filename=C.JLENS_PATH)
        jl = lens
        print("loaded J-lens via jlens", flush=True)
    except Exception as e:
        print(f"jlens load failed ({type(e).__name__}: {e}); falling back to raw J matmul",
              flush=True)
        lp = hf_hub_download(C.JLENS_REPO, C.JLENS_PATH)
        jl = torch.load(lp, map_location="cpu", weights_only=False)

def jlens_tokens(Jmat, hvec, k):
    """unembed(J @ h) -> top-k tokens, applying the model's final norm as the lens does."""
    x = (Jmat.float() @ hvec.float()).to(hf.device)
    x = root.norm(x.unsqueeze(0)).squeeze(0) if hasattr(root, "norm") else x
    lg = hf.get_output_embeddings().weight.float() @ x
    return [tok.decode([t]) for t in lg.topk(k).indices.tolist()]

if jl is not None and not a.smoke:
    J = jl["J"] if isinstance(jl, dict) else jl.jacobians
    Jl = J[layer] if layer in J else J[int(layer)]
    with torch.no_grad():
        for i in range(A.shape[0]):
            meta[i]["jlens_tokens"] = jlens_tokens(Jl, A[i], a.topk)
    print("example J-lens readout:", meta[0]["jlens_tokens"], flush=True)

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
torch.save({"acts": A, "meta": meta, "target": target, "layer": layer}, a.out)
json.dump(meta, open(str(a.out).replace(".pt", "_meta.json"), "w"), indent=1)
print(f"wrote {a.out}", flush=True)
