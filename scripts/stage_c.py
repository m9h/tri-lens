"""Stage C -- SAE readout at layer 41 + the three-way agreement scoring with the mismatch null.

Runs on CPU/GPU without the 27B models loaded: it only needs the saved activations, the SAE,
and the stage-B explanations.
"""
import argparse, gzip, json, sys, urllib.request
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trilens import config as C
from trilens.agreement import matched_vs_mismatched, overlap

ap = argparse.ArgumentParser()
ap.add_argument("--acts", default="results/stage_a.pt")
ap.add_argument("--nla", default="results/stage_b.json")
ap.add_argument("--out", default="results/stage_c.json")
ap.add_argument("--topk", type=int, default=8)
a = ap.parse_args()

sys.path.insert(0, "/home/mhough/Workspace/societies-of-thought")
try:
    from sot.gemma_sae import load_gemma_sae
    sae = load_gemma_sae(C.LAYER, model=C.TARGET, width=C.SAE_WIDTH, l0=C.SAE_L0, device="cpu")
    print("loaded Gemma Scope 2 SAE via sot.gemma_sae", flush=True)
except Exception as e:
    print(f"sot.gemma_sae unavailable ({type(e).__name__}: {e}); using direct load", flush=True)
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    sub = f"resid_post_all/layer_{C.LAYER}_width_{C.SAE_WIDTH}_l0_{C.SAE_L0}"
    w = load_file(hf_hub_download(C.SAE_REPO, f"{sub}/params.safetensors"))
    class _S:
        def __init__(s, w):
            s.W_enc, s.b_enc = w["W_enc"].float(), w["b_enc"].float()
            s.thr = w.get("threshold", torch.zeros_like(s.b_enc)).float()
        def encode(s, x):
            z = x.float() @ s.W_enc + s.b_enc
            return z * (z > s.thr)
    sae = _S(w)

# Neuronpedia labels for this layer -- required to compare an SAE readout to NLA prose.
def load_labels():
    src = f"{C.LAYER}-gemmascope-2-res-{C.SAE_WIDTH}"
    base = "https://neuronpedia-datasets.s3.us-east-1.amazonaws.com/v1"
    lab = {}
    for b in range(6):
        url = f"{base}/{C.NP_MODEL_ID}/{src}/explanations/batch-{b}.jsonl.gz"
        try:
            raw = gzip.decompress(urllib.request.urlopen(url, timeout=60).read())
        except Exception:
            break
        for line in raw.decode().splitlines():
            try:
                r = json.loads(line); lab[int(r["index"])] = r.get("description", "")
            except Exception:
                pass
    return lab

labels = load_labels()
print(f"neuronpedia labels: {len(labels)}", flush=True)

blob = torch.load(a.acts, map_location="cpu", weights_only=False)
A = blob["acts"]
items = json.load(open(a.nla))
for i in range(A.shape[0]):
    acts = sae.encode(A[i])
    top = acts.topk(a.topk).indices.tolist()
    items[i]["sae_features"] = top
    items[i]["sae"] = " ; ".join(labels.get(t, "") for t in top).strip(" ;")

pairs = [("jlens_tokens", "nla"), ("jlens_tokens", "sae"), ("nla", "sae")]
report = {}
for x, y in pairs:
    r = matched_vs_mismatched(items, x, y, shift=5)
    report[f"{x}__{y}"] = r
    z = "n/a" if r.get("z_vs_null") is None else f"{r['z_vs_null']:+.2f}"
    print(f"  {x:14s} vs {y:5s}  n={r['n']:3d}  matched {r['matched']:.3f}  "
          f"mismatched {r['mismatched']:.3f}  excess {r['excess']:+.3f}  z {z}  "
          f"frac>own-null {r['frac_items_above_own_null']:.2f}", flush=True)

json.dump({"report": report, "items": items}, open(a.out, "w"), indent=1)
print(f"wrote {a.out}", flush=True)
