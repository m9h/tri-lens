"""Stage B (transformers path) -- verbalize activations with the NLA AV, no SGLang.

The NLA recipe targets an SGLang server that forwards raw input_embeds. HF's Gemma-3 may
instead apply its sqrt(d) embedding normaliser *inside* forward(). Whether it does changes
where the injected vector must sit by a factor of ~73, so this CALIBRATES it empirically
rather than assuming: run the same prompt through input_ids and through inputs_embeds, and
see which construction reproduces the input_ids logits.
"""
import argparse, json, re, sys
from pathlib import Path
import torch, yaml
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trilens import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--acts", default="results/stage_a.pt")
ap.add_argument("--out", default="results/stage_b.json")
ap.add_argument("--av", default=C.NLA_AV)
ap.add_argument("--max-new-tokens", type=int, default=160)
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

cfg = yaml.safe_load(open(hf_hub_download(a.av, "nla_meta.yaml")))
def g(key):
    """Recursive lookup: the sidecar nests these under extraction.* / tokens.*."""
    def walk(d):
        for k, v in d.items():
            if k == key: return v
            if isinstance(v, dict):
                r = walk(v)
                if r is not None: return r
        return None
    r = walk(cfg)
    if r is None: raise KeyError(key)
    return r
SCALE = float(g("injection_scale")); CHAR = g("injection_char")
TID = int(g("injection_token_id")); LID = int(g("injection_left_neighbor_id"))
RID = int(g("injection_right_neighbor_id")); TMPL = cfg["prompt_templates"]["av"]
print(f"sidecar: injection_scale={SCALE} char={CHAR!r} tid={TID} layer={g('extraction_layer_index')}", flush=True)

tok = AutoTokenizer.from_pretrained(a.av)
model = AutoModelForCausalLM.from_pretrained(a.av, dtype=torch.bfloat16, device_map="cuda").eval()
emb = model.get_input_embeddings()
d_model = emb.weight.shape[1]

# apply_chat_template(tokenize=True) returns a BatchEncoding here, not a list -- iterating it
# yields its KEYS. Use the documented two-step path, with add_special_tokens=False because the
# rendered template already carries <bos> (otherwise every slot index shifts by one).
_s = tok.apply_chat_template([{"role": "user", "content": TMPL.format(injection_char=CHAR)}],
                             tokenize=False, add_generation_prompt=True)
ids = tok(_s, add_special_tokens=False)["input_ids"]
pos = next((i for i, t in enumerate(ids)
            if t == TID and 0 < i < len(ids)-1 and ids[i-1] == LID and ids[i+1] == RID), None)
assert pos is not None, "injection slot not found with matching neighbours"
T = torch.tensor([ids], device=model.device)
print(f"prompt {len(ids)} tokens, slot {pos}, d_model {d_model}", flush=True)

# --- calibrate: does forward() scale inputs_embeds internally? ---------------------------
with torch.no_grad():
    ref = model(T).logits[0, -1].float()
    raw = emb(T)
    l_raw = model(inputs_embeds=raw).logits[0, -1].float()
    scaled = raw * (d_model ** 0.5)
    l_scaled = model(inputs_embeds=scaled).logits[0, -1].float()
d_raw = (l_raw - ref).abs().max().item(); d_scaled = (l_scaled - ref).abs().max().item()
internal = d_raw < d_scaled
print(f"calibration: max|logit diff| raw={d_raw:.4f} prescaled={d_scaled:.4f} "
      f"-> forward() {'DOES' if internal else 'does NOT'} scale inputs_embeds internally", flush=True)
embed_scale = d_model ** 0.5
base = raw if internal else scaled          # what we feed
slot_div = embed_scale if internal else 1.0 # so the injected vector lands at the intended magnitude

blob = torch.load(a.acts, map_location="cpu", weights_only=False)
A, meta = blob["acts"], blob["meta"]
N = a.limit or A.shape[0]
out = []
for i in range(N):
    v = A[i].float(); v = v * (SCALE / v.norm())
    e = base.clone(); e[0, pos] = (v / slot_div).to(e.dtype).to(e.device)
    with torch.no_grad():
        gen = model.generate(inputs_embeds=e,
                             attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device=e.device),
                             max_new_tokens=a.max_new_tokens, do_sample=a.temperature > 0,
                             temperature=a.temperature or None)
    txt = tok.decode(gen[0], skip_special_tokens=False)
    m = re.search(r"<explanation>\s*(.*?)\s*</explanation>", txt, re.DOTALL)
    rec = dict(meta[i]); rec["nla"] = (m.group(1) if m else txt).strip()
    out.append(rec)
    if i < 3: print(f"  [{i}] {rec['prompt'][:48]!r}\n       -> {rec['nla'][:200]}", flush=True)
    elif i % 5 == 0: print(f"  {i+1}/{N}", flush=True)

json.dump(out, open(a.out, "w"), indent=1)
print(f"wrote {a.out}", flush=True)
