"""Stage B -- verbalize each saved activation with the NLA (AV) via an SGLang server.

Every model-specific constant comes from the checkpoint's nla_meta.yaml sidecar; hardcoding
any of them is how this silently produces fluent nonsense. Assumes the server is already up:

  python -m sglang.launch_server --model-path <AV> --port 30000 \
      --disable-radix-cache --mem-fraction-static 0.85 --attention-backend fa3

  python scripts/stage_b.py --acts results/stage_a.pt --out results/stage_b.json
"""
import argparse, json, re, sys
from pathlib import Path
import httpx, orjson, torch, yaml
from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trilens import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--acts", default="results/stage_a.pt")
ap.add_argument("--out", default="results/stage_b.json")
ap.add_argument("--url", default="http://127.0.0.1:30000")
ap.add_argument("--av", default=C.NLA_AV)
ap.add_argument("--max-new-tokens", type=int, default=200)
ap.add_argument("--temperature", type=float, default=1.0)
a = ap.parse_args()

cfg = yaml.safe_load(open(hf_hub_download(a.av, "nla_meta.yaml")))
tok = AutoTokenizer.from_pretrained(a.av)
inj = cfg["injection"] if "injection" in cfg else cfg
SCALE = float(inj.get("injection_scale", cfg.get("injection_scale")))
CHAR = inj.get("injection_char", cfg.get("injection_char"))
TID = int(inj.get("injection_token_id", cfg.get("injection_token_id")))
LID = int(inj.get("injection_left_neighbor_id", cfg.get("injection_left_neighbor_id")))
RID = int(inj.get("injection_right_neighbor_id", cfg.get("injection_right_neighbor_id")))
TMPL = cfg["prompt_templates"]["av"]
print(f"sidecar: scale={SCALE} char={CHAR!r} tid={TID} neighbours=({LID},{RID})", flush=True)

# Sanity-check the sidecar against the LIVE tokenizer -- a mismatch means the checkpoint and
# tokenizer disagree, and every downstream explanation would be built on the wrong slot.
assert tok.convert_tokens_to_ids(tok.tokenize(CHAR))[0] == TID or TID in tok(CHAR)["input_ids"], \
    "injection_token_id does not match this tokenizer"

# Embedding table + Gemma-3's sqrt(d) forward-pass scale, applied manually here.
emb_w = None
for f in ["model.safetensors", "model-00001-of-00012.safetensors"]:
    try:
        p = hf_hub_download(a.av, f)
        with safe_open(p, framework="pt") as h:
            for k in h.keys():
                if k.endswith("embed_tokens.weight"):
                    emb_w = h.get_tensor(k).float(); break
        if emb_w is not None: break
    except Exception:
        continue
if emb_w is None:
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(a.av, dtype=torch.float32, device_map="cpu")
    emb_w = m.get_input_embeddings().weight.detach().float(); del m
d_model = emb_w.shape[1]
embed_scale = d_model ** 0.5 if "gemma" in a.av.lower() else 1.0
print(f"d_model={d_model} embed_scale={embed_scale:.2f}", flush=True)

content = TMPL.format(injection_char=CHAR)
ids = tok.apply_chat_template([{"role": "user", "content": content}],
                              tokenize=True, add_generation_prompt=True)   # ONE call: no double-BOS
pos = None
for i, t in enumerate(ids):
    if t == TID and i > 0 and i + 1 < len(ids) and ids[i-1] == LID and ids[i+1] == RID:
        pos = i; break
assert pos is not None, "injection slot not found with matching neighbours"
print(f"prompt {len(ids)} tokens, injection slot at {pos}", flush=True)

blob = torch.load(a.acts, map_location="cpu", weights_only=False)
A, meta = blob["acts"], blob["meta"]
base = (emb_w[torch.tensor(ids)] * embed_scale)                    # [T, d]

client = httpx.Client(timeout=300)
out = []
for i in range(A.shape[0]):
    v = A[i].float()
    v = v * (SCALE / v.norm())                                    # L2-rescale to injection_scale
    e = base.clone(); e[pos] = v
    payload = {"input_embeds": e.contiguous().numpy(),            # NEVER also send input_ids
               "sampling_params": {"temperature": a.temperature,
                                   "max_new_tokens": a.max_new_tokens,
                                   "skip_special_tokens": False}}
    r = client.post(f"{a.url}/generate", content=orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY))
    txt = r.json().get("text", "")
    m = re.search(r"<explanation>\s*(.*?)\s*</explanation>", txt, re.DOTALL)
    rec = dict(meta[i]); rec["nla"] = (m.group(1) if m else txt).strip(); rec["nla_raw_len"] = len(txt)
    out.append(rec)
    if i < 2: print(f"  [{i}] {rec['nla'][:160]}", flush=True)
    if i % 10 == 0: print(f"  {i+1}/{A.shape[0]}", flush=True)

json.dump(out, open(a.out, "w"), indent=1)
print(f"wrote {a.out}", flush=True)
