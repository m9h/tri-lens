"""Which layer convention did the NLA train on? Use the NLA's OWN objective as the oracle.

AV(h) -> text -> AR(text) -> h_hat, and cosine(h_hat, h) is what the pair was trained to
maximise. Feed candidate layers; the correct convention should reconstruct well and the wrong
ones badly. HF hidden_states[i] is the output of block i-1, so 'layer 41' is ambiguous by one.
"""
import re, sys
from pathlib import Path
import torch, yaml
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trilens import config as C
from trilens.prompts import PROMPTS

cfg = yaml.safe_load(open(hf_hub_download(C.NLA_AV, "nla_meta.yaml")))
T = cfg["tokens"]; SCALE = float(cfg["extraction"]["injection_scale"])
MSE_SCALE = float(cfg["extraction"]["mse_scale"])
NP = 4
CANDS = [40, 41, 42]                     # hidden_states indices to test

# ---- 1. capture hidden states from the TARGET at all candidate indices ----
ttok = AutoTokenizer.from_pretrained(C.TARGET)
tgt = AutoModelForCausalLM.from_pretrained(C.TARGET, dtype=torch.bfloat16, device_map="cuda").eval()
H = {c: [] for c in CANDS}
with torch.no_grad():
    for p in PROMPTS[:NP]:
        ids = ttok(p, return_tensors="pt").input_ids.to(tgt.device)
        hs = tgt(ids, output_hidden_states=True).hidden_states
        for c in CANDS:
            H[c].append(hs[c][0, -1].float().cpu())
print("captured; n_hidden_states =", len(hs), flush=True)
for c in CANDS:
    print(f"  hidden_states[{c}] norms:", [round(float(v.norm()),1) for v in H[c]], flush=True)
del tgt; torch.cuda.empty_cache()

# ---- 2. AV ----
atok = AutoTokenizer.from_pretrained(C.NLA_AV)
av = AutoModelForCausalLM.from_pretrained(C.NLA_AV, dtype=torch.bfloat16, device_map="cuda").eval()
emb = av.get_input_embeddings(); d = emb.weight.shape[1]
s = atok.apply_chat_template([{"role":"user","content":cfg["prompt_templates"]["av"].format(
        injection_char=T["injection_char"])}], tokenize=False, add_generation_prompt=True)
ids = atok(s, add_special_tokens=False)["input_ids"]
pos = next(i for i,t in enumerate(ids) if t==T["injection_token_id"]
           and ids[i-1]==T["injection_left_neighbor_id"] and ids[i+1]==T["injection_right_neighbor_id"])
base = emb(torch.tensor([ids], device=av.device))
texts = {}
for c in CANDS:
    texts[c] = []
    for v in H[c]:
        vv = v.float(); vv = vv * (SCALE / vv.norm())
        e = base.clone(); e[0,pos] = (vv/(d**0.5)).to(e.dtype).to(e.device)
        with torch.no_grad():
            gen = av.generate(inputs_embeds=e, attention_mask=torch.ones(e.shape[:2],dtype=torch.long,device=e.device),
                              max_new_tokens=100, do_sample=False)
        txt = atok.decode(gen[0], skip_special_tokens=True)
        m = re.search(r"<explanation>\s*(.*?)\s*(</explanation>|$)", txt, re.DOTALL)
        texts[c].append((m.group(1) if m else txt).strip())
    print(f"  AV[hs{c}] ex: {texts[c][0][:110]!r}", flush=True)
del av; torch.cuda.empty_cache()

# ---- 3. AR + reconstruction cosine (the NLA's own training objective) ----
rtok = AutoTokenizer.from_pretrained(C.NLA_AR)
ar = AutoModelForCausalLM.from_pretrained(C.NLA_AR, dtype=torch.bfloat16, device_map="cuda",
                                          output_hidden_states=True).eval()
vh_path = None
try: vh_path = hf_hub_download(C.NLA_AR, "value_head.safetensors")
except Exception as e: print("no value_head.safetensors:", e, flush=True)
W = load_file(vh_path) if vh_path else None
Wv = (list(W.values())[0].float() if W else None)
print("value_head:", None if Wv is None else tuple(Wv.shape), flush=True)
ar_t = cfg["prompt_templates"]["ar"]
print("\nreconstruction cosine (higher = this is the layer the NLA was trained on):", flush=True)
for c in CANDS:
    cos = []
    for txt, gold in zip(texts[c], H[c]):
        p = ar_t.format(explanation=txt)
        iid = rtok(p, add_special_tokens=True, return_tensors="pt").input_ids.to(ar.device)
        with torch.no_grad():
            o = ar(iid)
        h_last = o.hidden_states[-1][0,-1].float()
        pred = (h_last @ Wv.T.to(h_last.device)) if Wv is not None else h_last
        pn = pred/pred.norm(); gn = gold.to(pn.device)/gold.norm()
        cos.append(float(pn@gn))
    print(f"  hidden_states[{c}]: cos = {[round(x,3) for x in cos]}  mean {sum(cos)/len(cos):+.3f}", flush=True)
