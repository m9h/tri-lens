"""Does the AV's output actually depend on the injected activation?

Greedy decoding removes sampling noise. If four different activations give the same text, the
vector is not reaching the model and any 'hallucination' conclusion would be OUR bug, not the
NLA's behaviour. Also probes zero and random vectors as reference points.
"""
import sys, re, json
from pathlib import Path
import torch, yaml
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import hf_hub_download
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trilens import config as C

cfg = yaml.safe_load(open(hf_hub_download(C.NLA_AV, "nla_meta.yaml")))
T = cfg["tokens"]; SCALE = float(cfg["extraction"]["injection_scale"])
tok = AutoTokenizer.from_pretrained(C.NLA_AV)
model = AutoModelForCausalLM.from_pretrained(C.NLA_AV, dtype=torch.bfloat16, device_map="cuda").eval()
emb = model.get_input_embeddings(); d = emb.weight.shape[1]
s = tok.apply_chat_template([{"role":"user","content":cfg["prompt_templates"]["av"].format(
        injection_char=T["injection_char"])}], tokenize=False, add_generation_prompt=True)
ids = tok(s, add_special_tokens=False)["input_ids"]
pos = next(i for i,t in enumerate(ids) if t==T["injection_token_id"]
           and ids[i-1]==T["injection_left_neighbor_id"] and ids[i+1]==T["injection_right_neighbor_id"])
tt = torch.tensor([ids], device=model.device)
base = emb(tt)                                   # forward() applies the sqrt(d) scale itself
blob = torch.load("results/stage_a.pt", map_location="cpu", weights_only=False)
A, meta = blob["acts"], blob["meta"]

def run(v, label):
    e = base.clone()
    if v is not None:
        v = v.float(); v = v * (SCALE / v.norm())
        e[0,pos] = (v / (d**0.5)).to(e.dtype).to(e.device)
    with torch.no_grad():
        g = model.generate(inputs_embeds=e, attention_mask=torch.ones(e.shape[:2],dtype=torch.long,device=e.device),
                           max_new_tokens=60, do_sample=False)
    txt = tok.decode(g[0], skip_special_tokens=True)
    m = re.search(r"<explanation>\s*(.*?)\s*(</explanation>|$)", txt, re.DOTALL)
    print(f"  {label:22s} -> {(m.group(1) if m else txt).strip()[:150]!r}", flush=True)
    return txt

print("GREEDY, four different real activations:", flush=True)
outs=[run(A[i], meta[i]['prompt'][:20]) for i in (0,1,2,3)]
print(f"\nall four identical? {len(set(outs))==1}   distinct outputs: {len(set(outs))}/4", flush=True)
print("\nreference vectors:", flush=True)
run(None, "NO injection")
g = torch.Generator().manual_seed(0)
run(torch.randn(d, generator=g), "RANDOM vector")
run(A[0]*0 + 1e-6, "~ZERO vector")
print("\nnorms of real activations:", [round(float(A[i].norm()),1) for i in range(4)], flush=True)
