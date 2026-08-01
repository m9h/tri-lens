"""Does the NLA's reconstruction cosine survive a MISMATCH NULL?

Round-trip fidelity is the NLA's training objective and its faithfulness argument. But deep
transformer activations share a large mean direction, so cos(pred, gold) can look excellent
while carrying no item-specific information. The test: reconstruct from item i's explanation
and score it against item j's activation. If off-diagonal ~= diagonal, the metric is measuring
the shared direction, not the content.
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
T = cfg["tokens"]; SCALE=float(cfg["extraction"]["injection_scale"]); LAYER=41; N=8

ttok = AutoTokenizer.from_pretrained(C.TARGET)
tgt = AutoModelForCausalLM.from_pretrained(C.TARGET, dtype=torch.bfloat16, device_map="cuda").eval()
G=[]
with torch.no_grad():
    for p in PROMPTS[:N]:
        hs = tgt(ttok(p,return_tensors="pt").input_ids.to(tgt.device), output_hidden_states=True).hidden_states
        G.append(hs[LAYER][0,-1].float().cpu())
del tgt; torch.cuda.empty_cache()
Gm = torch.stack(G)
mu = Gm.mean(0)
pair = torch.nn.functional.cosine_similarity(Gm.unsqueeze(1), Gm.unsqueeze(0), dim=-1)
off = pair[~torch.eye(N,dtype=bool)]
print(f"activations: mean pairwise cos between DIFFERENT prompts = {off.mean():.3f} "
      f"(min {off.min():.3f})  <- if high, a shared direction dominates", flush=True)

atok = AutoTokenizer.from_pretrained(C.NLA_AV)
av = AutoModelForCausalLM.from_pretrained(C.NLA_AV, dtype=torch.bfloat16, device_map="cuda").eval()
emb=av.get_input_embeddings(); d=emb.weight.shape[1]
s=atok.apply_chat_template([{"role":"user","content":cfg["prompt_templates"]["av"].format(
    injection_char=T["injection_char"])}],tokenize=False,add_generation_prompt=True)
ids=atok(s,add_special_tokens=False)["input_ids"]
pos=next(i for i,t in enumerate(ids) if t==T["injection_token_id"]
         and ids[i-1]==T["injection_left_neighbor_id"] and ids[i+1]==T["injection_right_neighbor_id"])
base=emb(torch.tensor([ids],device=av.device))
texts=[]
for v in G:
    vv=v.float(); vv=vv*(SCALE/vv.norm())
    e=base.clone(); e[0,pos]=(vv/(d**0.5)).to(e.dtype).to(e.device)
    with torch.no_grad():
        g=av.generate(inputs_embeds=e,attention_mask=torch.ones(e.shape[:2],dtype=torch.long,device=e.device),
                      max_new_tokens=100,do_sample=False)
    t=atok.decode(g[0],skip_special_tokens=True)
    m=re.search(r"<explanation>\s*(.*?)\s*(</explanation>|$)",t,re.DOTALL)
    texts.append((m.group(1) if m else t).strip())
del av; torch.cuda.empty_cache()

rtok=AutoTokenizer.from_pretrained(C.NLA_AR)
ar=AutoModelForCausalLM.from_pretrained(C.NLA_AR,dtype=torch.bfloat16,device_map="cuda",
                                        output_hidden_states=True).eval()
Wv=list(load_file(hf_hub_download(C.NLA_AR,"value_head.safetensors")).values())[0].float()
P=[]
for t in texts:
    iid=rtok(cfg["prompt_templates"]["ar"].format(explanation=t),add_special_tokens=True,
             return_tensors="pt").input_ids.to(ar.device)
    with torch.no_grad(): o=ar(iid)
    h=o.hidden_states[-1][0,-1].float()
    P.append((h @ Wv.T.to(h.device)).cpu())
Pm=torch.stack(P)

M=torch.nn.functional.cosine_similarity(Pm.unsqueeze(1),Gm.unsqueeze(0),dim=-1)   # [pred i, gold j]
diag=M.diag(); offd=M[~torch.eye(N,dtype=bool)]
print(f"\nRECONSTRUCTION COSINE (raw):")
print(f"  matched   (pred_i vs gold_i): {diag.mean():+.4f}")
print(f"  MISMATCH  (pred_i vs gold_j): {offd.mean():+.4f}")
print(f"  excess: {diag.mean()-offd.mean():+.4f}")
print(f"  rank-1 retrieval accuracy: {(M.argmax(1)==torch.arange(N)).float().mean():.2f} (chance {1/N:.2f})")
Pc, Gc = Pm-Pm.mean(0), Gm-mu
Mc=torch.nn.functional.cosine_similarity(Pc.unsqueeze(1),Gc.unsqueeze(0),dim=-1)
dc, oc = Mc.diag(), Mc[~torch.eye(N,dtype=bool)]
print(f"\nMEAN-CENTRED (removes the shared direction):")
print(f"  matched {dc.mean():+.4f}   mismatch {oc.mean():+.4f}   excess {dc.mean()-oc.mean():+.4f}")
print(f"  rank-1 retrieval: {(Mc.argmax(1)==torch.arange(N)).float().mean():.2f}")
