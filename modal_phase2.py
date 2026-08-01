"""Phase 2 -- SAE steering as GROUND TRUTH for the other two instruments.

Phase 1 showed J-lens and NLA agree far above a mismatch null, but agreement is correlational:
it could mean shared content or shared priors. Steering fixes that. We inject a KNOWN SAE
feature into the layer-41 residual and ask whether the other two instruments report it.

  ground truth = the feature's Neuronpedia label
  readers      = J-lens (linear) and NLA (trained verbalizer)
  controls     = unsteered / random direction of matched norm / the feature's NEGATION

A real detection must beat all three. This is rung 5's discipline applied to instrument
validation rather than to a feature.

  modal run modal_phase2.py
"""
import os, modal

app = modal.App("trilens-phase2")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("transformers>=4.57,<6", "accelerate", "safetensors", "pyyaml",
                      "huggingface_hub", "sentencepiece", "protobuf"))
cache = modal.Volume.from_name("hf-cache-nla", create_if_missing=True)

TARGET="google/gemma-3-27b-it"; AV_ID="kitft/nla-gemma3-27b-L41-av"
LAYER,HS_IDX=41,42
JLENS_REPO="neuronpedia/jacobian-lens"
JLENS_PATH="gemma-3-27b-it/jlens/Salesforce-wikitext/gemma-3-27b-it_jacobian_lens.pt"
SAE_REPO="google/gemma-scope-2-27b-it"
SAE_SUB=f"resid_post_all/layer_{LAYER}_width_16k_l0_big"
NP_SOURCE=f"{LAYER}-gemmascope-2-res-16k"
ALPHAS=[0.5, 1.0]          # steering strength as a fraction of ||h||
N_FEATS, POSITIONS = 6, [60, 90]
PROMPTS=[
 "Explain how a volcano erupts and what happens to the surrounding area.",
 "Explain how a fixed-rate mortgage works and what affects the interest rate.",
 "Explain how mitochondria produce energy inside a cell.",
 "Explain how a compiler turns source code into a running program.",
]
STOP=set("the a an of to and or in on at for with is are was were be been being that this these those it its as by from about into than then there their they which who what when where how not no but if so such can may text vector activation token tokens concept explanation snippet snippets describing describes related relating references referring semantic content model language word words context usage term likely signals pattern format structure structured establishing begins final tokens mentions mentioning".split())

def norm_words(s):
    import re
    out=set()
    for w in re.findall(r"[a-z]+", s.lower()):
        if len(w)<3 or w in STOP: continue
        if len(w)>4 and w.endswith("es"): out.add(w[:-2])
        if len(w)>3 and w.endswith("s"): out.add(w[:-1])
        out.add(w)
    return out

def overlap(a,b):
    A=norm_words(" ".join(a) if isinstance(a,list) else a); B=norm_words(" ".join(b) if isinstance(b,list) else b)
    if not A or not B: return 0.0
    return len(A&B)/min(len(A),len(B))


@app.function(image=image, gpu="H100", timeout=120*60, volumes={"/cache": cache},
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN","")})])
def run():
    import re, gc, gzip, json, urllib.request, statistics as st
    import torch, yaml
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    os.environ["HF_HOME"]="/cache"; os.environ["HF_HUB_DISABLE_XET"]="1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"

    # ---- SAE + labels; select ONLY features that actually have a label (the phase-1 fix) ----
    w=load_file(hf_hub_download(SAE_REPO,f"{SAE_SUB}/params.safetensors"))
    W_dec=w["w_dec"].float(); W_enc=w["w_enc"].float(); b_enc=w["b_enc"].float()
    thr=w.get("threshold",torch.zeros_like(b_enc)).float()
    labels={}
    for b in range(8):
        url=f"https://neuronpedia-datasets.s3.us-east-1.amazonaws.com/v1/gemma-3-27b-it/{NP_SOURCE}/explanations/batch-{b}.jsonl.gz"
        try: raw=gzip.decompress(urllib.request.urlopen(url,timeout=90).read())
        except Exception: break
        for line in raw.decode().splitlines():
            try:
                r=json.loads(line); d=(r.get("description") or "").strip()
                if d: labels[int(r["index"])]=d
            except Exception: pass
    print(f"labelled features: {len(labels)} / {W_dec.shape[0]}", flush=True)
    # pick specific, contentful labels (many distinct content words, concrete)
    cand=sorted(labels.items(), key=lambda kv: -len(norm_words(kv[1])))
    feats=[(f,l) for f,l in cand if 4 <= len(norm_words(l)) <= 12][:N_FEATS]
    for f,l in feats: print(f"  feature {f}: {l[:95]}", flush=True)

    # ---- target: activations + J-lens machinery ----
    ttok=AutoTokenizer.from_pretrained(TARGET)
    tgt=AutoModelForCausalLM.from_pretrained(TARGET,dtype=torch.bfloat16,device_map="cuda").eval()
    Jl=torch.load(hf_hub_download(JLENS_REPO,JLENS_PATH),map_location="cpu",weights_only=False)["J"][LAYER].float().cuda()
    stack=tgt.model.language_model; W_U=tgt.get_output_embeddings().weight
    def jl_read(h):
        with torch.no_grad():
            x=(Jl@h.cuda()).to(torch.bfloat16)
            x=stack.norm(x.unsqueeze(0)).squeeze(0)
            lg=W_U.float()@x.float()
            return " ".join(ttok.decode([t]) for t in lg.topk(12).indices.tolist())
    base_h=[]
    for p in PROMPTS:
        chat=ttok.apply_chat_template([{"role":"user","content":p}],tokenize=False,add_generation_prompt=True)
        ids=ttok(chat,add_special_tokens=False,return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            full=tgt.generate(ids,max_new_tokens=140,do_sample=False)
            hs=tgt(full,output_hidden_states=True).hidden_states[HS_IDX][0].float()
        for pos in POSITIONS:
            if pos < hs.shape[0]: base_h.append((p,pos,hs[pos].cpu()))
    print(f"base activations: {len(base_h)}", flush=True)

    rng=torch.Generator().manual_seed(0)
    trials=[]
    for f,lab in feats:
        d=W_dec[f]; u=d/d.norm()
        rnd=torch.randn(d.shape[0],generator=rng); rnd=rnd/rnd.norm()
        for (p,pos,h) in base_h:
            for a in ALPHAS:
                k=a*h.norm()
                for cond,vec in (("steer",u),("negate",-u),("random",rnd)):
                    trials.append({"feat":f,"label":lab,"prompt":p,"pos":pos,"alpha":a,
                                   "cond":cond,"h":(h+k*vec)})
            trials.append({"feat":f,"label":lab,"prompt":p,"pos":pos,"alpha":0.0,
                           "cond":"unsteered","h":h})
    print(f"trials: {len(trials)}", flush=True)
    for t in trials: t["jlens"]=jl_read(t["h"])
    del tgt,stack,W_U,Jl,hs; gc.collect(); torch.cuda.empty_cache()
    print(f"after target free: {torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)

    # ---- NLA verbalization ----
    cfg=yaml.safe_load(open(hf_hub_download(AV_ID,"nla_meta.yaml")))
    T=cfg["tokens"]; SCALE=float(cfg["extraction"]["injection_scale"])
    atok=AutoTokenizer.from_pretrained(AV_ID)
    av=AutoModelForCausalLM.from_pretrained(AV_ID,dtype=torch.bfloat16,device_map="cuda").eval()
    emb=av.get_input_embeddings()
    s=atok.apply_chat_template([{"role":"user","content":cfg["prompt_templates"]["av"].format(
        injection_char=T["injection_char"])}],tokenize=False,add_generation_prompt=True)
    pids=atok(s,add_special_tokens=False)["input_ids"]
    slot=next(i for i,t in enumerate(pids) if t==T["injection_token_id"]
              and pids[i-1]==T["injection_left_neighbor_id"] and pids[i+1]==T["injection_right_neighbor_id"])
    base=emb(torch.tensor([pids],device=av.device))
    for i,t in enumerate(trials):
        v=t["h"].float(); v=v*(SCALE/v.norm())
        e=base.clone(); e[0,slot]=v.to(e.dtype).to(e.device)
        with torch.no_grad():
            g=av.generate(inputs_embeds=e,max_new_tokens=100,do_sample=False,
                          attention_mask=torch.ones(e.shape[:2],dtype=torch.long,device=e.device))
        txt=atok.decode(g[0],skip_special_tokens=True)
        m=re.search(r"<explanation>\s*(.*?)\s*(</explanation>|$)",txt,re.DOTALL)
        t["nla"]=(m.group(1) if m else txt).strip()
        if i%25==0: print(f"  {i+1}/{len(trials)}", flush=True)

    # ---- score against ground truth (the feature's label) ----
    def agg(cond,alpha,key):
        xs=[overlap(t[key],t["label"]) for t in trials
            if t["cond"]==cond and (alpha is None or t["alpha"]==alpha)]
        return (st.mean(xs) if xs else 0.0), len(xs)
    print(f"\n{'condition':26s} {'J-lens':>9} {'NLA':>9}   (overlap with the injected feature's label)")
    out={}
    for a in ALPHAS:
        for cond in ("steer","negate","random"):
            j,_=agg(cond,a,"jlens"); n,_=agg(cond,a,"nla")
            out[f"{cond}@{a}"]={"jlens":j,"nla":n}
            print(f"{cond+' alpha='+str(a):26s} {j:9.3f} {n:9.3f}", flush=True)
    j,_=agg("unsteered",None,"jlens"); n,_=agg("unsteered",None,"nla")
    out["unsteered"]={"jlens":j,"nla":n}
    print(f"{'unsteered (baseline)':26s} {j:9.3f} {n:9.3f}")
    print("\nA real detection: steer >> unsteered ~ random, and negate should NOT exceed steer.")
    for t in trials: t.pop("h",None)
    torch.save({"trials":trials},"/cache/phase2_trials.pt"); cache.commit()
    return out


@app.local_entrypoint()
def main():
    import json; print(json.dumps(run.remote(), indent=1))
