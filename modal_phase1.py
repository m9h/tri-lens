"""Phase 1 -- do three interpretability instruments agree about the same activation?

J-lens (GWT), NLA (Anthropic), and a Gemma Scope 2 SAE all read the SAME layer-41 residual of
gemma-3-27b-it. Scored against a MISMATCH NULL: readouts re-paired across DIFFERENT prompts.
Fluent instruments always produce plausible-looking overlap; only excess over the mismatch
baseline is evidence of a shared signal.

Pipeline verified green first (modal_nla_test.py): fve_nrm 0.839 vs published 0.821.
Positions are sampled >= 50 because the AV's datagen used min_position=50.

  modal run modal_phase1.py
"""
import os, modal

app = modal.App("trilens-phase1")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("transformers>=4.57,<6", "accelerate", "safetensors", "pyyaml",
                      "huggingface_hub", "sentencepiece", "protobuf"))
cache = modal.Volume.from_name("hf-cache-nla", create_if_missing=True)

TARGET = "google/gemma-3-27b-it"; AV_ID = "kitft/nla-gemma3-27b-L41-av"
LAYER, HS_IDX = 41, 42
JLENS_REPO = "neuronpedia/jacobian-lens"
JLENS_PATH = "gemma-3-27b-it/jlens/Salesforce-wikitext/gemma-3-27b-it_jacobian_lens.pt"
SAE_REPO = "google/gemma-scope-2-27b-it"
SAE_SUB = f"resid_post_all/layer_{LAYER}_width_16k_l0_big"      # l0 'medium' does not exist here
NP_SOURCE = f"{LAYER}-gemmascope-2-res-16k"
POSITIONS = [60, 85, 110, 135]

PROMPTS = [
 "Explain how a volcano erupts and what happens to the surrounding area.",
 "Explain how a fixed-rate mortgage works and what affects the interest rate.",
 "Explain the rules of cricket to someone who has never seen a match.",
 "Describe what happens in a typical opera and why the form endures.",
 "Explain how glaciers form and how they reshape a landscape.",
 "Explain how mitochondria produce energy inside a cell.",
 "Explain how earthquakes happen along tectonic fault lines.",
 "Explain how a compiler turns source code into a running program.",
 "Describe how migrating birds navigate over long distances.",
 "Explain how coral reefs form and why they are bleaching.",
 "Explain how bread dough rises and what yeast is doing.",
 "Explain how a vaccine trains the immune system.",
]

STOP = set("the a an of to and or in on at for with is are was were be been being that this these those it its as by from about into than then there their they which who what when where how not no but if so such can may text vector activation token tokens concept explanation snippet snippets describing describes related relating references referring semantic content model language word words context usage term likely signals pattern format structure structured establishing begins final".split())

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
    A=norm_words(" ".join(a) if isinstance(a,list) else a)
    B=norm_words(" ".join(b) if isinstance(b,list) else b)
    if not A or not B: return 0.0
    return len(A&B)/min(len(A),len(B))


@app.function(image=image, gpu="H100", timeout=90*60, volumes={"/cache": cache},
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN","")})])
def run():
    import re, gc, gzip, json, urllib.request, statistics as st
    import torch, yaml
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    os.environ["HF_HOME"]="/cache"; os.environ["HF_HUB_DISABLE_XET"]="1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"

    CKPT = "/cache/phase1_items.pt"
    if os.path.exists(CKPT):
        blob = torch.load(CKPT, map_location="cpu", weights_only=False)
        items = blob["items"]
        print(f"RESUMED {len(items)} items from checkpoint (skipping target + AV)", flush=True)
    else:
        items = None

    # ---------- 1. target: activations + J-lens readout ----------
    if items is None:
      ttok = AutoTokenizer.from_pretrained(TARGET)
      tgt = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.bfloat16, device_map="cuda").eval()
      J = torch.load(hf_hub_download(JLENS_REPO, JLENS_PATH), map_location="cpu", weights_only=False)["J"]
      Jl = J[LAYER].float()
      stack = tgt.model.language_model
      W_U = tgt.get_output_embeddings().weight
      items=[]
      for pi,p in enumerate(PROMPTS):
        chat = ttok.apply_chat_template([{"role":"user","content":p}], tokenize=False,
                                        add_generation_prompt=True)
        ids = ttok(chat, add_special_tokens=False, return_tensors="pt").input_ids.to(tgt.device)
        with torch.no_grad():
            full = tgt.generate(ids, max_new_tokens=150, do_sample=False)
            hs = tgt(full, output_hidden_states=True).hidden_states[HS_IDX][0].float()
        n = hs.shape[0]
        for pos in POSITIONS:
            if pos >= n: continue
            h = hs[pos].cpu()
            with torch.no_grad():
                x = (Jl.to(tgt.device) @ h.to(tgt.device)).to(torch.bfloat16)
                x = stack.norm(x.unsqueeze(0)).squeeze(0)
                lg = (W_U.float() @ x.float())
                toks = [ttok.decode([t]) for t in lg.topk(12).indices.tolist()]
            items.append({"prompt_idx":pi,"prompt":p,"pos":pos,"h":h,"jlens":" ".join(toks)})
      print(f"items: {len(items)} from {len(PROMPTS)} prompts", flush=True)
      print("jlens sample:", items[0]["jlens"], flush=True)
      # `stack` and `W_U` alias submodules of tgt -- deleting tgt alone frees nothing and the
      # next 27B load OOMs. Drop every reference, then collect.
      del tgt, stack, W_U, J, Jl, hs
      gc.collect(); torch.cuda.empty_cache()
      print(f"after target free: {torch.cuda.memory_allocated()/2**30:.1f} GiB allocated", flush=True)

      # ---------- 2. NLA verbalization (verified config: NO sqrt(d) divide) ----------
      cfg = yaml.safe_load(open(hf_hub_download(AV_ID,"nla_meta.yaml")))
      T=cfg["tokens"]; SCALE=float(cfg["extraction"]["injection_scale"])
      atok = AutoTokenizer.from_pretrained(AV_ID)
      av = AutoModelForCausalLM.from_pretrained(AV_ID, dtype=torch.bfloat16, device_map="cuda").eval()
      emb=av.get_input_embeddings()
      s=atok.apply_chat_template([{"role":"user","content":cfg["prompt_templates"]["av"].format(
        injection_char=T["injection_char"])}],tokenize=False,add_generation_prompt=True)
      pids=atok(s,add_special_tokens=False)["input_ids"]
      pos_slot=next(i for i,t in enumerate(pids) if t==T["injection_token_id"]
                  and pids[i-1]==T["injection_left_neighbor_id"] and pids[i+1]==T["injection_right_neighbor_id"])
      base=emb(torch.tensor([pids],device=av.device))
      for k,it in enumerate(items):
        v=it["h"].float(); v=v*(SCALE/v.norm())
        e=base.clone(); e[0,pos_slot]=v.to(e.dtype).to(e.device)
        with torch.no_grad():
            g=av.generate(inputs_embeds=e,max_new_tokens=110,do_sample=False,
                          attention_mask=torch.ones(e.shape[:2],dtype=torch.long,device=e.device))
        t=atok.decode(g[0],skip_special_tokens=True)
        m=re.search(r"<explanation>\s*(.*?)\s*(</explanation>|$)",t,re.DOTALL)
        it["nla"]=(m.group(1) if m else t).strip()
        if k<2: print(f"  NLA[{k}] {it['prompt'][:35]!r} -> {it['nla'][:130]}", flush=True)
      del av, emb, base
      gc.collect(); torch.cuda.empty_cache()
      print(f'after AV free: {torch.cuda.memory_allocated()/2**30:.1f} GiB allocated', flush=True)
      torch.save({"items": items}, CKPT)
      cache.commit()          # persist: a later failure must not discard the 27B stages
      print("checkpointed items to volume", flush=True)

    # ---------- 3. SAE readout + Neuronpedia labels ----------
    w = load_file(hf_hub_download(SAE_REPO, f"{SAE_SUB}/params.safetensors"))
    W_enc,b_enc = w["w_enc"].float(), w["b_enc"].float()   # Gemma Scope 2 keys are lowercase
    thr = w.get("threshold", torch.zeros_like(b_enc)).float()
    labels={}
    for b in range(8):
        url=f"https://neuronpedia-datasets.s3.us-east-1.amazonaws.com/v1/gemma-3-27b-it/{NP_SOURCE}/explanations/batch-{b}.jsonl.gz"
        try: raw=gzip.decompress(urllib.request.urlopen(url,timeout=90).read())
        except Exception: break
        for line in raw.decode().splitlines():
            try:
                r=json.loads(line); labels[int(r["index"])]=r.get("description","")
            except Exception: pass
    print(f"neuronpedia labels: {len(labels)}", flush=True)
    for it in items:
        z = it["h"].float() @ W_enc + b_enc
        acts = z*(z>thr)
        top = acts.topk(8).indices.tolist()
        it["sae"] = " ; ".join(labels.get(t,"") for t in top).strip(" ;")
        it["sae_feats"]=top

    # ---------- 4. agreement vs MISMATCH NULL (paired across DIFFERENT prompts) ----------
    def report(x,y):
        M=[it for it in items if it.get(x) and it.get(y)]
        n=len(M)
        matched=[overlap(it[x],it[y]) for it in M]
        null=[]
        for i,a in enumerate(M):
            for j,b in enumerate(M):
                if a["prompt_idx"]!=b["prompt_idx"]:
                    null.append(overlap(a[x],b[y]))
        m,mm=st.mean(matched),st.mean(null)
        sd=st.pstdev(null)
        z=(m-mm)/sd if sd>1e-3 else None
        above=sum(1 for i,a in enumerate(M)
                  if overlap(a[x],a[y])>max([overlap(a[x],b[y]) for b in M if b["prompt_idx"]!=a["prompt_idx"]]+[0]))/n
        return dict(n=n,matched=m,mismatched=mm,excess=m-mm,z=z,frac_above_own_null=above)

    print(f"\n{'pair':22s} {'n':>4} {'matched':>8} {'mismatch':>9} {'excess':>8} {'z':>7} {'frac>null':>10}")
    out={}
    for x,y in (("jlens","nla"),("jlens","sae"),("nla","sae")):
        r=report(x,y); out[f"{x}|{y}"]=r
        zz = "n/a" if r["z"] is None else f"{r['z']:+.2f}"
        print(f"{x+' vs '+y:22s} {r['n']:4d} {r['matched']:8.3f} {r['mismatched']:9.3f} "
              f"{r['excess']:+8.3f} {zz:>7} {r['frac_above_own_null']:10.2f}", flush=True)
    print("\nCONTROL: excess > 0 and frac>null well above chance means the instruments read a")
    print("shared signal. excess ~ 0 means their apparent agreement is shared style, not content.")
    for it in items: it.pop("h",None)
    return {"report":out,"items":items[:12]}


@app.local_entrypoint()
def main():
    import json
    r = run.remote()
    print(json.dumps(r["report"], indent=1))
