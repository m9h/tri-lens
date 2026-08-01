"""Within-family sparsity control: Qwen3-30B-A3B (8/128 = 6.2% sparse) vs Qwen3-32B (dense).

Across families, dispersion of per-prompt Jacobians varies ~3x among DENSE models alone
(OLMo-3-32B 1.05 vs Qwen3-32B ~2.9), and the two published MoEs bracket that range
(gpt-oss-20b 12.5% -> 0.9; Inkling 2.3% -> 5.3). So sparsity does not monotonically predict
dispersion, and a cross-family comparison cannot settle it. This holds family, recipe and size
roughly fixed and varies only sparsity.

Metric replicates jlens.fitting.fit_converged EXACTLY (jlens/fitting.py:354):
    mean_rel_change = MAX over source layers of
        ||J_p[l] - J_bar[l]|| / ((n_done + 1) * ||J_bar[l]||)
with J_bar the running mean BEFORE this prompt. Normalised dispersion = mrc x (n+1).
bfloat16 throughout, so there is no quantization confound.

  modal run modal_qwen_moe.py
"""
import os, modal

app = modal.App("qwen-moe-dispersion")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("transformers>=4.57,<6", "accelerate", "safetensors", "datasets",
                      "huggingface_hub", "sentencepiece", "protobuf")
         .pip_install("git+https://github.com/anthropics/jacobian-lens.git"))
cache = modal.Volume.from_name("hf-cache-nla", create_if_missing=True)

MODEL = "Qwen/Qwen3-30B-A3B"
N_PROMPTS, MAX_LEN, DIM_BATCH = 90, 128, 128


@app.function(image=image, gpu="H200", timeout=120*60, volumes={"/cache": cache},
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN","")})])
def run():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from datasets import load_dataset
    os.environ["HF_HOME"]="/cache"; os.environ["HF_HUB_DISABLE_XET"]="1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
    import jlens
    from jlens.fitting import jacobian_for_prompt

    ds=load_dataset("Salesforce/wikitext","wikitext-103-raw-v1",split="train",streaming=True)
    prompts=[]
    for r in ds:
        t=(r["text"] or "").strip()
        if len(t)>300: prompts.append(t[:2000])
        if len(prompts)>=N_PROMPTS: break

    tok=AutoTokenizer.from_pretrained(MODEL)
    hf=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,device_map="cuda").eval()
    model=jlens.from_hf(hf,tok)
    nl=hf.config.num_hidden_layers
    layers=list(range(nl-1))                    # source must be < target (=nl-1), matching
    #                                             Inkling's 'all 65 (0-64), target 65' of 66.
    #                                             mean_rel_change is a MAX over source layers,
    #                                             so a subset would understate it.
    print(f"{MODEL}: {nl} layers, experts={hf.config.num_experts}/"
          f"{hf.config.num_experts_per_tok} active, fitting all layers", flush=True)

    jsum={l: None for l in layers}; n_done=0; trace=[]
    for i,p in enumerate(prompts):
        try:
            J,seq,nv = jacobian_for_prompt(model,p,layers,max_seq_len=MAX_LEN,dim_batch=DIM_BATCH)
        except Exception as e:
            print(f"  skip {i}: {type(e).__name__}: {str(e)[:70]}", flush=True); continue
        if n_done>0:
            mrc=max(((J[l]-jsum[l]/n_done).norm()/((n_done+1)*(jsum[l]/n_done).norm())).item()
                    for l in layers)
        else: mrc=float("nan")
        for l in layers:
            jsum[l]= J[l].clone() if jsum[l] is None else jsum[l]+J[l]
        n_done+=1
        if n_done>1:
            trace.append((n_done,mrc,mrc*(n_done+1)))
            if n_done%10==0 or n_done<5:
                print(f"  n={n_done:3d}  mean_rel_change={mrc:.5f}  dispersion={mrc*(n_done+1):.2f}",
                      flush=True)
    print(f"\n{'n':>5} {'mean_rel_change':>16} {'dispersion':>11}")
    for n,m,disp in trace:
        if n in (25,50,75,90) or n==trace[-1][0]:
            print(f"{n:5d} {m:16.5f} {disp:11.2f}")
    last=[d for n,m,d in trace if n>=50] or [d for n,m,d in trace]
    md = sum(last)/len(last) if last else float("nan")
    print(f"\nQwen3-30B-A3B (6.2% sparse) mean dispersion (n>=50, {len(last)} pts): {md:.2f}", flush=True)
    print("REFERENCE  Qwen3-32B (dense, same family): ~2.1-3.0")
    print("           gpt-oss-20b (12.5% sparse): ~0.9 | Inkling (2.3% sparse): ~5.3")
    print("           OLMo-3-32B (dense): ~1.05 | Gemma-3-27B (dense): ~1.3-2.1")
    return {"model":MODEL,"trace":trace,"mean_dispersion_n50plus":md}


@app.local_entrypoint()
def main():
    r=run.remote()
    print("mean dispersion (n>=50):", round(r["mean_dispersion_n50plus"],3))
