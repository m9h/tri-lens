"""Does the averaged-Jacobian (J-lens) premise survive MoE sparsity?

The J-lens assumes ONE averaged Jacobian approximates the model. In a sparse MoE the effective
linear map changes per token with routing, so the average may not be representative. That is
the go/no-go for ever fitting a lens on Kimi-K3 (16 of 896 experts active).

Test on a model we can afford: OLMoE-1B-7B (sparse MoE) vs a DENSE OLMo of similar active size,
identical protocol. The decisive metric is not identity_distance but DISPERSION -- how mutually
similar the per-prompt Jacobians are. Low dispersion in the MoE = the average means less.

  modal run modal_moe_jlens.py
"""
import os, modal

app = modal.App("moe-jlens-feasibility")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")   # debian_slim has no git; the jlens install needs it
         .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("transformers>=4.57,<6", "accelerate", "safetensors", "datasets",
                      "huggingface_hub", "sentencepiece", "protobuf")
         .pip_install("git+https://github.com/anthropics/jacobian-lens.git"))
cache = modal.Volume.from_name("hf-cache-nla", create_if_missing=True)

MODELS = [("allenai/OLMoE-1B-7B-0924", "MoE  (1B active / 7B total)"),
          ("allenai/OLMo-2-0425-1B",   "dense (1B)")]
N_PROMPTS, MAX_LEN = 24, 128


@app.function(image=image, gpu="H100", timeout=90*60, volumes={"/cache": cache},
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN","")})])
def run():
    import torch, statistics as st
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from datasets import load_dataset
    os.environ["HF_HOME"]="/cache"; os.environ["HF_HUB_DISABLE_XET"]="1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"

    import jlens
    from jlens.fitting import jacobian_for_prompt
    print("jlens imported OK", flush=True)

    ds = load_dataset("Salesforce/wikitext","wikitext-103-raw-v1",split="train",streaming=True)
    texts=[]
    for r in ds:
        t=(r["text"] or "").strip()
        if len(t) > 300: texts.append(t[:2000])
        if len(texts) >= N_PROMPTS: break
    print(f"{len(texts)} wikitext prompts", flush=True)

    out={}
    for mid, desc in MODELS:
        try:
            tok = AutoTokenizer.from_pretrained(mid)
            hf = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16,
                                                      device_map="cuda").eval()
            model = jlens.from_hf(hf, tok)
            nl = hf.config.num_hidden_layers
            layers = [nl//4, nl//2, (3*nl)//4]
            print(f"\n=== {mid} [{desc}] layers={nl} probing {layers} ===", flush=True)
            per_prompt = {l: [] for l in layers}
            for i,t in enumerate(texts):
                try:
                    j, seq, nv = jacobian_for_prompt(model, t, source_layers=layers,
                                                    max_seq_len=MAX_LEN, dim_batch=128)
                except TypeError:
                    j, seq, nv = jacobian_for_prompt(model, t, layers, max_seq_len=MAX_LEN)
                for l in layers:
                    per_prompt[l].append(j[l].detach().float().cpu())
                if i % 8 == 0: print(f"  prompt {i+1}/{len(texts)}", flush=True)
            res={}
            for l in layers:
                P = torch.stack(per_prompt[l])                       # [N, d, d]
                N,d,_ = P.shape
                F = P.reshape(N,-1)
                Fn = F / F.norm(dim=1, keepdim=True)
                C = Fn @ Fn.T
                off = C[~torch.eye(N,dtype=bool)]
                Jbar = P.mean(0)
                fb = Jbar.reshape(-1); fb = fb/fb.norm()
                rep = (Fn @ fb)                                     # cos(J_bar, J_p)
                I = torch.eye(d)
                idd = float((Jbar-I).norm()/I.norm())
                res[l] = {"pairwise_cos_mean": float(off.mean()),
                          "pairwise_cos_min": float(off.min()),
                          "cos_to_mean": float(rep.mean()),
                          "identity_distance": idd, "d_model": d}
                print(f"  layer {l}: pairwise cos {off.mean():.3f} (min {off.min():.3f}) | "
                      f"cos(J_bar,J_p) {rep.mean():.3f} | identity_distance {idd:.3f}", flush=True)
            out[mid]={"desc":desc,"layers":res}
            del hf, model, per_prompt; torch.cuda.empty_cache()
        except Exception as e:
            print(f"  {mid} FAILED: {type(e).__name__}: {e}", flush=True)
            out[mid]={"error":f"{type(e).__name__}: {e}"}

    print("\n=== VERDICT ===")
    for mid,v in out.items():
        if "layers" not in v: continue
        c=[r["cos_to_mean"] for r in v["layers"].values()]
        print(f"  {v['desc']:26s} mean cos(J_bar, J_prompt) = {st.mean(c):.3f}")
    print("If the MoE's per-prompt Jacobians are much less mutually similar than the dense")
    print("model's, the averaged-Jacobian premise weakens with sparsity -- and K3 (16/896) is")
    print("far sparser than OLMoE, so the method would not be expected to transfer.")
    return out


@app.local_entrypoint()
def main():
    import json; print(json.dumps(run.remote(), indent=1))
