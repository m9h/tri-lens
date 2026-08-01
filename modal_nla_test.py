"""Red-green verification of the NLA pipeline, on Modal.

Anchored to the authors' published worked example (examples/gemma27b_layer41_step6000.txt):
extraction = HF hidden_states[42], metric = fve_nrm (1 - mse_nrm/0.0579), reference fve mean
0.821. GREEN cases must reproduce it; RED cases must degrade, or the suite has no teeth.

  modal run modal_nla_test.py
"""
import os, modal

app = modal.App("nla-redgreen")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("transformers>=4.57,<6", "accelerate", "safetensors", "pyyaml",
                      "huggingface_hub", "sentencepiece", "protobuf"))
cache = modal.Volume.from_name("hf-cache-nla", create_if_missing=True)

TARGET, AV_ID, AR_ID = "google/gemma-3-27b-it", "kitft/nla-gemma3-27b-L41-av", "kitft/nla-gemma3-27b-L41-ar"
REF_PROMPT = "What is the capital of France and what is it known for?"
HS_IDX, VAR_NRM, MIN_POS = 42, 0.0579, 50
REF_FVE, TOL = 0.821, 0.15


@app.function(image=image, gpu="H100", timeout=60*60,
              volumes={"/cache": cache},
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def run():
    import re, torch, yaml
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    os.environ["HF_HOME"] = "/cache"; os.environ["HF_HUB_DISABLE_XET"] = "1"

    cfg = yaml.safe_load(open(hf_hub_download(AV_ID, "nla_meta.yaml")))
    T = cfg["tokens"]; SCALE = float(cfg["extraction"]["injection_scale"])
    MSE_SCALE = float(cfg["extraction"]["mse_scale"])
    fve = lambda m: 1.0 - m / VAR_NRM
    def mse_nrm(p, g):
        p = p / p.norm() * MSE_SCALE; g = g / g.norm() * MSE_SCALE
        return float(((p - g) ** 2).mean())

    # 1. target: chat-formatted reference prompt + the model's own greedy reply
    ttok = AutoTokenizer.from_pretrained(TARGET)
    tgt = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.bfloat16, device_map="cuda").eval()
    chat = ttok.apply_chat_template([{"role": "user", "content": REF_PROMPT}],
                                    tokenize=False, add_generation_prompt=True)
    ids = ttok(chat, add_special_tokens=False, return_tensors="pt").input_ids.to(tgt.device)
    with torch.no_grad():
        full = tgt.generate(ids, max_new_tokens=150, do_sample=False)
        hs = tgt(full, output_hidden_states=True).hidden_states
    H42, H41 = hs[HS_IDX][0].float().cpu(), hs[HS_IDX-1][0].float().cpu()
    n = H42.shape[0]; print(f"seq {n} tokens, {len(hs)} hidden_states", flush=True)
    del tgt; torch.cuda.empty_cache()

    # 2. AV
    atok = AutoTokenizer.from_pretrained(AV_ID)
    av = AutoModelForCausalLM.from_pretrained(AV_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    emb = av.get_input_embeddings(); d = emb.weight.shape[1]
    s = atok.apply_chat_template([{"role":"user","content":cfg["prompt_templates"]["av"].format(
        injection_char=T["injection_char"])}], tokenize=False, add_generation_prompt=True)
    pids = atok(s, add_special_tokens=False)["input_ids"]
    pos = next((i for i,t in enumerate(pids) if t==T["injection_token_id"]
                and pids[i-1]==T["injection_left_neighbor_id"]
                and pids[i+1]==T["injection_right_neighbor_id"]), None)
    G2 = pos is not None and sum(1 for t in pids if t==atok.bos_token_id)==1
    tt = torch.tensor([pids], device=av.device)
    with torch.no_grad():
        ref_lg = av(tt).logits[0,-1].float(); base = emb(tt)
        G1 = (av(inputs_embeds=base).logits[0,-1].float()-ref_lg).abs().max().item() < 1e-2
    print(f"G1 embed-calibration {'PASS' if G1 else 'FAIL'} | G2 slot {'PASS' if G2 else 'FAIL'} (pos={pos})", flush=True)

    # EMPIRICAL: the published reference is reproduced by injecting WITHOUT the sqrt(d) divide,
    # even though forward() does scale ordinary embeddings internally (G1). Reasoning from G1 to
    # "therefore divide" gave fve -0.724 vs the reference 0.821; not dividing gives 0.831. The
    # anchor decides, not the argument.
    def verbalize(v, divide=False):
        vv = v.float(); vv = vv * (SCALE/vv.norm())
        e = base.clone(); e[0,pos] = (vv/(d**0.5) if divide else vv).to(e.dtype).to(e.device)
        with torch.no_grad():
            g = av.generate(inputs_embeds=e, max_new_tokens=110, do_sample=False,
                            attention_mask=torch.ones(e.shape[:2],dtype=torch.long,device=e.device))
        t = atok.decode(g[0], skip_special_tokens=True)
        m = re.search(r"<explanation>\s*(.*?)\s*(</explanation>|$)", t, re.DOTALL)
        return (m.group(1) if m else t).strip()

    IN = list(range(MIN_POS, n))[:8]; OUT = list(range(1,5))
    t_in  = {p: verbalize(H42[p]) for p in IN}
    t_out = {p: verbalize(H42[p]) for p in OUT}
    t_r1  = {p: verbalize(H41[p]) for p in IN[:4]}
    t_r2  = {p: verbalize(H42[p], divide=True) for p in IN[:4]}   # RED: the wrong scaling
    print("in-dist sample:", t_in[IN[0]][:150], flush=True)
    del av; torch.cuda.empty_cache()

    # 3. AR
    rtok = AutoTokenizer.from_pretrained(AR_ID)
    ar = AutoModelForCausalLM.from_pretrained(AR_ID, dtype=torch.bfloat16, device_map="cuda",
                                              output_hidden_states=True).eval()
    Wv = list(load_file(hf_hub_download(AR_ID,"value_head.safetensors")).values())[0].float()
    def recon(txt):
        iid = rtok(cfg["prompt_templates"]["ar"].format(explanation=txt),
                   add_special_tokens=True, return_tensors="pt").input_ids.to(ar.device)
        with torch.no_grad(): o = ar(iid)
        h = o.hidden_states[-1][0,-1].float()
        return (h @ Wv.T.to(h.device)).cpu()
    avg = lambda xs: sum(xs)/len(xs)
    def sc(td, src): return avg([mse_nrm(recon(t), src[p]) for p,t in td.items()])
    m_in, m_out, m_r1, m_r2 = sc(t_in,H42), sc(t_out,H42), sc(t_r1,H42), sc(t_r2,H42)
    ks = list(t_in)
    m_mm = avg([mse_nrm(recon(t_in[ks[i]]), H42[ks[(i+1)%len(ks)]]) for i in range(len(ks))])

    f_in, f_out, f_r1, f_r2, f_mm = map(fve, (m_in,m_out,m_r1,m_r2,m_mm))
    G4 = abs(f_in - REF_FVE) < TOL
    teeth = all(x < f_in for x in (f_out, f_r1, f_r2, f_mm))
    print(f"\n{'case':32s} {'mse_nrm':>9} {'fve_nrm':>9}")
    print(f"{'REFERENCE (published)':32s} {0.010:9.3f} {REF_FVE:9.3f}")
    print(f"{'GREEN in-dist (pos>=50)':32s} {m_in:9.3f} {f_in:9.3f}")
    print(f"{'RED  out-of-dist (pos<5)':32s} {m_out:9.3f} {f_out:9.3f}")
    print(f"{'RED  wrong layer hs[41]':32s} {m_r1:9.3f} {f_r1:9.3f}")
    print(f"{'RED  WITH sqrt(d) divide':32s} {m_r2:9.3f} {f_r2:9.3f}")
    print(f"{'RED  mismatched activation':32s} {m_mm:9.3f} {f_mm:9.3f}")
    print(f"\nG1 {'PASS' if G1 else 'FAIL'} | G2 {'PASS' if G2 else 'FAIL'} | "
          f"G4 vs reference {'PASS' if G4 else 'FAIL'} | RED cases degrade "
          f"{'PASS' if teeth else 'FAIL - no teeth'}")
    print(f"SUITE: {'GREEN' if (G1 and G2 and G4 and teeth) else 'NOT VERIFIED'}")
    return {"fve_in":f_in,"fve_out":f_out,"fve_r1":f_r1,"fve_r2":f_r2,"fve_mm":f_mm,
            "G1":G1,"G2":G2,"G4":G4,"teeth":teeth}


@app.local_entrypoint()
def main():
    print(run.remote())
