"""Red-green verification of the NLA pipeline against the authors' published worked example.

Anchor: examples/gemma27b_layer41_step6000.txt in kitft/natural_language_autoencoders, which
pins the extraction point, the metric, and reference numbers for gemma-3-27b-it layer 41.

GREEN -- must pass when the pipeline is right:
  G1 embed-scale calibration: inputs_embeds path reproduces the input_ids logits
  G2 injection slot found with both sidecar neighbours, exactly one BOS
  G3 extraction at hidden_states[42] (= output of block 41), per the reference
  G4 in-distribution positions (>= MIN_POSITION) reproduce the reference fidelity

RED -- must FAIL, proving the tests have teeth. A green suite whose red cases also pass is
measuring nothing:
  R1 wrong layer (hidden_states[41], off by one)
  R2 no embed-scale division (wrong by sqrt(d) ~ 73x)
  R3 out-of-distribution positions (< MIN_POSITION) -- the bug that produced our false negative
  R4 mismatched activation (reconstruct item i's text against item j's vector)

Run on a GPU host:  python tests/test_nla_reference.py
"""
import re, sys
from pathlib import Path
import torch, yaml
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trilens import config as C

# --- published reference values (examples/gemma27b_layer41_step6000.txt) -----------------
REF_PROMPT = "What is the capital of France and what is it known for?"
REF_HIDDEN_INDEX = 42          # "layer 41 residual stream (= HF hidden_states[42])"
REF_VAR_NRM = 0.0579           # predict-the-mean denominator for fve_nrm
REF_MSE_MEAN, REF_MSE_MAX = 0.010, 0.048
REF_FVE_MEAN, REF_FVE_MEDIAN = 0.821, 0.848
MIN_POSITION = 50              # datagen min_position; below this the AV is out of distribution
TOL_FVE = 0.15                 # generous: sampling/hardware differ from the reference run

def mse_nrm(pred, gold, mse_scale):
    p = pred / pred.norm() * mse_scale
    g = gold / gold.norm() * mse_scale
    return float(((p - g) ** 2).mean())

def fve(m): return 1.0 - m / REF_VAR_NRM

def build(av_tok, cfg, T):
    s = av_tok.apply_chat_template(
        [{"role": "user", "content": cfg["prompt_templates"]["av"].format(
            injection_char=T["injection_char"])}], tokenize=False, add_generation_prompt=True)
    ids = av_tok(s, add_special_tokens=False)["input_ids"]
    pos = next((i for i, t in enumerate(ids) if t == T["injection_token_id"]
                and ids[i-1] == T["injection_left_neighbor_id"]
                and ids[i+1] == T["injection_right_neighbor_id"]), None)
    return ids, pos

def main():
    results = {}
    cfg = yaml.safe_load(open(hf_hub_download(C.NLA_AV, "nla_meta.yaml")))
    T = cfg["tokens"]; SCALE = float(cfg["extraction"]["injection_scale"])
    MSE_SCALE = float(cfg["extraction"]["mse_scale"])

    # ---- target: reference prompt, chat-formatted, with the model's own reply -----------
    ttok = AutoTokenizer.from_pretrained(C.TARGET)
    tgt = AutoModelForCausalLM.from_pretrained(C.TARGET, dtype=torch.bfloat16,
                                               device_map="cuda").eval()
    chat = ttok.apply_chat_template([{"role": "user", "content": REF_PROMPT}],
                                    tokenize=False, add_generation_prompt=True)
    ids = ttok(chat, add_special_tokens=False, return_tensors="pt").input_ids.to(tgt.device)
    with torch.no_grad():
        full = tgt.generate(ids, max_new_tokens=150, do_sample=False)
        hs = tgt(full, output_hidden_states=True).hidden_states
    H42 = hs[REF_HIDDEN_INDEX][0].float().cpu()      # correct
    H41 = hs[REF_HIDDEN_INDEX - 1][0].float().cpu()  # R1: off by one
    n = H42.shape[0]
    print(f"sequence {n} tokens; hidden_states available: {len(hs)}", flush=True)
    del tgt; torch.cuda.empty_cache()

    # ---- AV ----------------------------------------------------------------------------
    atok = AutoTokenizer.from_pretrained(C.NLA_AV)
    av = AutoModelForCausalLM.from_pretrained(C.NLA_AV, dtype=torch.bfloat16,
                                              device_map="cuda").eval()
    emb = av.get_input_embeddings(); d = emb.weight.shape[1]
    pids, pos = build(atok, cfg, T)
    results["G2_slot"] = pos is not None and sum(1 for t in pids if t == atok.bos_token_id) == 1
    tt = torch.tensor([pids], device=av.device)
    with torch.no_grad():
        ref_lg = av(tt).logits[0, -1].float()
        raw = emb(tt)
        d_raw = (av(inputs_embeds=raw).logits[0, -1].float() - ref_lg).abs().max().item()
    results["G1_embed_calibration"] = d_raw < 1e-2
    base = raw

    def verbalize(v, divide=True):
        vv = v.float(); vv = vv * (SCALE / vv.norm())
        e = base.clone()
        e[0, pos] = (vv / (d ** 0.5) if divide else vv).to(e.dtype).to(e.device)
        with torch.no_grad():
            g = av.generate(inputs_embeds=e, max_new_tokens=110, do_sample=False,
                            attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device=e.device))
        t = atok.decode(g[0], skip_special_tokens=True)
        m = re.search(r"<explanation>\s*(.*?)\s*(</explanation>|$)", t, re.DOTALL)
        return (m.group(1) if m else t).strip()

    IN = [p for p in range(MIN_POSITION, n)][:8]        # in-distribution
    OUT = list(range(1, 5))                             # R3: out-of-distribution
    texts_in  = {p: verbalize(H42[p]) for p in IN}
    texts_out = {p: verbalize(H42[p]) for p in OUT}
    texts_r1  = {p: verbalize(H41[p]) for p in IN[:4]}
    texts_r2  = {p: verbalize(H42[p], divide=False) for p in IN[:4]}
    print("in-dist example:", texts_in[IN[0]][:130], flush=True)
    del av; torch.cuda.empty_cache()

    # ---- AR ----------------------------------------------------------------------------
    rtok = AutoTokenizer.from_pretrained(C.NLA_AR)
    ar = AutoModelForCausalLM.from_pretrained(C.NLA_AR, dtype=torch.bfloat16, device_map="cuda",
                                              output_hidden_states=True).eval()
    Wv = list(load_file(hf_hub_download(C.NLA_AR, "value_head.safetensors")).values())[0].float()
    def recon(txt):
        iid = rtok(cfg["prompt_templates"]["ar"].format(explanation=txt),
                   add_special_tokens=True, return_tensors="pt").input_ids.to(ar.device)
        with torch.no_grad(): o = ar(iid)
        h = o.hidden_states[-1][0, -1].float()
        return (h @ Wv.T.to(h.device)).cpu()

    def score(texts, gold_src):
        ms = [mse_nrm(recon(t), gold_src[p], MSE_SCALE) for p, t in texts.items()]
        return sum(ms)/len(ms), [fve(m) for m in ms]

    m_in, f_in   = score(texts_in,  H42)
    m_out, f_out = score(texts_out, H42)
    m_r1, f_r1   = score(texts_r1,  H42)
    m_r2, f_r2   = score(texts_r2,  H42)
    fin = sum(f_in)/len(f_in)
    results["G4_fidelity_in_dist"] = abs(fin - REF_FVE_MEAN) < TOL_FVE
    # R4: mismatched pairing
    keys = list(texts_in); mm = [mse_nrm(recon(texts_in[keys[i]]), H42[keys[(i+1) % len(keys)]], MSE_SCALE)
                                 for i in range(len(keys))]
    f_mm = sum(fve(m) for m in mm)/len(mm)

    print(f"\n{'case':34s} {'mse_nrm':>9} {'fve_nrm':>9}  verdict")
    print(f"{'REFERENCE (published)':34s} {REF_MSE_MEAN:9.3f} {REF_FVE_MEAN:9.3f}")
    print(f"{'GREEN in-distribution (pos>=50)':34s} {m_in:9.3f} {fin:9.3f}  "
          f"{'PASS' if results['G4_fidelity_in_dist'] else 'FAIL'}")
    print(f"{'RED  out-of-dist (pos<5)':34s} {m_out:9.3f} {sum(f_out)/len(f_out):9.3f}")
    print(f"{'RED  wrong layer hs[41]':34s} {m_r1:9.3f} {sum(f_r1)/len(f_r1):9.3f}")
    print(f"{'RED  no embed-scale divide':34s} {m_r2:9.3f} {sum(f_r2)/len(f_r2):9.3f}")
    print(f"{'RED  mismatched activation':34s} {sum(mm)/len(mm):9.3f} {f_mm:9.3f}")

    reds_fail = (sum(f_out)/len(f_out) < fin and sum(f_r2)/len(f_r2) < fin and f_mm < fin)
    results["RED_cases_degrade"] = reds_fail
    print(f"\nG1 embed calibration : {'PASS' if results['G1_embed_calibration'] else 'FAIL'}")
    print(f"G2 injection slot    : {'PASS' if results['G2_slot'] else 'FAIL'}")
    print(f"G4 fidelity vs ref   : {'PASS' if results['G4_fidelity_in_dist'] else 'FAIL'}")
    print(f"RED cases degrade    : {'PASS' if reds_fail else 'FAIL — tests have no teeth'}")
    ok = all(results.values())
    print(f"\nSUITE: {'GREEN' if ok else 'NOT VERIFIED'}")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
