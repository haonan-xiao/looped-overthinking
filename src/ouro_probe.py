"""
Controlled within-model probe of the open-weight looped LLM ByteDance/Ouro-1.4B.
2x2 paired design: n_ctx in {8, 24} x flip in {0%, 25%} on 4-way AG News (abstract labels A/B/C/D, 200 episodes).
Measures accuracy (and paired difference), candidate probability mass, entropy, desaturated J_logit, J_prob,
lm_head hidden norm ||h_T||, and the exact one-step hidden drift at T=4, 8, 16 via a forward-pre-hook.
"""
import json
import math
import os
import random
import time
import numpy as np
import torch

SEED = 42
N_EPISODES = 200
N_J_EPISODES = 40
MAX_CHARS = 180
LETTERS = ["A", "B", "C", "D"]
T_LIST = [2, 4, 6, 8, 12, 16]
N_CTX_LIST = [8, 24]
MODEL_NAME = "ByteDance/Ouro-1.4B"
OUT_DIR = os.environ.get("RESULTS_DIR", "results")
OUT_PATH = os.path.join(OUT_DIR, "ouro_probe.json")


def load_ag_news():
    from datasets import load_dataset
    return load_dataset("fancyzhx/ag_news")


def clean_text(s):
    s = " ".join(s.replace("\n", " ").split())
    return s[:MAX_CHARS].rstrip()


def build_episodes(ds):
    rng = random.Random(SEED)
    tr_by = {c: [] for c in range(4)}
    te_by = {c: [] for c in range(4)}
    for x in ds["train"]:
        t = clean_text(x["text"])
        if len(t) >= 30:
            tr_by[int(x["label"])].append((t, int(x["label"])))
    for x in ds["test"]:
        t = clean_text(x["text"])
        if len(t) >= 30:
            te_by[int(x["label"])].append((t, int(x["label"])))

    q_pool = []
    for c in range(4):
        q_pool += rng.sample(te_by[c], N_EPISODES // 4)
    rng.shuffle(q_pool)

    eps = []
    for qtext, qlab in q_pool:
        # Build 6 per class = 24; first 2 per class = 8
        per_cls = {c: rng.sample(tr_by[c], 6) for c in range(4)}
        ctx8 = [item for c in range(4) for item in per_cls[c][:2]]
        ctx24 = [item for c in range(4) for item in per_cls[c]]
        rng.shuffle(ctx8)
        rng.shuffle(ctx24)
        perm = [0, 1, 2, 3]
        rng.shuffle(perm)
        flip8 = sorted(rng.sample(range(8), 2))      # 25% of 8
        flip24 = sorted(rng.sample(range(24), 6))    # 25% of 24
        eps.append({
            "q": qtext, "qlab": qlab, "perm": perm,
            "ctx": {8: ctx8, 24: ctx24},
            "flip_idx": {8: flip8, 24: flip24},
        })
    return eps


def build_prompt(ep, n_ctx, flipped_set):
    parts = []
    for i, (t, c) in enumerate(ep["ctx"][n_ctx]):
        shown = ((c + 1) % 4) if i in flipped_set else c
        parts.append(f"Text: {t}\nLabel: {LETTERS[ep['perm'][shown]]}\n\n")
    parts.append(f"Text: {ep['q']}\nLabel:")
    return "".join(parts)


def label_token_ids(tok):
    ids = []
    pre = tok("Label:", add_special_tokens=False).input_ids
    for L in LETTERS:
        full = tok(f"Label: {L}", add_special_tokens=False).input_ids
        assert full[:len(pre)] == pre and len(full) == len(pre) + 1, f"label {L} not single token: {full} vs {pre}"
        ids.append(full[-1])
    return ids


def set_ouro_steps(model, T):
    n = 0
    cfgs = {id(model.config): model.config}
    for m in model.modules():
        if hasattr(m, "total_ut_steps"):
            m.total_ut_steps = T
            n += 1
        cfg = getattr(m, "config", None)
        if cfg is not None:
            cfgs[id(cfg)] = cfg
    for cfg in cfgs.values():
        if hasattr(cfg, "total_ut_steps"):
            cfg.total_ut_steps = T
            n += 1
        if hasattr(cfg, "early_exit_threshold"):
            cfg.early_exit_threshold = 1.0
    for m in model.modules():
        if hasattr(m, "early_exit_threshold"):
            m.early_exit_threshold = 1.0
    assert n > 0, "no total_ut_steps found"
    return n


class OuroRunner:
    def __init__(self, model, tok, cand_ids):
        self.model = model
        self.tok = tok
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.cand = torch.tensor(cand_ids, device="cuda")
        self._last_h = None
        self._hook = model.lm_head.register_forward_pre_hook(self._capture_h)
        self.batch_size = 1

    def _capture_h(self, module, inputs):
        # inputs[0]: (B, L, D)
        self._last_h = inputs[0][:, -1, :].detach().float()

    def calibrate_batch(self, sample_prompts):
        set_ouro_steps(self.model, 4)
        z1 = self.forward_batch([sample_prompts[0]])[0][0]
        z2 = self.forward_batch([sample_prompts[1]])[0][0]
        try:
            zb = self.forward_batch(sample_prompts[:2], force_bs=2)[0]
            diff = max((zb[0] - z1).abs().max().item(), (zb[1] - z2).abs().max().item())
            print(f"[calib] left-pad batch max logit diff = {diff:.5f}", flush=True)
            if diff < 0.05:
                self.batch_size = 4
            else:
                self.batch_size = 1
        except Exception as e:
            print(f"[calib] batching failed ({e}); using batch_size=1", flush=True)
            self.batch_size = 1
        print(f"[calib] selected batch_size = {self.batch_size}", flush=True)

    @torch.no_grad()
    def forward_batch(self, prompts, force_bs=None):
        bs = force_bs or self.batch_size
        all_zc, all_p4, all_mass, all_h, all_hnorm = [], [], [], [], []
        max_tok = 0
        for i in range(0, len(prompts), bs):
            chunk = prompts[i:i + bs]
            enc = self.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=True)
            ids = enc["input_ids"].cuda()
            mask = enc["attention_mask"].cuda()
            max_tok = max(max_tok, ids.shape[1])
            self._last_h = None
            out = self.model(input_ids=ids, attention_mask=mask, use_cache=False)
            logits = out.logits[:, -1, :].float()  # (b, V)
            probs = torch.softmax(logits, dim=-1)
            mass = probs[:, self.cand].sum(dim=-1)
            cl = logits[:, self.cand]              # (b, 4)
            zc = cl - cl.mean(dim=-1, keepdim=True)
            p4 = torch.softmax(cl, dim=-1)
            h = self._last_h                       # (b, D)
            hn = h.norm(dim=-1)
            all_zc.append(zc.cpu())
            all_p4.append(p4.cpu())
            all_mass.append(mass.cpu())
            all_h.append(h.cpu())
            all_hnorm.append(hn.cpu())
        return (
            torch.cat(all_zc, dim=0),
            torch.cat(all_p4, dim=0),
            torch.cat(all_mass, dim=0),
            torch.cat(all_h, dim=0),
            torch.cat(all_hnorm, dim=0),
            max_tok,
        )


def atomic_save(obj):
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w", newline="\n") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, OUT_PATH)


def main():
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ds = load_ag_news()
    eps = build_episodes(ds)
    print(f"[data] {len(eps)} paired episodes on 4-way AG News", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).cuda().eval()
    cand = label_token_ids(tok)
    print(f"[model] loaded {MODEL_NAME}, cand_ids={cand}", flush=True)

    runner = OuroRunner(model, tok, cand)
    runner.calibrate_batch([build_prompt(eps[0], 8, set()), build_prompt(eps[1], 8, set())])

    results = {
        "config": {
            "model": MODEL_NAME, "dataset": "fancyzhx/ag_news (4-way, abstract A/B/C/D)",
            "seed": SEED, "n_episodes": N_EPISODES, "n_j_episodes": N_J_EPISODES,
            "n_ctx_list": N_CTX_LIST, "T_list": T_LIST, "batch_size": runner.batch_size,
        },
        "per_n": {},
    }

    for n_ctx in N_CTX_LIST:
        j_pos = [0, 2, 4, 6] if n_ctx == 8 else [0, 6, 12, 18]
        prompts_clean = [build_prompt(ep, n_ctx, set()) for ep in eps]
        prompts_noisy = [build_prompt(ep, n_ctx, set(ep["flip_idx"][n_ctx])) for ep in eps]
        golds = torch.tensor([ep["perm"][ep["qlab"]] for ep in eps])

        # Precompute perturbed prompts for J_logit / J_prob
        pert_clean, pert_noisy = [], []
        for k in range(N_J_EPISODES):
            ep = eps[k]
            f_noisy = set(ep["flip_idx"][n_ctx])
            for pos in j_pos:
                pert_clean.append(build_prompt(ep, n_ctx, {pos}))
                pert_noisy.append(build_prompt(ep, n_ctx, f_noisy ^ {pos}))

        results["per_n"][str(n_ctx)] = {}
        for T in T_LIST:
            t1 = time.time()
            set_ouro_steps(model, T)
            zc_c, p4_c, mass_c, h_c, hn_c, maxtok = runner.forward_batch(prompts_clean)
            zc_n, p4_n, mass_n, h_n, hn_n, _ = runner.forward_batch(prompts_noisy)

            acc_c = float((p4_c.argmax(dim=-1) == golds).float().mean().item())
            acc_n = float((p4_n.argmax(dim=-1) == golds).float().mean().item())
            ent_c = float((-(p4_c * p4_c.clamp(min=1e-12).log()).sum(dim=-1)).mean().item())
            ent_n = float((-(p4_n * p4_n.clamp(min=1e-12).log()).sum(dim=-1)).mean().item())

            # Perturbations for J_logit and J_prob
            pzc_c, pp4_c, _, _, _, _ = runner.forward_batch(pert_clean)
            pzc_n, pp4_n, _, _, _, _ = runner.forward_batch(pert_noisy)
            base_zc_c = zc_c[:N_J_EPISODES].repeat_interleave(len(j_pos), dim=0)
            base_p4_c = p4_c[:N_J_EPISODES].repeat_interleave(len(j_pos), dim=0)
            base_zc_n = zc_n[:N_J_EPISODES].repeat_interleave(len(j_pos), dim=0)
            base_p4_n = p4_n[:N_J_EPISODES].repeat_interleave(len(j_pos), dim=0)

            J_logit_c = float(((pzc_c - base_zc_c) ** 2).sum(dim=-1).mean().item())
            J_prob_c = float(((pp4_c - base_p4_c) ** 2).sum(dim=-1).mean().item())
            J_logit_n = float(((pzc_n - base_zc_n) ** 2).sum(dim=-1).mean().item())
            J_prob_n = float(((pp4_n - base_p4_n) ** 2).sum(dim=-1).mean().item())

            # Exact 1-step hidden drift (T-1 -> T) on first 40 noisy prompts for T in {4, 8, 16}
            step_drift = float("nan")
            if T in (4, 8, 16):
                set_ouro_steps(model, T - 1)
                _, _, _, h_prev, _, _ = runner.forward_batch(prompts_noisy[:40])
                diff = (h_n[:40] - h_prev).norm(dim=-1)
                denom = h_prev.norm(dim=-1).clamp(min=1e-8)
                step_drift = float((diff / denom).mean().item())

            entry = {
                "acc_clean": acc_c, "acc_noisy": acc_n,
                "mass_clean": float(mass_c.mean().item()), "mass_noisy": float(mass_n.mean().item()),
                "entropy_clean": ent_c, "entropy_noisy": ent_n,
                "J_logit_clean": J_logit_c, "J_logit_noisy": J_logit_n,
                "J_prob_clean": J_prob_c, "J_prob_noisy": J_prob_n,
                "hnorm_clean": float(hn_c.mean().item()), "hnorm_noisy": float(hn_n.mean().item()),
                "step_drift_1step": step_drift, "max_prompt_tokens": maxtok,
            }
            results["per_n"][str(n_ctx)][str(T)] = entry
            print(
                f"[n={n_ctx:2d} T={T:2d}] acc(c/n)={acc_c:.3f}/{acc_n:.3f} mass={entry['mass_noisy']:.3f} "
                f"ent={ent_n:.3f} hnorm={entry['hnorm_noisy']:.1f} drift={step_drift:.3f} "
                f"Jlog(c/n)={J_logit_c:.3f}/{J_logit_n:.3f} Jprob(c/n)={J_prob_c:.4f}/{J_prob_n:.4f} "
                f"({time.time()-t1:.0f}s)",
                flush=True,
            )
            atomic_save(results)

    print(f"ALL DONE in {time.time()-t0:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
