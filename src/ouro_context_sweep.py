"""
Context-length sweep of the ByteDance/Ouro-1.4B probe.
Paired nested design on 4-way AG News (abstract labels A/B/C/D, 200 episodes):
  n_ctx in {12, 24, 48} (3, 6, 12 shots per class), ctx12 subset ctx24 subset ctx48 within every episode,
  flip in {0%, 25%} (exactly 3, 6, 12 flipped context labels; flipped sets are nested as well),
  T in {2, 4, 6, 8, 12, 16}.
Measures per (n_ctx, flip, T): accuracy and paired difference versus T=4, candidate probability mass, entropy,
lm_head hidden norm ||h_T||, exact one-step relative hidden drift at T=4, 8, 16 (forward-pre-hook on lm_head),
and desaturated J_logit (40 episodes x 4 single-label flips).
Model loading, the Ouro step setting, the hook and J_logit follow ouro_probe.py.
"""
import json
import os
import random
import time
import numpy as np
import torch

SEED = 42
N_EPISODES = 200
N_J_EPISODES = 40
N_DRIFT_PROMPTS = 40
MAX_CHARS = 140
LETTERS = ["A", "B", "C", "D"]
T_LIST = [2, 4, 6, 8, 12, 16]
DRIFT_T = (4, 8, 16)
N_CTX_LIST = [12, 24, 48]
PER_CLASS = {12: 3, 24: 6, 48: 12}
N_FLIP = {12: 3, 24: 6, 48: 12}  # 25% of n_ctx
FLIPS = ["flip0", "flip25"]
MODEL_NAME = "ByteDance/Ouro-1.4B"
OUT_DIR = os.environ.get("RESULTS_DIR", "results")
OUT_PATH = os.path.join(OUT_DIR, "ouro_context_sweep.json")


def load_ag_news():
    from datasets import load_dataset
    return load_dataset("fancyzhx/ag_news")


def clean_text(s):
    s = " ".join(s.replace("\n", " ").split())
    return s[:MAX_CHARS].rstrip()


def build_episodes(ds):
    """Each episode holds 12 items per class (rank r = 0..11) in one shuffled order.
    ctx_n keeps the items with rank < n/4 in that same order, so ctx12 subset ctx24 subset ctx48.
    Flip uids are nested: 3 among rank 0-2, 3 more among rank 3-5, 6 more among rank 6-11."""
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
        items = []  # (text, label, rank, uid)
        uid = 0
        for c in range(4):
            for r, (t, lab) in enumerate(rng.sample(tr_by[c], 12)):
                items.append((t, lab, r, uid))
                uid += 1
        rng.shuffle(items)
        perm = [0, 1, 2, 3]
        rng.shuffle(perm)
        by_rank = lambda lo, hi: [it[3] for it in items if lo <= it[2] < hi]
        f12 = rng.sample(by_rank(0, 3), 3)
        f24 = f12 + rng.sample(by_rank(3, 6), 3)
        f48 = f24 + rng.sample(by_rank(6, 12), 6)
        flip_uids = {12: set(f12), 24: set(f24), 48: set(f48)}
        ctx, flip_idx = {}, {}
        for n in N_CTX_LIST:
            ctx[n] = [(t, lab) for (t, lab, r, u) in items if r < PER_CLASS[n]]
            flip_idx[n] = sorted(i for i, (t, lab, r, u) in enumerate([it for it in items if it[2] < PER_CLASS[n]])
                                 if u in flip_uids[n])
            assert len(ctx[n]) == n and len(flip_idx[n]) == N_FLIP[n]
        eps.append({"q": qtext, "qlab": qlab, "perm": perm, "ctx": ctx, "flip_idx": flip_idx})

    # Nesting sanity: ctx12 texts subset ctx24 texts subset ctx48 texts for every episode.
    for ep in eps:
        s12 = {t for t, _ in ep["ctx"][12]}
        s24 = {t for t, _ in ep["ctx"][24]}
        s48 = {t for t, _ in ep["ctx"][48]}
        assert s12 <= s24 <= s48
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
            self.batch_size = 4 if diff < 0.05 else 1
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
            all_zc.append(zc.cpu())
            all_p4.append(p4.cpu())
            all_mass.append(mass.cpu())
            all_h.append(h.cpu())
            all_hnorm.append(h.norm(dim=-1).cpu())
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


def entropy(p4):
    return -(p4 * p4.clamp(min=1e-12).log()).sum(dim=-1)


def main():
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ds = load_ag_news()
    eps = build_episodes(ds)
    print(f"[data] {len(eps)} paired nested episodes on 4-way AG News, n_ctx={N_CTX_LIST}", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).cuda().eval()
    cand = label_token_ids(tok)
    print(f"[model] loaded {MODEL_NAME}, cand_ids={cand}", flush=True)

    # Longest prompt must fit in context.
    longest = max(len(tok(build_prompt(ep, 48, set())).input_ids) for ep in eps)
    max_pos = getattr(model.config, "max_position_embeddings", None)
    print(f"[data] longest n=48 prompt = {longest} tokens (model max_position_embeddings={max_pos})", flush=True)
    if max_pos is not None:
        assert longest < max_pos, "n=48 prompt exceeds context window"

    runner = OuroRunner(model, tok, cand)
    runner.calibrate_batch([build_prompt(eps[0], 48, set()), build_prompt(eps[1], 48, set())])

    results = {
        "config": {
            "model": MODEL_NAME, "dataset": "fancyzhx/ag_news (4-way, abstract A/B/C/D)",
            "seed": SEED, "n_episodes": N_EPISODES, "n_j_episodes": N_J_EPISODES, "max_chars": MAX_CHARS,
            "n_ctx_list": N_CTX_LIST, "n_flip": {str(k): v for k, v in N_FLIP.items()},
            "T_list": T_LIST, "drift_T": list(DRIFT_T), "batch_size": runner.batch_size,
            "nested_contexts": True, "paired_baseline_T": 4,
        },
        "per_n": {},
    }

    golds = torch.tensor([ep["perm"][ep["qlab"]] for ep in eps])

    for n_ctx in N_CTX_LIST:
        j_pos = [k * n_ctx // 4 for k in range(4)]
        prompts = {
            "flip0": [build_prompt(ep, n_ctx, set()) for ep in eps],
            "flip25": [build_prompt(ep, n_ctx, set(ep["flip_idx"][n_ctx])) for ep in eps],
        }
        pert = {"flip0": [], "flip25": []}
        for k in range(N_J_EPISODES):
            ep = eps[k]
            f_noisy = set(ep["flip_idx"][n_ctx])
            for pos in j_pos:
                pert["flip0"].append(build_prompt(ep, n_ctx, {pos}))
                pert["flip25"].append(build_prompt(ep, n_ctx, f_noisy ^ {pos}))

        results["per_n"][str(n_ctx)] = {fl: {} for fl in FLIPS}
        correct_T4 = {}
        # T=4 is the paired baseline: run it first so every other T can be diffed against it.
        for T in [4] + [t for t in T_LIST if t != 4]:
            t1 = time.time()
            set_ouro_steps(model, T)
            line = f"[n={n_ctx:2d} T={T:2d}]"
            for fl in FLIPS:
                zc, p4, mass, h, hn, maxtok = runner.forward_batch(prompts[fl])
                correct = (p4.argmax(dim=-1) == golds).float()
                if T == 4:
                    correct_T4[fl] = correct
                diff = correct - correct_T4[fl]
                diff_se = float(diff.std(unbiased=True).item() / np.sqrt(len(diff)))

                pzc, _, _, _, _, _ = runner.forward_batch(pert[fl])
                base_zc = zc[:N_J_EPISODES].repeat_interleave(len(j_pos), dim=0)
                J_logit = float(((pzc - base_zc) ** 2).sum(dim=-1).mean().item())

                step_drift = None
                if T in DRIFT_T:
                    set_ouro_steps(model, T - 1)
                    _, _, _, h_prev, _, _ = runner.forward_batch(prompts[fl][:N_DRIFT_PROMPTS])
                    set_ouro_steps(model, T)
                    d = (h[:N_DRIFT_PROMPTS] - h_prev).norm(dim=-1) / h_prev.norm(dim=-1).clamp(min=1e-8)
                    step_drift = float(d.mean().item())

                entry = {
                    "acc": float(correct.mean().item()),
                    "acc_diff_vs_T4": float(diff.mean().item()),
                    "acc_diff_vs_T4_se": diff_se,
                    "cand_prob_mass": float(mass.mean().item()),
                    "entropy": float(entropy(p4).mean().item()),
                    "hnorm": float(hn.mean().item()),
                    "step_drift_1step": step_drift,
                    "J_logit": J_logit,
                    "max_prompt_tokens": maxtok,
                }
                results["per_n"][str(n_ctx)][fl][str(T)] = entry
                dr = "  nan" if step_drift is None else f"{step_drift:.3f}"
                line += (f" | {fl} acc={entry['acc']:.3f} d={entry['acc_diff_vs_T4']:+.3f} "
                         f"mass={entry['cand_prob_mass']:.3f} ent={entry['entropy']:.3f} "
                         f"hn={entry['hnorm']:.1f} drift={dr} J={J_logit:.3f}")
            print(line + f" ({time.time() - t1:.0f}s)", flush=True)
            atomic_save(results)

    print(f"ALL DONE in {time.time() - t0:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
