"""
Per-prompt adaptive stopping rules versus Label-Sensitivity stopping on real-feature looped ICL.

Reuses the data loading, model (LoopedICLClassifier), sampler and training recipe of icl_classification.py:
  CIFAR-100 (ResNet-18 PCA-64, unseen classes) and Fashion-MNIST (PCA-64);
  CleanPre T=4 (2500 steps) and CleanPre Unif[1..16] (4500 steps on CIFAR-100, 2500 on Fashion-MNIST); seeds 0, 1, 2.
Evaluation: n=16 context, 256 test prompts per seed, test label flips 25% and 0%, T in {4, 8, 16, 32, 64}.
For every prompt i and every T it records the class distribution p_i(T), correctness c_i(T), the exact
label sensitivity J_i(T) = ||d p_i(T) / d Y_ctx||_F^2, the entropy H_i(T), and the exact one-step
relative hidden drift d_i(T) = ||h_i(T) - h_i(T-1)|| / ||h_i(T-1)||.
It then compares per-prompt stopping rules by accuracy and average stopping depth.
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from icl_classification import (
    LoopedICLClassifier,
    VectorizedICLSampler,
    load_cifar100_resnet_features,
    load_fmnist_features,
)

T_LIST = [4, 8, 16, 32, 64]
SEEDS = [0, 1, 2]
N_TEST = 256
N_CTX = 16
D_IN = 64
N_CLASSES = 4
CONDITIONS = {"flip25": 0.25, "flip0": 0.0}
LS_TAUS = [1.5, 2.0, 3.0]
LS_MAIN_TAU = 2.0
ENT_TAUS = [0.1, 0.2, 0.4, 0.6, 0.8]
DRIFT_TAUS = [1e-3, 5e-3, 1e-2, 5e-2, 1e-1]
DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT_DIR = os.environ.get("RESULTS_DIR", "results")
OUT_PATH = os.path.join(OUT_DIR, "adaptive_stopping_baselines.json")

# (config name, training mode, label-noise prob in training, steps per dataset)
CONFIGS = [
    ("CleanPre T=4", 4, 0.0, {"CIFAR100_Unseen": 2500, "FashionMNIST": 2500}),
    ("CleanPre Unif[1..16]", "unif16", 0.0, {"CIFAR100_Unseen": 4500, "FashionMNIST": 2500}),
]


def train_model(sampler_tr, mode, eta_tr, seed, device, steps):
    """Same recipe as icl_classification.run_single (training part), returning the model."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed + 1000)
    rng_t = np.random.default_rng(seed + 2000)
    model = LoopedICLClassifier(d_in=D_IN, n_classes=N_CLASSES, d_model=128, n_heads=4).to(device)
    base_lr = 4e-4
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    warmup = 250
    for step in range(steps):
        if step < warmup:
            lr_cur = base_lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr_cur = 4e-5 + 0.5 * (base_lr - 4e-5) * (1.0 + np.cos(np.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        T_cur = int(rng_t.integers(1, 17)) if mode == "unif16" else int(mode)
        tok, yq = sampler_tr.sample(128, n_ctx=16, label_noise_prob=eta_tr, gen=gen)
        logits = model.forward_all_T(tok, T_cur, {T_cur})[T_cur]
        loss = F.cross_entropy(logits, yq)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model


def trace_forward(model, tok_in, t_list):
    """One pass to max(t_list); returns logits at each T in t_list and last-token hidden at T and T-1."""
    B, L, _ = tok_in.shape
    mask = torch.zeros(1, 1, L, L, dtype=torch.bool, device=tok_in.device)
    mask[:, :, :, -1] = True
    h0 = model.embed(tok_in)
    h = h0
    want_h = set(t_list) | {t - 1 for t in t_list}
    logits, hid = {}, {}
    for t in range(1, max(t_list) + 1):
        h = model.block(h, h0, mask)
        if t in want_h:
            hid[t] = h[:, -1, :]
        if t in t_list:
            logits[t] = model.head(h[:, -1, :])
    return logits, hid


def per_prompt_stats(model, sampler_ev, eta_ev, device):
    """Per-prompt records over T_LIST for N_TEST test prompts (same eval seed as icl_classification)."""
    ev_gen = torch.Generator(device=device).manual_seed(77777)
    tok, yq = sampler_ev.sample(N_TEST, n_ctx=N_CTX, label_noise_prob=eta_ev, gen=ev_gen)
    tok_in = tok.detach().clone().requires_grad_(True)
    logits, hid = trace_forward(model, tok_in, T_LIST)
    P, C, J, H, D = [], [], [], [], []
    for t in T_LIST:
        probs = F.softmax(logits[t], dim=-1)  # (N, K)
        jac_sq = torch.zeros(N_TEST, device=device)
        for c in range(N_CLASSES):
            g = torch.autograd.grad(probs[:, c].sum(), tok_in, retain_graph=True)[0]
            g_y = g[:, :-1, D_IN:D_IN + N_CLASSES]
            jac_sq = jac_sq + (g_y ** 2).sum(dim=(1, 2))
        with torch.no_grad():
            p = probs.detach()
            P.append(p)
            C.append((p.argmax(dim=-1) == yq).float())
            J.append(jac_sq)
            H.append(-(p * p.clamp(min=1e-12).log()).sum(dim=-1))
            h_t, h_p = hid[t].detach(), hid[t - 1].detach()
            D.append((h_t - h_p).norm(dim=-1) / h_p.norm(dim=-1).clamp(min=1e-8))
    stack = lambda xs: torch.stack(xs, dim=1).cpu().numpy().astype(np.float64)  # (N, len(T_LIST), ...)
    return {"p": stack(P), "correct": stack(C), "J": stack(J), "H": stack(H), "drift": stack(D)}


def first_true_idx(mask, default):
    """Per row: index of first True along axis 1, else default."""
    any_ = mask.any(axis=1)
    return np.where(any_, mask.argmax(axis=1), default)


def rule_indices(rec):
    """Return {rule name: per-prompt stopping index into T_LIST}."""
    K = len(T_LIST)
    last = K - 1
    N = rec["correct"].shape[0]
    rules = {}
    for k, T in enumerate(T_LIST):
        rules[f"fixed_T{T}"] = np.full(N, k)
    J = rec["J"]
    for tau in LS_TAUS:
        viol = J[:, 1:] > tau * J[:, [0]]           # violation at grid index 1..K-1
        fv = first_true_idx(viol, default=K - 1) + 1  # first violating index (K if none -> clipped below)
        has = viol.any(axis=1)
        rules[f"label_sensitivity_tau{tau}"] = np.where(has, fv - 1, last)
    pred = rec["p"].argmax(axis=-1)                 # (N, K)
    stable = pred[:, 1:] == pred[:, :-1]            # stable[:, j] compares grid index j+1 with j
    rules["prediction_stability"] = np.where(stable.any(axis=1), stable.argmax(axis=1) + 1, last)
    for tau in ENT_TAUS:
        rules[f"entropy_tau{tau}"] = first_true_idx(rec["H"] < tau, default=last)
    for tau in DRIFT_TAUS:
        rules[f"drift_tau{tau:g}"] = first_true_idx(rec["drift"] < tau, default=last)
    return rules


def evaluate_rules(rec):
    """Accuracy (%) and mean stopping depth for every rule on one (model, condition)."""
    Ts = np.array(T_LIST, dtype=float)
    corr = rec["correct"]
    N = corr.shape[0]
    out = {}
    for name, idx in rule_indices(rec).items():
        out[name] = {"acc": float(corr[np.arange(N), idx].mean() * 100.0), "depth": float(Ts[idx].mean())}
    # Compute-matched fixed depth: match the mean depth of label-sensitivity stopping (tau = LS_MAIN_TAU).
    d_bar = out[f"label_sensitivity_tau{LS_MAIN_TAU}"]["depth"]
    fixed_acc = np.array([out[f"fixed_T{T}"]["acc"] for T in T_LIST])
    near = int(np.abs(Ts - d_bar).argmin())
    out["compute_matched_nearest"] = {"acc": float(fixed_acc[near]), "depth": float(Ts[near]), "matched_to_depth": d_bar}
    out["compute_matched_interp"] = {"acc": float(np.interp(d_bar, Ts, fixed_acc)), "depth": d_bar, "matched_to_depth": d_bar}
    return out


def aggregate(per_seed_rules):
    names = per_seed_rules[0].keys()
    agg = {}
    for n in names:
        accs = [r[n]["acc"] for r in per_seed_rules]
        deps = [r[n]["depth"] for r in per_seed_rules]
        agg[n] = {
            "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
            "depth_mean": float(np.mean(deps)), "depth_std": float(np.std(deps)),
            "acc_per_seed": accs, "depth_per_seed": deps,
        }
    return agg


def atomic_save(obj):
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w", newline="\n") as f:
        json.dump(obj, f)
    os.replace(tmp, OUT_PATH)


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading CIFAR-100 (ResNet-18 PCA-64, unseen classes)...", flush=True)
    datasets = {"CIFAR100_Unseen": load_cifar100_resnet_features(DATA_DIR, device)}
    print("Loading Fashion-MNIST (PCA-64)...", flush=True)
    datasets["FashionMNIST"] = load_fmnist_features(DATA_DIR)

    results = {
        "config": {
            "T_list": T_LIST, "seeds": SEEDS, "n_test_prompts": N_TEST, "n_ctx": N_CTX,
            "conditions": CONDITIONS, "ls_taus": LS_TAUS, "ls_main_tau": LS_MAIN_TAU,
            "entropy_taus": ENT_TAUS, "drift_taus": DRIFT_TAUS,
            "configs": [{"name": n, "train_mode": m, "train_eta": e, "steps": s} for n, m, e, s in CONFIGS],
            "std": "population std (np.std) across seeds",
        },
        "datasets": {},
    }

    for ds_name, (X_tr, y_tr, X_ev, y_ev, spec) in datasets.items():
        print(f"\n=== {ds_name} ===", flush=True)
        s_tr = VectorizedICLSampler(X_tr, y_tr, n_classes=N_CLASSES, device=device)
        s_ev = VectorizedICLSampler(X_ev, y_ev, n_classes=N_CLASSES, device=device)
        ds_res = {"spectrum": spec, "models": {}}
        results["datasets"][ds_name] = ds_res
        for cfg_name, mode, eta_tr, steps_by_ds in CONFIGS:
            steps = steps_by_ds[ds_name]
            per_seed = {cond: [] for cond in CONDITIONS}
            raw = {cond: [] for cond in CONDITIONS}
            for seed in SEEDS:
                t1 = time.time()
                model = train_model(s_tr, mode, eta_tr, seed, device, steps)
                for cond, eta_ev in CONDITIONS.items():
                    rec = per_prompt_stats(model, s_ev, eta_ev, device)
                    rules = evaluate_rules(rec)
                    per_seed[cond].append(rules)
                    raw[cond].append({
                        "seed": seed,
                        "p": rec["p"].round(6).tolist(), "correct": rec["correct"].astype(int).tolist(),
                        "J": rec["J"].tolist(), "H": rec["H"].tolist(), "drift": rec["drift"].tolist(),
                    })
                    ls = rules[f"label_sensitivity_tau{LS_MAIN_TAU}"]
                    print(
                        f"  [{ds_name} | {cfg_name} | seed={seed} | {cond}] "
                        f"fixed acc(4/16/64)={rules['fixed_T4']['acc']:.1f}/{rules['fixed_T16']['acc']:.1f}/"
                        f"{rules['fixed_T64']['acc']:.1f}  LS(tau={LS_MAIN_TAU}) acc={ls['acc']:.1f} "
                        f"depth={ls['depth']:.1f}  ({time.time() - t1:.0f}s)",
                        flush=True,
                    )
                del model
                torch.cuda.empty_cache()
            ds_res["models"][cfg_name] = {
                "train_steps": steps,
                "summary": {cond: aggregate(per_seed[cond]) for cond in CONDITIONS},
                "per_prompt": raw,
            }
            for cond in CONDITIONS:
                agg = ds_res["models"][cfg_name]["summary"][cond]
                for n in ["fixed_T4", "fixed_T64", f"label_sensitivity_tau{LS_MAIN_TAU}", "prediction_stability",
                          "compute_matched_interp"]:
                    a = agg[n]
                    print(f"    {cond:7s} {n:28s} acc={a['acc_mean']:.2f}+-{a['acc_std']:.2f}% "
                          f"E[T_stop]={a['depth_mean']:.1f}+-{a['depth_std']:.1f}", flush=True)
            atomic_save(results)

    results["elapsed_sec"] = time.time() - t0
    atomic_save(results)
    print(f"\nALL DONE in {time.time() - t0:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
