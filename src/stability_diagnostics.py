"""Stability and mechanism diagnostics. Writes results/stability_diagnostics.json after every
configuration and every section, so partial progress is always saved.
  1. full_matrix_contraction     : rho(I-K) of the free-matrix linear looped attention (5 seeds; Table 1)
  2. softmax_jacobian_stability  : step drift and recurrent-Jacobian top singular value (softmax_regression recipe, 3 seeds)
  3. real_data_gradient_spectrum : query-gradient energy over the 64 features (icl_classification recipe, 3 seeds)
  4. real_data_noisy_fixed_controls : 20% flip, Fixed T=4 / T=8 (icl_deep_loop_curriculum recipe, 3 seeds)
Training loops are copies of the corresponding recipes (those scripts do not return the trained model).
SECTIONS=1,2,3,4 (environment variable) selects a subset.
"""
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from softmax_regression import LoopedICLTransformer, compute_label_jacobian_sqnorm
from softmax_regression import sample_batch as sample_batch_sm

OUT_DIR = os.environ.get("RESULTS_DIR", "results")
OUT_PATH = os.path.join(OUT_DIR, "stability_diagnostics.json")
DATA_DIR = os.environ.get("DATA_DIR", "data")
RESULTS = {}
T0 = time.time()


def save():
    RESULTS["elapsed_sec"] = time.time() - T0
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(RESULTS, f, indent=2)
    os.replace(tmp, OUT_PATH)


def ms(vals):
    v = [float(x) for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return None
    return {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}


def agg(runs):
    """Aggregate a list of (nested) dicts of floats into mean/std per leaf."""
    out = {}
    for k in runs[0]:
        if isinstance(runs[0][k], dict):
            out[k] = agg([r[k] for r in runs])
        else:
            out[k] = ms([r[k] for r in runs])
    return out


# ---------------------------------------------------------------- Section 1
def train_attn(mode, seed, n_tr=20, d=100, sigma_eps=0.5, steps=1500):
    """Copy of linear_attention_full_matrix.run_attn_seed training (CPU, same generator); returns P = WK^T WQ."""
    sig_x_tr = torch.arange(1, d + 1, dtype=torch.float32) ** (-1.5)
    sqrt_sx_tr = torch.sqrt(sig_x_tr)
    sig_w_tr = torch.ones(d, dtype=torch.float32) / sig_x_tr.sum()
    sqrt_sw_tr = torch.sqrt(sig_w_tr)

    def sample_batch(B, n, sqrt_sx, sqrt_sw, sigma_e, gen):
        X = torch.randn(B, n, d, generator=gen) * sqrt_sx.view(1, 1, d)
        xq = torch.randn(B, 1, d, generator=gen) * sqrt_sx.view(1, 1, d)
        w = torch.randn(B, d, 1, generator=gen) * sqrt_sw.view(1, d, 1)
        y = torch.bmm(X, w) + sigma_e * torch.randn(B, n, 1, generator=gen)
        yq = torch.bmm(xq, w).squeeze(-1).squeeze(-1)
        return X, y, xq, yq

    gen = torch.Generator().manual_seed(seed)
    scale = float(np.sqrt(0.3 / (sig_x_tr.max().item() + sig_x_tr.sum().item() / n_tr))) / np.sqrt(d)
    WQ = (torch.randn(d, d, generator=gen) * scale).requires_grad_(True)
    WK = (torch.randn(d, d, generator=gen) * scale).requires_grad_(True)
    params = [WQ, WK]
    if mode[0] == "fixed":
        T_weights = {mode[1]: 1.0}
    else:  # random_unif
        T_weights = {t: 1.0 / mode[1] for t in range(1, mode[1] + 1)}
    max_T = max(T_weights.keys())
    opt = torch.optim.Adam(params, lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    for _ in range(steps):
        X, y, xq, yq = sample_batch(128, n_tr, sqrt_sx_tr, sqrt_sw_tr, sigma_eps, gen)
        r = y
        pred = torch.zeros(X.shape[0], 1, 1)
        loss = 0.0
        P = WK.T @ WQ
        K = torch.bmm(X @ P, X.transpose(1, 2)) / n_tr
        kq = torch.bmm(xq @ P, X.transpose(1, 2)) / n_tr
        for t in range(1, max_T + 1):
            pred = pred + torch.bmm(kq, r)
            r = r - torch.bmm(K, r)
            if t in T_weights:
                loss = loss + T_weights[t] * ((pred.squeeze(-1).squeeze(-1) - yq) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

    g_ev = torch.Generator().manual_seed(7777)
    ev_n = sample_batch(512, n_tr, sqrt_sx_tr, sqrt_sw_tr, 0.5, g_ev)
    g_ev0 = torch.Generator().manual_seed(7777)
    ev_c = sample_batch(512, n_tr, sqrt_sx_tr, sqrt_sw_tr, 0.0, g_ev0)
    return (WK.T @ WQ).detach(), ev_n, ev_c


def eval_contraction(P, ev_n, ev_c, n_test=300, T_test=64):
    def per_prompt_sq_err(ds):
        X, y, xq, yq = [a[:n_test] for a in ds]
        n = X.shape[1]
        K = torch.bmm(X @ P, X.transpose(1, 2)) / n
        kq = torch.bmm(xq @ P, X.transpose(1, 2)) / n
        r = y.clone()
        pred = torch.zeros(X.shape[0], 1, 1)
        for _ in range(T_test):
            pred = pred + torch.bmm(kq, r)
            r = r - torch.bmm(K, r)
        return (pred.squeeze(-1).squeeze(-1) - yq) ** 2, K

    with torch.no_grad():
        err_n, K = per_prompt_sq_err(ev_n)
        err_c, _ = per_prompt_sq_err(ev_c)
        n = K.shape[1]
        M = (torch.eye(n).unsqueeze(0) - K).double()
        rho = torch.linalg.eigvals(M).abs().max(dim=-1).values
        contr = rho < 1.0
        res = {
            "frac_contracting": float(contr.float().mean().item()),
            "rho_mean": float(rho.mean().item()),
            "rho_median": float(rho.median().item()),
            "rho_max": float(rho.max().item()),
            "noisy_risk_all": float(err_n.mean().item()),
            "noiseless_risk_all": float(err_c.mean().item()),
            "noisy_risk_contracting": float(err_n[contr].mean().item()) if contr.any() else None,
            "noiseless_risk_contracting": float(err_c[contr].mean().item()) if contr.any() else None,
        }
    return res


def section1():
    configs = [
        ("Fixed T=2", ("fixed", 2)),
        ("Fixed T=4", ("fixed", 4)),
        ("Fixed T=8", ("fixed", 8)),
        ("Fixed T=16", ("fixed", 16)),
        ("Rand Unif[1..16]", ("random_unif", 16)),
    ]
    sec = {"note": "300 test prompts = first 300 of the 512-prompt linear_attention_full_matrix noisy/noiseless eval sets (seed 7777); "
                   "risk at T_test=64; contracting = rho(I-K) < 1", "configs": {}}
    RESULTS["full_matrix_contraction"] = sec
    for name, mode in configs:
        runs = []
        for s in range(5):
            P, ev_n, ev_c = train_attn(mode, 1000 * s + 31)
            runs.append(eval_contraction(P, ev_n, ev_c))
        sec["configs"][name] = {"per_seed": runs, "summary": agg(runs)}
        a = sec["configs"][name]["summary"]
        print(f"[1] {name:<17} | frac(rho<1)={a['frac_contracting']['mean']:.3f}+-{a['frac_contracting']['std']:.3f} "
              f"| noisy64 all={a['noisy_risk_all']['mean']:.4f} | elapsed {time.time() - T0:.0f}s", flush=True)
        save()


# ---------------------------------------------------------------- Section 2
def train_softmax(stable, sigma_train, mode, seed, device, d=64, n_tr=20, steps=4000, batch_size=256):
    """Copy of softmax_regression.run_single training; returns the model and the training spectrum."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    sig_x_tr = torch.arange(1, d + 1, dtype=torch.float32, device=device) ** (-1.5)
    sqrt_sx_tr = torch.sqrt(sig_x_tr)
    sig_w_tr = torch.ones(d, dtype=torch.float32, device=device) / sig_x_tr.sum()
    sqrt_sw_tr = torch.sqrt(sig_w_tr)
    model = LoopedICLTransformer(d_in=d, d_model=128, n_heads=4, stable=stable, n_unique_layers=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    model.train()
    for _ in range(steps):
        toks, yq = sample_batch_sm(batch_size, n_tr, d, sqrt_sx_tr, sqrt_sw_tr, sigma_train, device, gen)
        if mode[0] == "fixed":
            T_tr = mode[1]
            out = model.forward_steps(toks, [T_tr])
            loss = F.mse_loss(out[T_tr][0], yq)
        else:
            t_samp = torch.randint(1, mode[1] + 1, (4,), generator=gen, device=device).tolist()
            out = model.forward_steps(toks, sorted(set(t_samp)))
            loss = sum(F.mse_loss(out[t][0], yq) for t in t_samp) / len(t_samp)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    return model, sqrt_sx_tr, sqrt_sw_tr


def top_singular_value(f, h, iters=8, eps=1e-4, seed=0):
    """Per-prompt top singular value of d f(h)/d h (block diagonal across prompts) by power iteration on
    J^T J: central-difference JVP, autograd VJP. Runs in float64."""
    g = torch.Generator(device=h.device).manual_seed(seed)

    def unit(v):
        return v / (v.flatten(1).norm(dim=1).view(-1, *([1] * (v.dim() - 1))) + 1e-30)

    def jvp(v):
        with torch.no_grad():
            return (f(h + eps * v) - f(h - eps * v)) / (2 * eps)

    v = unit(torch.randn(h.shape, generator=g, device=h.device, dtype=h.dtype))
    for _ in range(iters):
        u = jvp(v)
        hh = h.detach().clone().requires_grad_(True)
        v = unit(torch.autograd.grad(f(hh), hh, grad_outputs=u)[0])
    return jvp(v).flatten(1).norm(dim=1)  # (B,)


def stability_probe(model, toks, T_list, device):
    """Step drift ||h_{T+1}-h_T||/(||h_T||+1e-8) and top singular value of d h_{T+1}/d h_T (full hidden state)."""
    m64 = copy.deepcopy(model).double().eval()
    tk = toks.detach().double()
    mask = m64.make_mask(tk.shape[1], device).double()
    if m64.stable:
        h0 = m64.in_norm(m64.in_proj(tk)).detach()
        h = torch.zeros_like(h0)
    else:
        h0 = m64.in_proj(tk).detach()
        h = h0
    blk = m64.blocks[0]

    def step(x):
        return blk(x, h0, mask)

    res = {}
    t_cur = 0
    with torch.no_grad():
        for T in sorted(T_list):
            while t_cur < T:
                h = step(h)
                t_cur += 1
            h_next = step(h)
            drift = (h_next - h).flatten(1).norm(dim=1) / (h.flatten(1).norm(dim=1) + 1e-8)
            hT = h.clone()
            res_T = {"rel_step_drift": float(drift.mean().item())}
            with torch.enable_grad():
                sv = top_singular_value(step, hT)
            res_T["top_sv_mean"] = float(sv.mean().item())
            res_T["top_sv_max"] = float(sv.max().item())
            res_T["frac_prompts_sv_lt_1"] = float((sv < 1.0).float().mean().item())
            res[f"T{T}"] = res_T
    return res


def section2():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = [
        ("Bare NoisyPre T=4", False, 0.5, ("fixed", 4)),
        ("Stable NoisyPre T=2", True, 0.5, ("fixed", 2)),
        ("Stable NoisyPre T=4", True, 0.5, ("fixed", 4)),
        ("Stable CleanPre T=2", True, 0.0, ("fixed", 2)),
        ("Stable CleanPre T=4", True, 0.0, ("fixed", 4)),
        ("Stable CleanPre T=8", True, 0.0, ("fixed", 8)),
        ("Stable CleanPre Unif[1..16]", True, 0.0, ("random_unif", 16)),
    ]
    sec = {"note": "128 noisy (sigma=0.5) test prompts, seed 8888; drift and Jacobian are for the step h_T -> h_{T+1} "
                   "(key T4: step 4->5, key T63: step 63->64) on the full hidden state, float64; "
                   "mse/J (label Jacobian sq-norm, fp32) at T=4 and T=64", "configs": {}}
    RESULTS["softmax_jacobian_stability"] = sec
    d, n_tr = 64, 20
    for name, stable, sig_tr, mode in specs:
        runs = []
        for s in [0, 1, 2]:
            model, sqrt_sx, sqrt_sw = train_softmax(stable, sig_tr, mode, 1000 * s + 17, device)
            g_j = torch.Generator(device=device).manual_seed(8888)
            toks, yq = sample_batch_sm(128, n_tr, d, sqrt_sx, sqrt_sw, 0.5, device, g_j)
            stab = stability_probe(model, toks, [4, 63], device)
            with torch.no_grad():
                out = model.forward_steps(toks, [4, 64])
                mse = {f"T{t}": float(F.mse_loss(out[t][0], yq).item()) for t in (4, 64)}
            jac = compute_label_jacobian_sqnorm(model, toks, [4, 64])
            r = dict(stab)
            r["noisy_mse"] = mse
            r["J"] = {"T4": float(jac[4]), "T64": float(jac[64])}
            runs.append(r)
        sec["configs"][name] = {"per_seed": runs, "summary": agg(runs)}
        a = sec["configs"][name]["summary"]
        print(f"[2] {name:<28} | drift T4/T63={a['T4']['rel_step_drift']['mean']:.3g}/{a['T63']['rel_step_drift']['mean']:.3g} "
              f"| sv T4/T63={a['T4']['top_sv_mean']['mean']:.3f}/{a['T63']['top_sv_mean']['mean']:.3f} "
              f"| mse4/64={a['noisy_mse']['T4']['mean']:.3f}/{a['noisy_mse']['T64']['mean']:.3f} "
              f"| elapsed {time.time() - T0:.0f}s", flush=True)
        save()


# ---------------------------------------------------------------- Section 3
def train_cls(sampler_tr, mode, eta_tr, seed, device, steps, base_lr, warmup, min_lr, curr_steps=0):
    """Copy of the icl_classification classifier training loops (icl_classification.run_single with curr_steps=0,
    icl_deep_loop_curriculum.run_single_curriculum otherwise)."""
    from icl_classification import LoopedICLClassifier
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed + 1000)
    rng_t = np.random.default_rng(seed + 2000)
    model = LoopedICLClassifier(d_in=64, n_classes=4, d_model=128, n_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    for step in range(steps):
        if step < warmup:
            lr_cur = base_lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr_cur = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + np.cos(np.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        if step < curr_steps:
            T_cur = 4
        else:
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


def query_grad_energy(model, tok, T, d_in=64, n_classes=4):
    """g_j^2 = E[ sum_c (d p_c / d x_{q,j})^2 ] over prompts, for the query feature j."""
    tok_in = tok.detach().clone().requires_grad_(True)
    probs = F.softmax(model.forward_all_T(tok_in, T, {T})[T], dim=-1)
    g2 = torch.zeros(tok.shape[0], d_in, device=tok.device)
    for c in range(n_classes):
        g = torch.autograd.grad(probs[:, c].sum(), tok_in, retain_graph=(c < n_classes - 1))[0]
        g2 = g2 + g[:, -1, :d_in] ** 2
    return g2.mean(dim=0).detach().cpu().numpy()


def section3():
    from spectrum_utils import effective_rank_tail
    from icl_classification import (VectorizedICLSampler, load_cifar100_resnet_features,
                                            load_fmnist_features)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = [
        ("CIFAR100_Unseen", load_cifar100_resnet_features(DATA_DIR, device)),
        ("FashionMNIST", load_fmnist_features(DATA_DIR)),
    ]
    cfgs = [("Fixed T=1", 1), ("Fixed T=4", 4), ("Rand Unif[1..16]", "unif16")]
    sec = {"note": "icl_classification recipe: 2500 steps, lr 4e-4, warmup 250, 0% training flips; g_j^2 at T_test=4 on 128 "
                   "prompts (n_ctx=16, 25% flips, seed 88888), summed over the 4 class probabilities; features "
                   "ordered by raw variance of the training features; R10 = effective rank of g^2 beyond the top 10; "
                   "tail_to_head = sum g^2[10:64] / sum g^2[:10]", "datasets": {}}
    RESULTS["real_data_gradient_spectrum"] = sec
    for ds_name, (X_tr, y_tr, X_ev, y_ev, spec) in datasets:
        order = np.argsort(-np.var(X_tr, axis=0), kind="stable")
        is_pca_order = bool(np.all(order == np.arange(len(order))))
        s_tr = VectorizedICLSampler(X_tr, y_tr, n_classes=4, device=device)
        s_ev = VectorizedICLSampler(X_ev, y_ev, n_classes=4, device=device)
        ds_res = {"raw_variance_order_is_identity": is_pca_order, "models": {}}
        sec["datasets"][ds_name] = ds_res
        for name, mode in cfgs:
            runs = []
            for s in [0, 1, 2]:
                model = train_cls(s_tr, mode, 0.0, s, device, steps=2500, base_lr=4e-4, warmup=250, min_lr=4e-5)
                j_gen = torch.Generator(device=device).manual_seed(88888)
                tok_j, _ = s_ev.sample(128, n_ctx=16, label_noise_prob=0.25, gen=j_gen)
                g2 = query_grad_energy(model, tok_j, 4)[order]
                runs.append({
                    "R10_g2": effective_rank_tail(g2, 10),
                    "tail_to_head_energy": float(g2[10:].sum() / max(g2[:10].sum(), 1e-24)),
                    "g2_total": float(g2.sum()),
                    "g2_sorted": [float(x) for x in g2],
                })
            summ = agg([{k: v for k, v in r.items() if k != "g2_sorted"} for r in runs])
            ds_res["models"][name] = {"per_seed": runs, "summary": summ}
            print(f"[3] {ds_name:<16} {name:<17} | R10(g2)={summ['R10_g2']['mean']:.2f}+-{summ['R10_g2']['std']:.2f} "
                  f"| tail/head={summ['tail_to_head_energy']['mean']:.3f} | elapsed {time.time() - T0:.0f}s", flush=True)
            save()


# ---------------------------------------------------------------- Section 4
def section4():
    from icl_deep_loop_curriculum import run_single_curriculum
    from icl_classification import (VectorizedICLSampler, load_20newsgroups_features,
                                            load_cifar100_resnet_features)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = [
        ("CIFAR100_Unseen", load_cifar100_resnet_features(DATA_DIR, device)),
        ("Newsgroups20_Unseen", load_20newsgroups_features(DATA_DIR)),
    ]
    cfgs = [("NoisyPre(20%) Fixed T=4", 4, 0.20), ("NoisyPre(20%) Fixed T=8", 8, 0.20)]
    sec = {"note": "icl_deep_loop_curriculum.run_single_curriculum unchanged: 4500 steps, 600-step T=4 warmup, lr 3e-4, seeds 0-2. "
                   "acc_0flip = clean_n16 at T_ref; acc_25flip_* = noisy_n16 (25% eval flips); J = label sensitivity",
           "datasets": {}}
    RESULTS["real_data_noisy_fixed_controls"] = sec
    for ds_name, (X_tr, y_tr, X_ev, y_ev, spec) in datasets:
        s_tr = VectorizedICLSampler(X_tr, y_tr, n_classes=4, device=device)
        s_ev = VectorizedICLSampler(X_ev, y_ev, n_classes=4, device=device)
        ds_res = {"models": {}}
        sec["datasets"][ds_name] = ds_res
        for name, mode, eta_tr in cfgs:
            t_ref = str(mode)
            runs, raw = [], []
            for s in [0, 1, 2]:
                r = run_single_curriculum(s_tr, s_ev, mode, eta_tr, s, device, steps=4500, curr_steps=600)
                raw.append(r)
                runs.append({
                    "acc_0flip_Tref": r["clean_n16"][t_ref]["acc"],
                    "acc_25flip_Tref": r["noisy_n16"][t_ref]["acc"],
                    "acc_25flip_T64": r["noisy_n16"]["64"]["acc"],
                    "J_T4": r["jac_sq"]["4"],
                    "J_T64": r["jac_sq"]["64"],
                })
            summ = agg(runs)
            ds_res["models"][name] = {"T_ref": int(mode), "per_seed": runs, "summary": summ, "raw_per_seed": raw}
            print(f"[4] {ds_name:<20} {name:<24} | acc0@{t_ref}={summ['acc_0flip_Tref']['mean']*100:.1f}% "
                  f"| acc25@{t_ref}={summ['acc_25flip_Tref']['mean']*100:.1f}% | acc25@64={summ['acc_25flip_T64']['mean']*100:.1f}% "
                  f"| J {summ['J_T4']['mean']:.3f}->{summ['J_T64']['mean']:.3f} | elapsed {time.time() - T0:.0f}s", flush=True)
            save()


if __name__ == "__main__":
    wanted = set(os.environ.get("SECTIONS", "1,2,3,4").split(","))
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Stability diagnostics on {dev}; sections={sorted(wanted)}", flush=True)
    for key, fn in [("1", section1), ("2", section2), ("3", section3), ("4", section4)]:
        if key in wanted:
            fn()
            save()
            print(f"== section {key} done at {time.time() - T0:.0f}s", flush=True)
    print(f"Stability diagnostics finished in {time.time() - T0:.1f}s -> {OUT_PATH}", flush=True)
