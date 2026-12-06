"""
Linear theory and intervention suite on the diagonal-preconditioner model.

Produces the data for:
  1. Spectrum-exponent sweep (alpha in {1.2, 1.5, 2.0}, 5 seeds) over fixed training depths
     T_train in {1, 2, 4, 8, 16} and randomized depth Unif[1..16]: in-distribution risk, hard-task
     and long-context oracle risk, and the tail effective rank R_10 (Fig. 1).
  2. The (T_test x n_test) extrapolation grid.
  3. Interventions on a T_train=4 preconditioner: test-time step-size decay
     eta_t = 1/(1 + gamma t) versus tail-preserving regularization.
"""
import json
import os
import time
import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def g_T_exact(evals: torch.Tensor, T: int) -> torch.Tensor:
    small = evals.abs() < 1e-6
    safe_lam = torch.where(small, torch.ones_like(evals), evals)
    ratio = (1.0 - (1.0 - safe_lam) ** T) / safe_lam
    if small.any():
        s = torch.zeros_like(evals)
        term = torch.ones_like(evals)
        one_minus = 1.0 - evals
        for _ in range(T):
            s = s + term
            term = term * one_minus
        return torch.where(small, s, ratio)
    return ratio


def eval_diag_p(p, X_eval, sig_x, sig_w, sigma_eps, T_list, step_decay_gamma=0.0):
    B, n, d = X_eval.shape
    eye_d = torch.eye(d, dtype=X_eval.dtype).unsqueeze(0)
    Xp = X_eval * p.view(1, 1, d)
    K = torch.bmm(Xp, X_eval.transpose(1, 2)) / n
    evals, evecs = torch.linalg.eigh(K)
    frac_neg = (evals[:, 0] < 0.0).double().mean().item()
    frac_gt2 = (evals[:, -1] >= 2.0).double().mean().item()
    frac_unstable = ((evals[:, 0] <= 0.0) | (evals[:, -1] >= 2.0)).double().mean().item()
    PXt = X_eval.transpose(1, 2) * p.view(1, d, 1)

    out = {}
    if step_decay_gamma > 0.0:
        # w_{t+1} = w_t - (eta_t / n) P X^T (X w_t - y), eta_t = 1 / (1 + gamma * t)
        # Filter on eigenvalue lam: r_{t+1} = (1 - eta_t * lam) r_t, g_T(lam) = sum_{t=0}^{T-1} eta_t * prod_{s=0}^{t-1} (1 - eta_s * lam)
        max_T = max(t for t in T_list if t != "inf")
        g_cur = torch.zeros_like(evals)
        prod = torch.ones_like(evals)
        for t in range(1, max_T + 1):
            eta = 1.0 / (1.0 + step_decay_gamma * (t - 1))
            g_cur = g_cur + eta * prod
            prod = prod * (1.0 - eta * evals)
            if t in T_list:
                gK = torch.bmm(evecs * g_cur.unsqueeze(1), evecs.transpose(1, 2)) / n
                M = torch.bmm(PXt, gK)
                A = torch.bmm(M, X_eval) - eye_d
                bias = ((A ** 2) * sig_x.view(1, d, 1) * sig_w.view(1, 1, d)).sum(dim=(1, 2)).mean().item()
                var = (sigma_eps ** 2) * ((M ** 2) * sig_x.view(1, d, 1)).sum(dim=(1, 2)).mean().item()
                out[t] = (bias + var, bias, var)
        return out, {"frac_neg": frac_neg, "frac_gt2": frac_gt2, "frac_unstable": frac_unstable}

    for T in T_list:
        if T == "inf":
            if frac_unstable > 0.0:
                out[T] = (float("inf"), float("inf"), float("inf"))
                continue
            g = 1.0 / evals.clamp(min=1e-12)
        else:
            g = g_T_exact(evals, T)
        gK = torch.bmm(evecs * g.unsqueeze(1), evecs.transpose(1, 2)) / n
        M = torch.bmm(PXt, gK)
        A = torch.bmm(M, X_eval) - eye_d
        bias = ((A ** 2) * sig_x.view(1, d, 1) * sig_w.view(1, 1, d)).sum(dim=(1, 2)).mean().item()
        var = (sigma_eps ** 2) * ((M ** 2) * sig_x.view(1, d, 1)).sum(dim=(1, 2)).mean().item()
        out[T] = (bias + var, bias, var)
    return out, {"frac_neg": frac_neg, "frac_gt2": frac_gt2, "frac_unstable": frac_unstable}


def train_diag_p(sig_x, sig_w, sigma_eps, n, T_weights, steps=600, B_train=64, lr=0.04, seed=0, tail_reg_lam=0.0, tail_floor=1.0, nonneg=False):
    g = torch.Generator().manual_seed(seed)
    d = len(sig_x)
    init_scale = 0.4 / (sig_x.max().item() + sig_x.sum().item() / n)
    p = torch.full((d,), init_scale, requires_grad=True)
    opt = torch.optim.Adam([p], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-3)
    eye_d = torch.eye(d).unsqueeze(0)
    eye_n = torch.eye(n).unsqueeze(0)
    max_T = max(T_weights.keys())

    for _ in range(steps):
        X = torch.randn(B_train, n, d, generator=g) * torch.sqrt(sig_x).view(1, 1, d)
        Xp = X * p.view(1, 1, d)
        K = torch.bmm(Xp, X.transpose(1, 2)) / n
        I_n = eye_n.expand(B_train, n, n)
        A_k = I_n - K
        S = torch.zeros_like(I_n)
        pow_A = I_n.clone()
        PXt = X.transpose(1, 2) * p.view(1, d, 1) / n
        loss = 0.0
        for t in range(1, max_T + 1):
            S = S + pow_A
            if t in T_weights:
                M = torch.bmm(PXt, S)
                A = torch.bmm(M, X) - eye_d
                bias = ((A ** 2) * sig_x.view(1, d, 1) * sig_w.view(1, 1, d)).sum(dim=(1, 2)).mean()
                var = (sigma_eps ** 2) * ((M ** 2) * sig_x.view(1, d, 1)).sum(dim=(1, 2)).mean()
                loss = loss + T_weights[t] * (bias + var)
            if t < max_T:
                pow_A = torch.bmm(pow_A, A_k)
        if tail_reg_lam > 0.0:
            # Penalize pruning p_j below tail_floor (or keep effective tail rank high)
            loss = loss + tail_reg_lam * torch.relu(tail_floor - p).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p], 5.0)
        opt.step()
        if nonneg:
            with torch.no_grad():
                p.clamp_(min=0.0)
        sched.step()
    return p.detach()


def effective_rank_tail(eff_lam, k):
    s, _ = torch.sort(eff_lam.clamp(min=0.0), descending=True)
    tail = s[k:]
    s1 = tail.sum().item()
    s2 = (tail ** 2).sum().item()
    return (s1 ** 2) / max(s2, 1e-24)


def run_suite():
    t0 = time.time()
    n_tr, d = 20, 100
    sigma_eps = 0.5
    results = {"alpha_sweep": {}, "grid_2d": {}, "interventions": {}}

    # 1. Alpha sensitivity sweep (alpha in {1.2, 1.5, 2.0}, 5 seeds each for T_tr in {1, 2, 4, 8, 16} & Unif[1..16])
    print("=" * 100)
    print("Spectrum exponent sweep, 5 seeds (alpha in {1.2, 1.5, 2.0})")
    print("=" * 100)
    T_eval = [1, 2, 4, 8, 16, 32, 64, 128]
    for alpha in [1.2, 1.5, 2.0]:
        sig_x = torch.arange(1, d + 1, dtype=torch.float64) ** (-alpha)
        sig_w = torch.ones(d) / sig_x.sum()
        g_ev = torch.Generator().manual_seed(9000 + int(alpha * 10))
        X_id = torch.randn(150, n_tr, d, generator=g_ev) * torch.sqrt(sig_x).view(1, 1, d)
        X_n80 = torch.randn(80, 80, d, generator=g_ev) * torch.sqrt(sig_x).view(1, 1, d)

        sig_x_hard = torch.arange(1, d + 1, dtype=torch.float64) ** (-max(alpha - 0.5, 0.8))
        sig_w_hard = torch.ones(d) / sig_x_hard.sum()
        X_hard = torch.randn(150, n_tr, d, generator=g_ev) * torch.sqrt(sig_x_hard).view(1, 1, d)

        results["alpha_sweep"][str(alpha)] = {}
        print(f"\n--- alpha = {alpha} ---")
        configs = [
            ("Fixed T=1", {1: 1.0}),
            ("Fixed T=2", {2: 1.0}),
            ("Fixed T=4", {4: 1.0}),
            ("Fixed T=8", {8: 1.0}),
            ("Fixed T=16", {16: 1.0}),
            ("Rand Unif[1..16]", {t: 1.0 / 16.0 for t in range(1, 17)}),
        ]
        for cname, tw in configs:
            r2_s, r4_s, r64_s, hard_o_s, n80_o_s, r10_s, neg_s = [], [], [], [], [], [], []
            for s in range(5):
                p = train_diag_p(sig_x, sig_w, sigma_eps, n_tr, tw, steps=550, B_train=64, lr=0.04, seed=1000 * s + int(alpha * 100) + len(tw))
                ri, st = eval_diag_p(p, X_id, sig_x, sig_w, sigma_eps, T_eval)
                rh, _ = eval_diag_p(p, X_hard, sig_x_hard, sig_w_hard, sigma_eps, T_eval)
                rn, _ = eval_diag_p(p, X_n80, sig_x, sig_w, sigma_eps, T_eval)
                r2_s.append(ri[2][0])
                r4_s.append(ri[4][0])
                r64_s.append(ri[64][0])
                hard_o_s.append(min(rh[t][0] for t in T_eval))
                n80_o_s.append(min(rn[t][0] for t in T_eval))
                r10_s.append(effective_rank_tail(p * sig_x, 10))
                neg_s.append(int((p < 0).sum().item()))

            rec = {
                "T2": [float(np.mean(r2_s)), float(np.std(r2_s))],
                "T4": [float(np.mean(r4_s)), float(np.std(r4_s))],
                "T64": [float(np.median(r64_s)), float(np.std(r64_s))],
                "hard_oracle": [float(np.mean(hard_o_s)), float(np.std(hard_o_s))],
                "n80_oracle": [float(np.mean(n80_o_s)), float(np.std(n80_o_s))],
                "R10": [float(np.mean(r10_s)), float(np.std(r10_s))],
                "n_neg_p": float(np.mean(neg_s)),
            }
            results["alpha_sweep"][str(alpha)][cname] = rec
            t64_str = f"{rec['T64'][0]:7.4f}" if rec["T64"][0] < 99 else f"{rec['T64'][0]:7.1e}"
            print(
                f"  {cname:<17} | T2={rec['T2'][0]:.4f}+-{rec['T2'][1]:.4f} | T64={t64_str} | "
                f"HardOrc={rec['hard_oracle'][0]:.4f}+-{rec['hard_oracle'][1]:.4f} | "
                f"n80Orc={rec['n80_oracle'][0]:.4f}+-{rec['n80_oracle'][1]:.4f} | R10={rec['R10'][0]:4.1f} | #(p<0)={rec['n_neg_p']:4.1f}",
                flush=True,
            )

    # 2. 2D (T_test x n_test) Heatmap Grid at alpha=1.5
    print("\n" + "=" * 100)
    print("2D (T_test x n_test) Extrapolation Grid (alpha=1.5)")
    print("=" * 100)
    sig_x = torch.arange(1, d + 1, dtype=torch.float64) ** (-1.5)
    sig_w = torch.ones(d) / sig_x.sum()
    g_ev = torch.Generator().manual_seed(4242)
    n_grid = [10, 20, 40, 80, 160]
    X_by_n = {n_e: torch.randn(100 if n_e <= 80 else 60, n_e, d, generator=g_ev) * torch.sqrt(sig_x).view(1, 1, d) for n_e in n_grid}
    for cname, tw in [("Fixed T=2", {2: 1.0}), ("Fixed T=4", {4: 1.0}), ("Fixed T=16", {16: 1.0}), ("Rand Unif[1..16]", {t: 1.0 / 16.0 for t in range(1, 17)})]:
        p = train_diag_p(sig_x, sig_w, sigma_eps, n_tr, tw, steps=650, B_train=64, lr=0.04, seed=77)
        grid = {}
        print(f"\n[{cname}]")
        for n_e in n_grid:
            rn, _ = eval_diag_p(p, X_by_n[n_e], sig_x, sig_w, sigma_eps, T_eval)
            grid[str(n_e)] = {str(t): rn[t][0] for t in T_eval}
            print(f"  n={n_e:>3}: " + " | ".join(f"{t:>3}:{rn[t][0]:.4f}" if rn[t][0] < 99 else f"{t:>3}:{rn[t][0]:.1e}" for t in T_eval), flush=True)
        results["grid_2d"][cname] = grid

    # 3. Intervention Comparison (linear): Scalar Step-Size Decay vs. Tail-Preserving Regularization
    print("\n" + "=" * 100)
    print("Interventions: Scalar Step-Size Decay vs. Tail-Preserving Regularization on T_train=4")
    print("=" * 100)
    sig_x_flat = torch.arange(1, d + 1, dtype=torch.float64) ** (-1.0)
    sig_w_flat = torch.ones(d) / sig_x_flat.sum()
    X_flat = torch.randn(150, n_tr, d, generator=g_ev) * torch.sqrt(sig_x_flat).view(1, 1, d)

    p_t4 = train_diag_p(sig_x, sig_w, sigma_eps, n_tr, {4: 1.0}, steps=650, B_train=64, lr=0.04, seed=77)
    p_t16 = train_diag_p(sig_x, sig_w, sigma_eps, n_tr, {16: 1.0}, steps=650, B_train=64, lr=0.04, seed=77)

    interventions = [
        ("Baseline Fixed T=4 (no fix)", p_t4, 0.0),
        ("T=4 + Step Decay (gamma=0.2)", p_t4, 0.2),
        ("T=4 + Step Decay (gamma=0.5)", p_t4, 0.5),
        ("T=4 + Step Decay (gamma=1.0)", p_t4, 1.0),
    ]
    for lam_reg in [0.005, 0.02, 0.05]:
        p_reg = train_diag_p(sig_x, sig_w, sigma_eps, n_tr, {4: 1.0}, steps=650, B_train=64, lr=0.04, seed=77, tail_reg_lam=lam_reg, tail_floor=1.2)
        interventions.append((f"T=4 + TailReg(lam={lam_reg})", p_reg, 0.0))
    interventions.append(("Reference Fixed T=16", p_t16, 0.0))

    for iname, p_m, gamma in interventions:
        ri, _ = eval_diag_p(p_m, X_by_n[20], sig_x, sig_w, sigma_eps, T_eval, step_decay_gamma=gamma)
        rf, _ = eval_diag_p(p_m, X_flat, sig_x_flat, sig_w_flat, sigma_eps, T_eval, step_decay_gamma=gamma)
        rn, _ = eval_diag_p(p_m, X_by_n[160], sig_x, sig_w, sigma_eps, T_eval, step_decay_gamma=gamma)
        rf_o = min(rf[t][0] for t in T_eval)
        rn_o = min(rn[t][0] for t in T_eval)
        r10 = effective_rank_tail(p_m * sig_x, 10)
        rec = {
            "ID_T4": ri[4][0], "ID_T64": ri[64][0], "ID_T128": ri[128][0],
            "Flat_Orc": rf_o, "n160_Orc": rn_o, "R10": r10,
        }
        results["interventions"][iname] = rec
        print(
            f"  {iname:<30} | ID T4={ri[4][0]:.4f} T64={ri[64][0]:.4f} T128={ri[128][0]:.4f} | "
            f"FlatOrc={rf_o:.4f} | n160Orc={rn_o:.4f} | R10={r10:4.1f}",
            flush=True,
        )

    out_dir = os.environ.get("RESULTS_DIR", "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "linear_diagonal_suite.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nLinear diagonal suite finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_suite()
