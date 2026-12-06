"""
Learned preconditioner spectra under P >= 0 and the causal tail graft (Fig. 1 spectra, Fig. 3 graft panel).

Setting: diagonal preconditioner, d=100, alpha=1.5, n_train=20, sigma=0.5. P >= 0 is enforced by
projected Adam. Three preconditioners are compared:
  * P*(1): the closed-form T_train=1 optimum, n / ((n+1) lambda_j + tau + nu), with
    tau = sum_j lambda_j and nu = sigma^2 / sigma_beta^2;
  * P(T_train=2) and P(T_train=16), trained with projected Adam.
Causal tail graft: keep the coordinates that the T_train=2 model retains, and replace only its zeroed
tail coordinates by those of 0.5 P*(1). The factor 0.5 keeps lambda_max(K) < 2 for multi-step iteration
without changing the relative spectrum. The script reports the two-step risk L(T_test=2) and the limiting
risk L_inf (T_test = LIMIT_T) of the pruned model, the grafted model and the control 0.5 P*(1),
averaged over the prompts whose iteration is stable (0 <= eig(K) < 2).
Writes RESULTS_DIR/nonneg_tail_graft.json.
"""
import json
import os
import time

import numpy as np
import torch

from linear_diagonal_suite import eval_diag_p, train_diag_p

torch.set_default_dtype(torch.float64)

D, N_TR, SIGMA = 100, 20, 0.5
STEPS = int(os.environ.get("STEPS", "650"))
N_PROMPTS = 300
LIMIT_T = 4096
SEED = 77


def stable_risk(p, X, sig_x, sig_w, T):
    """Mean risk at depth T over prompts with 0 <= eig(K) < 2, plus the stable fraction."""
    B, n, d = X.shape
    K = torch.bmm(X * p.view(1, 1, d), X.transpose(1, 2)) / n
    ev = torch.linalg.eigvalsh(K)
    ok = (ev[:, 0] >= 0.0) & (ev[:, -1] < 2.0)
    if not ok.any():
        return float("nan"), 0.0
    r, _ = eval_diag_p(p, X[ok], sig_x, sig_w, SIGMA, [T])
    return r[T][0], float(ok.double().mean().item())


def main():
    t0 = time.time()
    sig_x = torch.arange(1, D + 1, dtype=torch.float64) ** (-1.5)
    sig_w = torch.ones(D) / sig_x.sum()
    tau = sig_x.sum().item()
    nu = SIGMA ** 2 / (1.0 / tau)
    p1 = N_TR / ((N_TR + 1) * sig_x + tau + nu)
    p1_half = 0.5 * p1

    p2 = train_diag_p(sig_x, sig_w, SIGMA, N_TR, {2: 1.0}, steps=STEPS, seed=SEED, nonneg=True)
    p16 = train_diag_p(sig_x, sig_w, SIGMA, N_TR, {16: 1.0}, steps=STEPS, seed=SEED, nonneg=True)
    zero = p2 <= 1e-8
    grafted = torch.where(zero, p1_half, p2)

    g = torch.Generator().manual_seed(2024)
    X = torch.randn(N_PROMPTS, N_TR, D, generator=g) * torch.sqrt(sig_x).view(1, 1, D)
    results = {
        "lam": sig_x.tolist(),
        "p1_lam": (p1 * sig_x).tolist(),
        "p2_lam": (p2 * sig_x).tolist(),
        "p16_lam": (p16 * sig_x).tolist(),
        "p2_zeros": int(zero.sum().item()),
        "p16_zeros": int((p16 <= 1e-8).sum().item()),
        "graft": {},
    }
    for name, p in [("pruned", p2), ("grafted", grafted), ("control", p1_half)]:
        l2, frac2 = stable_risk(p, X, sig_x, sig_w, 2)
        linf, frac_inf = stable_risk(p, X, sig_x, sig_w, LIMIT_T)
        results["graft"][name] = {"L_T2": l2, "L_inf": linf, "stable_fraction": frac_inf}
        print(f"{name:8s} L(T=2)={l2:.3f}  L_inf={linf:.3f}  stable={frac_inf:.3f}", flush=True)
    print(f"zeroed coordinates: T_train=2 -> {results['p2_zeros']}, T_train=16 -> {results['p16_zeros']}")

    out_dir = os.environ.get("RESULTS_DIR", "results")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "nonneg_tail_graft.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"done in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
