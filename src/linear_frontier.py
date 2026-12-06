"""
Five-seed linear-regression data for the extrapolation grid, the speed-extrapolation frontier and
the step-size-decay comparison (Figs. 2 and 3, App. step-decay figure).

Diagonal preconditioners are trained with exact analytical expectations over (beta, eps) on
d=100, alpha=1.5, n_train=20, sigma=0.5, and evaluated with the exact bias-variance formulas.
  grid_2d       : mean test risk over seeds on the (n_test x T_test) grid
  frontier      : two-step in-distribution risk versus the best-depth risk at n_test=160, per training regime
  interventions : test-time step-size decay versus training at T_train=16, relative to Fixed T=4
Writes RESULTS_DIR/linear_frontier.json. SEEDS (environment variable, default 5) sets the number of seeds
and STEPS (default 650) the number of Adam steps per model.
"""
import json
import os
import time

import numpy as np
import torch

from linear_diagonal_suite import eval_diag_p, train_diag_p

torch.set_default_dtype(torch.float64)

D, N_TR, SIGMA = 100, 20, 0.5
T_EVAL = [1, 2, 4, 8, 16, 32, 64]
N_GRID = [10, 20, 40, 80, 160]
N_SEEDS = int(os.environ.get("SEEDS", "5"))
STEPS = int(os.environ.get("STEPS", "650"))


def unlooped_risk(ps, X, sig_x, sig_w, sigma_eps, t_list):
    """Risk of an unlooped stack w_{t+1} = w_t - (1/n) P_t X^T (X w_t - y), one independent P_t per layer."""
    B, n, d = X.shape
    eye_d = torch.eye(d).unsqueeze(0)
    eye_n = torch.eye(n).unsqueeze(0)
    M = torch.zeros(B, d, n)
    out = {}
    for t, p_t in enumerate(ps, start=1):
        M = M + torch.bmm(X.transpose(1, 2) * p_t.view(1, d, 1) / n, eye_n - torch.bmm(X, M))
        if t in t_list:
            A = torch.bmm(M, X) - eye_d
            bias = ((A ** 2) * sig_x.view(1, d, 1) * sig_w.view(1, 1, d)).sum(dim=(1, 2)).mean().item()
            var = (sigma_eps ** 2) * ((M ** 2) * sig_x.view(1, d, 1)).sum(dim=(1, 2)).mean().item()
            out[t] = bias + var
    return out


def train_unlooped(sig_x, sig_w, n, n_layers, steps, seed, B=64, lr=0.04):
    g = torch.Generator().manual_seed(seed)
    d = len(sig_x)
    init = 0.4 / (sig_x.max().item() + sig_x.sum().item() / n)
    ps = [torch.full((d,), init, requires_grad=True) for _ in range(n_layers)]
    opt = torch.optim.Adam(ps, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-3)
    eye_d, eye_n = torch.eye(d).unsqueeze(0), torch.eye(n).unsqueeze(0)
    for _ in range(steps):
        X = torch.randn(B, n, d, generator=g) * torch.sqrt(sig_x).view(1, 1, d)
        M = torch.zeros(B, d, n)
        for p_t in ps:
            M = M + torch.bmm(X.transpose(1, 2) * p_t.view(1, d, 1) / n, eye_n - torch.bmm(X, M))
        A = torch.bmm(M, X) - eye_d
        loss = ((A ** 2) * sig_x.view(1, d, 1) * sig_w.view(1, 1, d)).sum(dim=(1, 2)).mean() \
            + (SIGMA ** 2) * ((M ** 2) * sig_x.view(1, d, 1)).sum(dim=(1, 2)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 5.0)
        opt.step()
        sched.step()
    return [p.detach() for p in ps]


def mean_std(v):
    return [float(np.mean(v)), float(np.std(v))]


def main():
    t0 = time.time()
    sig_x = torch.arange(1, D + 1, dtype=torch.float64) ** (-1.5)
    sig_w = torch.ones(D) / sig_x.sum()
    seeds = list(range(N_SEEDS))
    g_ev = torch.Generator().manual_seed(4242)
    X_by_n = {n: torch.randn(100 if n <= 80 else 60, n, D, generator=g_ev) * torch.sqrt(sig_x).view(1, 1, D) for n in N_GRID}

    regimes = [
        ("Fixed T=2", {2: 1.0}),
        ("Fixed T=4", {4: 1.0}),
        ("Fixed T=8", {8: 1.0}),
        ("Fixed T=16", {16: 1.0}),
        ("Rand Unif[1..16]", {t: 1.0 / 16.0 for t in range(1, 17)}),
    ]
    results = {"seeds": seeds, "grid_2d": {}, "frontier": {}, "interventions": {}}
    models = {}
    for name, tw in regimes:
        models[name] = [train_diag_p(sig_x, sig_w, SIGMA, N_TR, tw, steps=STEPS, seed=s) for s in seeds]
        print(f"trained {name} ({time.time() - t0:.0f}s)", flush=True)

    def risks(p, n, gamma=0.0):
        r, _ = eval_diag_p(p, X_by_n[n], sig_x, sig_w, SIGMA, T_EVAL, step_decay_gamma=gamma)
        return {t: r[t][0] for t in T_EVAL}

    # Extrapolation grid
    for name in ("Fixed T=4", "Fixed T=16"):
        per_seed = [{n: risks(p, n) for n in N_GRID} for p in models[name]]
        results["grid_2d"][name] = {
            str(n): {str(t): float(np.mean([r[n][t] for r in per_seed])) for t in T_EVAL} for n in N_GRID
        }

    # Frontier
    for name, _ in regimes:
        id2, best160 = [], []
        for p in models[name]:
            id2.append(risks(p, 20)[2])
            best160.append(min(risks(p, 160).values()))
        results["frontier"][name] = {"id_T2": mean_std(id2), "n160_best": mean_std(best160)}
    id2, id20, best160 = [], [], []
    for s in seeds:
        ps = train_unlooped(sig_x, sig_w, N_TR, 4, STEPS, s)
        r20 = unlooped_risk(ps, X_by_n[20], sig_x, sig_w, SIGMA, [2, 4])
        id2.append(r20[2])
        id20.append(r20[4])
        best160.append(min(unlooped_risk(ps, X_by_n[160], sig_x, sig_w, SIGMA, [1, 2, 3, 4]).values()))
    results["frontier"]["Unlooped L=4"] = {"id_T2": mean_std(id2), "id_n20": mean_std(id20),
                                       "n160_best": mean_std(best160)}

    # Interventions relative to Fixed T=4
    for label, name, gamma in [("Baseline T=4", "Fixed T=4", 0.0), ("Decay 0.2", "Fixed T=4", 0.2),
                               ("Decay 0.5", "Fixed T=4", 0.5), ("Decay 1.0", "Fixed T=4", 1.0),
                               ("Fixed T=16", "Fixed T=16", 0.0)]:
        id64, best160 = [], []
        for p in models[name]:
            id64.append(risks(p, 20, gamma)[64])
            best160.append(min(risks(p, 160, gamma).values()))
        results["interventions"][label] = {"ID_T64": mean_std(id64), "n160_best": mean_std(best160)}

    os.makedirs(os.environ.get("RESULTS_DIR", "results"), exist_ok=True)
    out = os.path.join(os.environ.get("RESULTS_DIR", "results"), "linear_frontier.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"done in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
