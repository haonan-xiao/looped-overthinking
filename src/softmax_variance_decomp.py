"""
Exact paired conditional label-noise variance decomposition on nonlinear softmax
looped Transformers (d=64, alpha=1.5, n_train=20, 3 seeds).

For each fixed prompt z = (X, beta, x_q) with noiseless context labels y* = X beta,
draws K=32 independent Gaussian label-noise vectors eps^(b) ~ N(0, sigma^2 I_n)
(sigma = 0.5) and computes the exact unbiased law-of-total-variance decomposition:

    E[(f_T(X, y* + eps, x_q) - y_q*)^2]
      = E[(E_eps[f_T | z] - y_q*)^2] + E[Var_eps(f_T | z)].

Compares exact Var_eps against the linearized Jacobian prediction sigma^2 J(T)
across Fixed T=4, Fixed T=8, and Rand Unif[1..16] over n_test in {10, 20, 40, 60}.
"""
import json
import os
import time
import numpy as np
import torch

from softmax_context_depth import forward_with_drift, train_model


def sample_clean_prompts(B, n, d, sig_x, sig_w, gen, device):
    X = torch.randn(B, n, d, generator=gen, device=device) * torch.sqrt(sig_x).view(1, 1, d)
    xq = torch.randn(B, 1, d, generator=gen, device=device) * torch.sqrt(sig_x).view(1, 1, d)
    beta = torch.randn(B, d, 1, generator=gen, device=device) * torch.sqrt(sig_w).view(1, d, 1)
    y_clean = torch.bmm(X, beta).squeeze(-1)
    yq = torch.bmm(xq, beta).squeeze(-1).squeeze(-1)
    return X, xq.squeeze(1), y_clean, yq


def pack_tokens(X, xq, y):
    B, n, d = X.shape
    tok = torch.zeros(B, n + 1, d + 1, device=X.device, dtype=X.dtype)
    tok[:, :n, :d] = X
    tok[:, :n, d] = y
    tok[:, n, :d] = xq
    return tok


def eval_paired_decomposition(
    model,
    sig_x,
    sig_w,
    device,
    n_list=(10, 20, 40, 60),
    T_list=(4, 8, 16, 32, 64),
    B_eval=256,
    K_noise=32,
    sigma_eps=0.5,
    chunk_B=32,
):
    model.eval()
    d = len(sig_x)
    grid = {}

    for n_ev in n_list:
        ev_gen = torch.Generator(device=device).manual_seed(11000 + n_ev)
        X, xq, y_clean, yq = sample_clean_prompts(B_eval, n_ev, d, sig_x, sig_w, ev_gen, device)
        eps = sigma_eps * torch.randn(B_eval, K_noise, n_ev, generator=ev_gen, device=device)

        tok_clean = pack_tokens(X, xq, y_clean)
        with torch.no_grad():
            preds_clean, _ = forward_with_drift(model, tok_clean, T_list)

        preds_noisy = {T: torch.empty(B_eval, K_noise, device=device) for T in T_list}
        drift_sum = 0.0
        n_chunks = 0
        with torch.no_grad():
            for start in range(0, B_eval, chunk_B):
                end = min(start + chunk_B, B_eval)
                bc = end - start
                X_rep = X[start:end].unsqueeze(1).expand(bc, K_noise, n_ev, d).reshape(bc * K_noise, n_ev, d)
                xq_rep = xq[start:end].unsqueeze(1).expand(bc, K_noise, d).reshape(bc * K_noise, d)
                y_rep = (y_clean[start:end].unsqueeze(1) + eps[start:end]).reshape(bc * K_noise, n_ev)
                tok_rep = pack_tokens(X_rep, xq_rep, y_rep)
                p_chunk, drift_c = forward_with_drift(model, tok_rep, T_list)
                drift_sum += drift_c * bc
                n_chunks += bc
                for T in T_list:
                    preds_noisy[T][start:end] = p_chunk[T].view(bc, K_noise)

        row = {"step_drift_T63": float(drift_sum / n_chunks), "per_T": {}}
        tok_noisy_j = pack_tokens(X[:128], xq[:128], y_clean[:128] + eps[:128, 0, :])
        tok_clean_j = tok_clean[:128]

        for T in T_list:
            Y = preds_noisy[T]
            Y_bar = Y.mean(dim=1)
            var_i = Y.var(dim=1, unbiased=True)
            mse_total_i = ((Y - yq.unsqueeze(1)) ** 2).mean(dim=1)
            cond_mean_err_i = (Y_bar - yq) ** 2 - var_i / K_noise

            p_c = preds_clean[T]
            mse_clean_i = (p_c - yq) ** 2
            mean_shift_l2_i = (Y_bar - p_c) ** 2 - var_i / K_noise

            mse_total = float(mse_total_i.mean().item())
            cond_mean_err = float(cond_mean_err_i.mean().item())
            var_eps = float(var_i.mean().item())
            mse_clean = float(mse_clean_i.mean().item())
            mean_shift_l2 = float(mean_shift_l2_i.mean().item())
            identity_err = abs((cond_mean_err + var_eps) - mse_total)

            t_in_n = tok_noisy_j.detach().clone().requires_grad_(True)
            p_in_n, _ = model.forward_steps(t_in_n, [T])[T]
            g_n = torch.autograd.grad(p_in_n.sum(), t_in_n)[0][:, :n_ev, d]
            J_noisy = float((g_n ** 2).sum(dim=1).mean().item())

            t_in_c = tok_clean_j.detach().clone().requires_grad_(True)
            p_in_c, _ = model.forward_steps(t_in_c, [T])[T]
            g_c = torch.autograd.grad(p_in_c.sum(), t_in_c)[0][:, :n_ev, d]
            J_clean = float((g_c ** 2).sum(dim=1).mean().item())

            s2_Jn = (sigma_eps ** 2) * J_noisy
            s2_Jc = (sigma_eps ** 2) * J_clean

            row["per_T"][str(T)] = {
                "mse_total": mse_total,
                "cond_mean_err": cond_mean_err,
                "var_eps": var_eps,
                "mse_clean_paired": mse_clean,
                "mean_shift_l2": mean_shift_l2,
                "J_noisy": J_noisy,
                "J_clean": J_clean,
                "sigma2_J_noisy": s2_Jn,
                "sigma2_J_clean": s2_Jc,
                "var_to_sigma2J_noisy": float(var_eps / max(s2_Jn, 1e-12)),
                "var_to_sigma2J_clean": float(var_eps / max(s2_Jc, 1e-12)),
                "identity_err": identity_err,
            }

        p4 = row["per_T"]["4"]
        p64 = row["per_T"]["64"]
        d_mse = p64["mse_total"] - p4["mse_total"]
        d_var = p64["var_eps"] - p4["var_eps"]
        d_cme = p64["cond_mean_err"] - p4["cond_mean_err"]
        row["delta_4_to_64"] = {
            "d_mse": d_mse,
            "d_cond_mean_err": d_cme,
            "d_var_eps": d_var,
            "var_share_of_d_mse": float(d_var / d_mse) if abs(d_mse) > 1e-9 else float("nan"),
        }
        grid[str(n_ev)] = row

    return {"grid": grid}


def summarize_runs(runs, n_list=(10, 20, 40, 60), T_list=(4, 8, 16, 32, 64)):
    keys = (
        "mse_total",
        "cond_mean_err",
        "var_eps",
        "mse_clean_paired",
        "mean_shift_l2",
        "J_noisy",
        "J_clean",
        "sigma2_J_noisy",
        "sigma2_J_clean",
        "var_to_sigma2J_noisy",
        "var_to_sigma2J_clean",
        "identity_err",
    )
    summ = {"grid": {}}
    for n_ev in n_list:
        nk = str(n_ev)
        summ["grid"][nk] = {
            "step_drift_T63": [
                float(np.mean([r["grid"][nk]["step_drift_T63"] for r in runs])),
                float(np.std([r["grid"][nk]["step_drift_T63"] for r in runs])),
            ],
            "delta_4_to_64": {},
            "per_T": {},
        }
        for dk in ("d_mse", "d_cond_mean_err", "d_var_eps", "var_share_of_d_mse"):
            vals = [r["grid"][nk]["delta_4_to_64"][dk] for r in runs]
            summ["grid"][nk]["delta_4_to_64"][dk] = [float(np.mean(vals)), float(np.std(vals))]
        for T in T_list:
            tk = str(T)
            row = {}
            for k in keys:
                vals = [r["grid"][nk]["per_T"][tk][k] for r in runs]
                row[k] = [float(np.mean(vals)), float(np.std(vals))]
            summ["grid"][nk]["per_T"][tk] = row
    return summ


if __name__ == "__main__":
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.environ.get("RESULTS_DIR", os.environ.get("OUT_DIR", "results"))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "softmax_variance_decomp.json")

    configs = [
        ("Fixed T=4", dict(mode=4, tail_reg_lam=0.0)),
        ("Fixed T=8", dict(mode=8, tail_reg_lam=0.0)),
        ("Rand Unif[1..16]", dict(mode="unif16", tail_reg_lam=0.0)),
    ]

    results = {
        "meta": {
            "d": 64,
            "n_train": 20,
            "alpha": 1.5,
            "steps": 4000,
            "batch_size": 256,
            "seeds": [0, 1, 2],
            "B_eval": 256,
            "K_noise": 32,
            "sigma_eps": 0.5,
        },
        "regimes": {},
    }

    for name, kw in configs:
        t1 = time.time()
        runs = []
        for sd in (0, 1, 2):
            m, sig_x, sig_w = train_model(seed=sd, device=device, **kw)
            runs.append(eval_paired_decomposition(m, sig_x, sig_w, device))
        summ = summarize_runs(runs)
        results["regimes"][name] = {"summary": summ, "runs": runs}
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Finished {name} in {time.time() - t1:.1f}s", flush=True)

    print(f"ALL DONE in {time.time() - t0:.1f}s -> {out_path}", flush=True)
