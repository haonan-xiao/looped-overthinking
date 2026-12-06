"""
Free-matrix one-layer linear looped attention (P = W_K^T W_Q), 5 seeds.

Trains Fixed T_train in {2, 4, 8, 16}, randomized depth Unif[1..16] and an unlooped 4-layer baseline
on d=100, alpha=1.5 power-law regression, and reports in-distribution risk at T_test in {2, 4, 64},
noiseless risk, flat-spectrum and long-context oracle risk (Table 1).
"""
import json
import os
import time
import numpy as np
import torch


def run_attn_seed(mode, seed, n_tr=20, d=100, sigma_eps=0.5, steps=1500):
    sig_x_tr = torch.arange(1, d + 1, dtype=torch.float32) ** (-1.5)
    sqrt_sx_tr = torch.sqrt(sig_x_tr)
    sig_w_tr = torch.ones(d, dtype=torch.float32) / sig_x_tr.sum()
    sqrt_sw_tr = torch.sqrt(sig_w_tr)

    sig_x_flat = torch.arange(1, d + 1, dtype=torch.float32) ** (-1.0)
    sqrt_sx_flat = torch.sqrt(sig_x_flat)
    sig_w_flat = torch.ones(d, dtype=torch.float32) / sig_x_flat.sum()
    sqrt_sw_flat = torch.sqrt(sig_w_flat)

    def sample_batch(B, n, sqrt_sx, sqrt_sw, sigma_e, gen):
        X = torch.randn(B, n, d, generator=gen) * sqrt_sx.view(1, 1, d)
        xq = torch.randn(B, 1, d, generator=gen) * sqrt_sx.view(1, 1, d)
        w = torch.randn(B, d, 1, generator=gen) * sqrt_sw.view(1, d, 1)
        y = torch.bmm(X, w) + sigma_e * torch.randn(B, n, 1, generator=gen)
        yq = torch.bmm(xq, w).squeeze(-1).squeeze(-1)
        return X, y, xq, yq

    gen = torch.Generator().manual_seed(seed)
    scale = float(np.sqrt(0.3 / (sig_x_tr.max().item() + sig_x_tr.sum().item() / n_tr))) / np.sqrt(d)
    is_unl = mode[0] == "unlooped"

    if is_unl:
        T_tr = mode[1]
        WQs = [(torch.randn(d, d, generator=gen) * scale).requires_grad_(True) for _ in range(T_tr)]
        WKs = [(torch.randn(d, d, generator=gen) * scale).requires_grad_(True) for _ in range(T_tr)]
        params = WQs + WKs
        T_weights = {T_tr: 1.0}
    else:
        WQ = (torch.randn(d, d, generator=gen) * scale).requires_grad_(True)
        WK = (torch.randn(d, d, generator=gen) * scale).requires_grad_(True)
        params = [WQ, WK]
        if mode[0] == "fixed":
            T_weights = {mode[1]: 1.0}
        elif mode[0] == "random_unif":
            T_weights = {t: 1.0 / mode[1] for t in range(1, mode[1] + 1)}
        else:
            raw = {t: mode[1] * ((1.0 - mode[1]) ** (t - 1)) for t in range(1, mode[2] + 1)}
            s = sum(raw.values())
            T_weights = {t: v / s for t, v in raw.items()}

    max_T = max(T_weights.keys())
    opt = torch.optim.Adam(params, lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    for _ in range(steps):
        X, y, xq, yq = sample_batch(128, n_tr, sqrt_sx_tr, sqrt_sw_tr, sigma_eps, gen)
        r = y
        pred = torch.zeros(X.shape[0], 1, 1)
        loss = 0.0
        if is_unl:
            for ti in range(max_T):
                Pt = WKs[ti].T @ WQs[ti]
                Kt = torch.bmm(X @ Pt, X.transpose(1, 2)) / n_tr
                kqt = torch.bmm(xq @ Pt, X.transpose(1, 2)) / n_tr
                pred = pred + torch.bmm(kqt, r)
                r = r - torch.bmm(Kt, r)
            loss = ((pred.squeeze(-1).squeeze(-1) - yq) ** 2).mean()
        else:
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
    ev_fl = sample_batch(512, n_tr, sqrt_sx_flat, sqrt_sw_flat, 0.5, g_ev)
    ev_hi = sample_batch(512, n_tr, sqrt_sx_tr, sqrt_sw_tr, 0.1, g_ev)
    ev_n80 = sample_batch(256, 80, sqrt_sx_tr, sqrt_sw_tr, 0.5, g_ev)

    T_list = list(range(1, mode[1] + 1)) if is_unl else [1, 2, 4, 8, 16, 32, 64]

    with torch.no_grad():
        def eval_ds(ds):
            X, y, xq, yq = ds
            ne = X.shape[1]
            r = y.clone()
            pred = torch.zeros(X.shape[0], 1, 1)
            res = {}
            if is_unl:
                for ti in range(mode[1]):
                    Pt = WKs[ti].T @ WQs[ti]
                    pred = pred + torch.bmm(torch.bmm(xq @ Pt, X.transpose(1, 2)) / ne, r)
                    r = r - torch.bmm(torch.bmm(X @ Pt, X.transpose(1, 2)) / ne, r)
                    res[ti + 1] = ((pred.squeeze(-1).squeeze(-1) - yq) ** 2).mean().item()
            else:
                P = WK.T @ WQ
                K = torch.bmm(X @ P, X.transpose(1, 2)) / ne
                kq = torch.bmm(xq @ P, X.transpose(1, 2)) / ne
                for t in range(1, max(T_list) + 1):
                    pred = pred + torch.bmm(kq, r)
                    r = r - torch.bmm(K, r)
                    if t in T_list:
                        res[t] = ((pred.squeeze(-1).squeeze(-1) - yq) ** 2).mean().item()
            return res

        rn, rc, rfl, rhi, rn80 = eval_ds(ev_n), eval_ds(ev_c), eval_ds(ev_fl), eval_ds(ev_hi), eval_ds(ev_n80)
        return {
            "id_T2": rn.get(2, float("nan")),
            "id_T4": rn.get(4, float("nan")),
            "id_T64": rn.get(64, float("nan")),
            "clean_T64": rc.get(64, float("nan")),
            "flat_orc": min(rfl.values()),
            "hisnr_orc": min(rhi.values()),
            "n80_orc": min(rn80.values()),
        }


def main():
    t0 = time.time()
    out_dir = os.environ.get("RESULTS_DIR", "results")
    os.makedirs(out_dir, exist_ok=True)
    configs = [
        ("Fixed T=2", ("fixed", 2)),
        ("Fixed T=4", ("fixed", 4)),
        ("Fixed T=8", ("fixed", 8)),
        ("Fixed T=16", ("fixed", 16)),
        ("Rand Unif[1..16]", ("random_unif", 16)),
        ("Rand Geom(m=4)", ("random_geom", 0.25, 16)),
        ("Unlooped T=4", ("unlooped", 4)),
    ]
    out = {}
    for name, mode in configs:
        runs = [run_attn_seed(mode, 1000 * s + 31) for s in range(5)]
        agg = {}
        for k in ["id_T2", "id_T4", "id_T64", "clean_T64", "flat_orc", "hisnr_orc", "n80_orc"]:
            vals = [r[k] for r in runs if np.isfinite(r[k])]
            agg[k] = [float(np.mean(vals)), float(np.std(vals))] if vals else [float("nan"), float("nan")]
        out[name] = agg
        print(
            f"{name:<18} | T2={agg['id_T2'][0]:.4f}+-{agg['id_T2'][1]:.4f} | T4={agg['id_T4'][0]:.4f}+-{agg['id_T4'][1]:.4f} | "
            f"N64={agg['id_T64'][0]:.4f}+-{agg['id_T64'][1]:.4f} | C64={agg['clean_T64'][0]:.4f} | "
            f"Fl={agg['flat_orc'][0]:.4f} | n80={agg['n80_orc'][0]:.4f}",
            flush=True,
        )
    with open(os.path.join(out_dir, "linear_attention_full_matrix.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nLinear attention finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
