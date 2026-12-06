"""
Non-Gaussian real-feature regression on scikit-learn Digits (1,797 images, d=64).

Checks that the regression findings do not depend on Gaussian covariates: context covariates are
drawn from the Digits pixel features, targets are synthetic linear functions, and both
full-matrix linear looped attention and Input-Injected Post-Norm softmax Transformers are
trained with 3 seeds. The script prints the empirical spectrum, the fitted power-law exponent,
the excess kurtosis and the raw tail effective rank R_10 before training.
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits


def load_real_feature_pools():
    pools = {}
    # Pool 1: Real Handwritten Digit Images (1797 x 64, always offline)
    X_dig = load_digits().data.astype(np.float64)
    X_dig = X_dig - X_dig.mean(axis=0, keepdims=True)
    # Normalize total variance trace(Sigma) = 1.0 (matches synthetic scaling scale)
    cov_d = (X_dig.T @ X_dig) / len(X_dig)
    X_dig = X_dig / np.sqrt(np.trace(cov_d) + 1e-12)
    # Rotate into PCA basis ONLY for diagnostic spectrum printing (keep original pixel basis for training!)
    pools["RealImages_Digits64"] = X_dig

    return pools


def inspect_spectrum(name, X_np):
    N, d = X_np.shape
    cov = (X_np.T @ X_np) / N
    evals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    evals_pos = np.clip(evals, 1e-12, None)
    # Fit power-law alpha on indices 1..min(d, 50)
    idx = np.arange(1, min(d, 50) + 1, dtype=np.float64)
    slope, _ = np.polyfit(np.log(idx), np.log(evals_pos[:len(idx)]), 1)
    alpha_hat = -slope
    tail = evals_pos[10:]
    R10 = (tail.sum() ** 2) / max((tail ** 2).sum(), 1e-24)
    # Excess kurtosis along top-10 PCs to quantify non-Gaussianity
    _, evecs = np.linalg.eigh(cov)
    Z = X_np @ evecs[:, -10:]
    Z_std = Z / (Z.std(axis=0, keepdims=True) + 1e-12)
    ex_kurt = float(np.mean(np.mean(Z_std ** 4, axis=0) - 3.0))
    info = {
        "N": N, "d": d, "alpha_hat": float(alpha_hat), "R10_raw": float(R10),
        "excess_kurtosis_top10": ex_kurt,
        "top5_evals": [float(v) for v in evals_pos[:5]],
    }
    print(f"\n[{name}] N={N}, d={d} | alpha_hat={alpha_hat:.2f} | raw R_10={R10:.1f} | top-10 excess kurtosis={ex_kurt:.2f}", flush=True)
    return info


# --- Level 2: Free-Matrix 1-Layer Linear Looped Attention on Real Feature Pool ---
def run_level2_real(X_pool_t, device, n_tr=20, sigma_eps=0.5, steps=1500):
    N, d = X_pool_t.shape
    sig_w = 1.0  # since trace(Sigma_X) = 1.0, E[(x^T w)^2] = 1.0 when w ~ N(0, I_d)

    def sample_batch(B, n, sigma_e, gen):
        idx = torch.randint(0, N, (B, n + 1), generator=gen, device=device)
        X_all = X_pool_t[idx]  # (B, n+1, d)
        X, xq = X_all[:, :n, :], X_all[:, n:n+1, :]
        w = torch.randn(B, d, 1, generator=gen, device=device)
        y = torch.bmm(X, w) + sigma_e * torch.randn(B, n, 1, generator=gen, device=device)
        yq = torch.bmm(xq, w).squeeze(-1).squeeze(-1)
        return X, y, xq, yq

    configs = [
        ("Fixed T=2", ("fixed", 2)),
        ("Fixed T=4", ("fixed", 4)),
        ("Fixed T=8", ("fixed", 8)),
        ("Fixed T=16", ("fixed", 16)),
        ("Rand Unif[1..16]", ("random_unif", 16)),
        ("Unlooped T=4", ("unlooped", 4)),
    ]
    results = {}
    print("  -- Level 2: Free-Matrix 1-Layer Linear Looped Attention (3 seeds) --", flush=True)
    for cname, mode in configs:
        runs = []
        is_unl = mode[0] == "unlooped"
        for s in range(3):
            gen = torch.Generator(device=device).manual_seed(500 * s + 11)
            scale = 0.3 / np.sqrt(d)
            if is_unl:
                T_tr = mode[1]
                WQs = [(torch.randn(d, d, generator=gen, device=device) * scale).requires_grad_(True) for _ in range(T_tr)]
                WKs = [(torch.randn(d, d, generator=gen, device=device) * scale).requires_grad_(True) for _ in range(T_tr)]
                params = WQs + WKs
                T_weights = {T_tr: 1.0}
            else:
                WQ = (torch.randn(d, d, generator=gen, device=device) * scale).requires_grad_(True)
                WK = (torch.randn(d, d, generator=gen, device=device) * scale).requires_grad_(True)
                params = [WQ, WK]
                T_weights = {mode[1]: 1.0} if mode[0] == "fixed" else {t: 1.0 / mode[1] for t in range(1, mode[1] + 1)}

            max_T = max(T_weights.keys())
            opt = torch.optim.Adam(params, lr=3e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
            for _ in range(steps):
                X, y, xq, yq = sample_batch(128, n_tr, sigma_eps, gen)
                r = y
                pred = torch.zeros(X.shape[0], 1, 1, device=device)
                loss = 0.0
                if is_unl:
                    for ti in range(max_T):
                        Pt = WKs[ti].T @ WQs[ti]
                        pred = pred + torch.bmm(torch.bmm(xq @ Pt, X.transpose(1, 2)) / n_tr, r)
                        r = r - torch.bmm(torch.bmm(X @ Pt, X.transpose(1, 2)) / n_tr, r)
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

            g_ev = torch.Generator(device=device).manual_seed(9999)
            ev_n = sample_batch(512, n_tr, 0.5, g_ev)
            g_ev0 = torch.Generator(device=device).manual_seed(9999)
            ev_c = sample_batch(512, n_tr, 0.0, g_ev0)
            ev_n80 = sample_batch(256, 80, 0.5, g_ev)
            T_list = list(range(1, mode[1] + 1)) if is_unl else [1, 2, 4, 8, 16, 32, 64]

            with torch.no_grad():
                def eval_ds(ds):
                    X, y, xq, yq = ds
                    ne = X.shape[1]
                    r = y.clone()
                    pred = torch.zeros(X.shape[0], 1, 1, device=device)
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

                rn, rc, rn80 = eval_ds(ev_n), eval_ds(ev_c), eval_ds(ev_n80)
                runs.append({
                    "T2": rn.get(2, float("nan")), "T4": rn.get(4, float("nan")),
                    "N64": rn.get(64, float("nan")), "C64": rc.get(64, float("nan")),
                    "n80_orc": min(rn80.values()),
                })
        agg = {k: [float(np.mean([r[k] for r in runs if np.isfinite(r[k])])), float(np.std([r[k] for r in runs if np.isfinite(r[k])]))] if any(np.isfinite(r[k]) for r in runs) else [float("nan"), float("nan")] for k in ["T2", "T4", "N64", "C64", "n80_orc"]}
        results[cname] = agg
        print(f"    {cname:<17} | T2={agg['T2'][0]:.3f} T4={agg['T4'][0]:.3f} | N64={agg['N64'][0]:.3f}+-{agg['N64'][1]:.3f} | C64={agg['C64'][0]:.3f} | n80={agg['n80_orc'][0]:.3f}", flush=True)
    return results


# --- Level 3: Stabilized Softmax Looped Transformer on Real Feature Pool ---
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt() * self.weight


class StableLoopedNet(nn.Module):
    def __init__(self, d_in: int, d_model: int = 128, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.in_proj = nn.Linear(d_in + 1, d_model)
        self.in_norm = RMSNorm(d_model)
        self.recall_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2, bias=False)
        self.fc2 = nn.Linear(d_model * 2, d_model, bias=False)
        self.outer_norm = RMSNorm(d_model)
        self.out_head = nn.Linear(d_model, 1)

    def forward_steps(self, tokens: torch.Tensor, T_list):
        B, L, _ = tokens.shape
        mask = torch.zeros(1, 1, L, L, device=tokens.device)
        mask[:, :, :, L - 1] = float("-inf")
        h0 = self.in_norm(self.in_proj(tokens))
        h = torch.zeros_like(h0)
        out = {}
        for t in range(1, max(T_list) + 1):
            u = self.recall_proj(torch.cat([h, h0], dim=-1))
            x = self.norm1(u)
            qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.d_head)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            ao = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).contiguous().view(B, L, -1)
            u = u + self.proj(ao)
            u = u + self.fc2(F.gelu(self.fc1(self.norm2(u))))
            h = self.outer_norm(u)
            if t in T_list:
                out[t] = self.out_head(h[:, -1, :]).squeeze(-1)
        return out


def run_level3_real(X_pool_t, device, n_tr=20, steps=3500):
    N, d = X_pool_t.shape

    def sample_toks(B, n, sigma_e, gen):
        idx = torch.randint(0, N, (B, n + 1), generator=gen, device=device)
        X_all = X_pool_t[idx]
        X, xq = X_all[:, :n, :], X_all[:, n:n+1, :]
        w = torch.randn(B, d, 1, generator=gen, device=device)
        y = torch.bmm(X, w) + sigma_e * torch.randn(B, n, 1, generator=gen, device=device)
        yq = torch.bmm(xq, w).squeeze(-1).squeeze(-1)
        toks = torch.cat([torch.cat([X, y], dim=-1), torch.cat([xq, torch.zeros(B, 1, 1, device=device)], dim=-1)], dim=1)
        return toks, yq

    specs = [
        ("Softmax CleanPre T=2", 0.0, ("fixed", 2)),
        ("Softmax CleanPre T=4", 0.0, ("fixed", 4)),
        ("Softmax CleanPre T=8", 0.0, ("fixed", 8)),
        ("Softmax CleanPre Unif[1..16]", 0.0, ("random_unif", 16)),
        ("Softmax NoisyPre T=4", 0.5, ("fixed", 4)),
        ("Softmax NoisyPre Unif[1..16]", 0.5, ("random_unif", 16)),
    ]
    results = {}
    print("  -- Level 3: Stabilized Softmax Looped Transformer (3 seeds) --", flush=True)
    for cname, sig_tr, mode in specs:
        runs = []
        for s in range(3):
            torch.manual_seed(200 * s + 5)
            gen = torch.Generator(device=device).manual_seed(200 * s + 5)
            model = StableLoopedNet(d_in=d).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
            model.train()
            for _ in range(steps):
                toks, yq = sample_toks(256, n_tr, sig_tr, gen)
                if mode[0] == "fixed":
                    loss = F.mse_loss(model.forward_steps(toks, [mode[1]])[mode[1]], yq)
                else:
                    ts = torch.randint(1, mode[1] + 1, (4,), generator=gen, device=device).tolist()
                    out = model.forward_steps(toks, sorted(set(ts)))
                    loss = sum(F.mse_loss(out[t], yq) for t in ts) / len(ts)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

            model.eval()
            T_eval = [1, 2, 4, 8, 16, 32, 64]

            def eval_reg(ne, se, nb=4, B_ev=256):
                ge = torch.Generator(device=device).manual_seed(9999)
                m = {t: 0.0 for t in T_eval}
                with torch.no_grad():
                    for _ in range(nb):
                        toks, yq = sample_toks(B_ev, ne, se, ge)
                        out = model.forward_steps(toks, T_eval)
                        for t in T_eval:
                            m[t] += F.mse_loss(out[t], yq).item()
                return {t: m[t] / nb for t in T_eval}

            rc, rn, rn60 = eval_reg(n_tr, 0.0), eval_reg(n_tr, 0.5), eval_reg(60, sig_tr, nb=4, B_ev=128)
            runs.append({"C4": rc[4], "C64": rc[64], "N4": rn[4], "N64": rn[64], "n60_orc": min(rn60.values())})

        agg = {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))] for k in ["C4", "C64", "N4", "N64", "n60_orc"]}
        results[cname] = agg
        print(f"    {cname:<28} | Cln(4/64)={agg['C4'][0]:.3f}/{agg['C64'][0]:.3f} | N05(4/64)={agg['N4'][0]:.3f}+-{agg['N4'][1]:.3f} / {agg['N64'][0]:.3f}+-{agg['N64'][1]:.3f} | n60={agg['n60_orc'][0]:.3f}", flush=True)
    return results


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Digits regression on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    out_dir = os.environ.get("RESULTS_DIR", "results")
    os.makedirs(out_dir, exist_ok=True)

    pools = load_real_feature_pools()
    all_res = {}
    for pname, X_np in pools.items():
        spec_info = inspect_spectrum(pname, X_np)
        X_t = torch.tensor(X_np, dtype=torch.float32, device=device)
        l2 = run_level2_real(X_t, device)
        l3 = run_level3_real(X_t, device)
        all_res[pname] = {"spectrum": spec_info, "level2_linear_attn": l2, "level3_softmax": l3}

    with open(os.path.join(out_dir, "digits_regression.json"), "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nDigits regression finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
