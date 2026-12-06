"""
Nonlinear softmax regression suite with weight-tied Transformer blocks (3 seeds).

Compares
  1. Standard Pre-Norm: a pre-RMSNorm residual block with no input recall and no output norm
     (dynamical norm drift).
  2. Input-Injected Post-Norm trained on noisy labels (sigma=0.5), a non-interpolating
     implicit-ridge fixed point.
  3. Input-Injected Post-Norm trained on noiseless labels (sigma=0.0), which overthinks
     statistically after short-loop training despite strict dynamical convergence.
Measures, for T_test in {1, 2, 4, 8, 16, 32, 64}: clean and noisy MSE, the exact
prediction-to-label Jacobian squared norm E||d y_hat_q / d y_{1:n}||^2 (Label Sensitivity),
hidden-state norm and effective rank, difficulty extrapolation (flatter spectrum alpha=1.0) and
context-length extrapolation (n=60) with oracle early-stopping risk (Fig. 5).
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, stable: bool = True, mlp_ratio: int = 2):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.stable = stable
        if stable:
            self.recall_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * mlp_ratio, bias=False)
        self.fc2 = nn.Linear(d_model * mlp_ratio, d_model, bias=False)
        if stable:
            self.outer_norm = RMSNorm(d_model)

    def forward(self, h: torch.Tensor, h0: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = h.shape
        u = self.recall_proj(torch.cat([h, h0], dim=-1)) if self.stable else h
        x = self.norm1(u)
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        u = u + self.proj(attn_out)
        u = u + self.fc2(F.gelu(self.fc1(self.norm2(u))))
        return self.outer_norm(u) if self.stable else u


class LoopedICLTransformer(nn.Module):
    def __init__(self, d_in: int, d_model: int = 128, n_heads: int = 4, stable: bool = True, n_unique_layers: int = 1):
        super().__init__()
        self.stable = stable
        self.is_looped = (n_unique_layers == 1)
        self.in_proj = nn.Linear(d_in + 1, d_model)
        if stable:
            self.in_norm = RMSNorm(d_model)
        else:
            self.out_norm = RMSNorm(d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, stable=stable) for _ in range(n_unique_layers)])
        self.out_head = nn.Linear(d_model, 1)

    def make_mask(self, L: int, device: torch.device) -> torch.Tensor:
        mask = torch.zeros(1, 1, L, L, device=device)
        mask[:, :, :, L - 1] = float("-inf")
        return mask

    def forward_steps(self, tokens: torch.Tensor, T_list):
        B, L, _ = tokens.shape
        mask = self.make_mask(L, tokens.device)
        if self.stable:
            h0 = self.in_norm(self.in_proj(tokens))
            h = torch.zeros_like(h0)
        else:
            h0 = self.in_proj(tokens)
            h = h0
        max_T = max(T_list)
        out = {}
        for t in range(1, max_T + 1):
            blk = self.blocks[0] if self.is_looped else self.blocks[t - 1]
            h = blk(h, h0, mask)
            if t in T_list:
                rep = h[:, -1, :] if self.stable else self.out_norm(h[:, -1, :])
                pred = self.out_head(rep).squeeze(-1)
                out[t] = (pred, h)
        return out


def effective_rank_of_batch(H: torch.Tensor) -> float:
    Hc = H - H.mean(dim=0, keepdim=True)
    C = (Hc.T @ Hc) / max(H.shape[0] - 1, 1)
    evals = torch.linalg.eigvalsh(C).clamp(min=0.0)
    s1 = evals.sum().item()
    s2 = (evals ** 2).sum().item()
    return (s1 ** 2) / max(s2, 1e-24)


def sample_batch(B, n, d, sqrt_sx, sqrt_sw, sigma_eps, device, gen):
    X = torch.randn(B, n, d, generator=gen, device=device) * sqrt_sx.view(1, 1, d)
    xq = torch.randn(B, 1, d, generator=gen, device=device) * sqrt_sx.view(1, 1, d)
    w = torch.randn(B, d, 1, generator=gen, device=device) * sqrt_sw.view(1, d, 1)
    y = torch.bmm(X, w) + sigma_eps * torch.randn(B, n, 1, generator=gen, device=device)
    yq = torch.bmm(xq, w).squeeze(-1).squeeze(-1)
    tok_ctx = torch.cat([X, y], dim=-1)
    tok_q = torch.cat([xq, torch.zeros(B, 1, 1, device=device)], dim=-1)
    return torch.cat([tok_ctx, tok_q], dim=1), yq


def compute_label_jacobian_sqnorm(model, toks, T_list):
    """Compute E[||d y_hat_q(T) / d y_{1:n}||_2^2] via autograd on a batch of 64 prompts."""
    res = {}
    for t in T_list:
        tok_in = toks.detach().clone().requires_grad_(True)
        out = model.forward_steps(tok_in, [t])
        pred_sum = out[t][0].sum()
        grad_tok = torch.autograd.grad(pred_sum, tok_in)[0]  # (B, n+1, d+1)
        # Context labels are tok_in[:, :-1, -1]
        grad_y = grad_tok[:, :-1, -1]  # (B, n)
        res[t] = (grad_y ** 2).sum(dim=-1).mean().item()
    return res


def run_single(stable, sigma_train, mode, seed, device, d=64, n_tr=20, steps=4000, batch_size=256):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    sig_x_tr = torch.arange(1, d + 1, dtype=torch.float32, device=device) ** (-1.5)
    sqrt_sx_tr = torch.sqrt(sig_x_tr)
    sig_w_tr = torch.ones(d, dtype=torch.float32, device=device) / sig_x_tr.sum()
    sqrt_sw_tr = torch.sqrt(sig_w_tr)

    sig_x_flat = torch.arange(1, d + 1, dtype=torch.float32, device=device) ** (-1.0)
    sqrt_sx_flat = torch.sqrt(sig_x_flat)
    sig_w_flat = torch.ones(d, dtype=torch.float32, device=device) / sig_x_flat.sum()
    sqrt_sw_flat = torch.sqrt(sig_w_flat)

    is_unl = (mode[0] == "unlooped")
    n_layers = mode[1] if is_unl else 1
    model = LoopedICLTransformer(d_in=d, d_model=128, n_heads=4, stable=stable, n_unique_layers=n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    model.train()
    for _ in range(steps):
        toks, yq = sample_batch(batch_size, n_tr, d, sqrt_sx_tr, sqrt_sw_tr, sigma_train, device, gen)
        if mode[0] in ("fixed", "unlooped"):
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
    T_eval = [mode[1]] if is_unl else [1, 2, 4, 8, 16, 32, 64]

    def eval_reg(n_ev, sqrt_sx, sqrt_sw, sigma_e, n_b=4, B_ev=256):
        g_ev = torch.Generator(device=device).manual_seed(9999)
        mse = {t: 0.0 for t in T_eval}
        hnorm = {t: 0.0 for t in T_eval}
        hcat = {t: [] for t in T_eval}
        with torch.no_grad():
            for _ in range(n_b):
                toks, yq = sample_batch(B_ev, n_ev, d, sqrt_sx, sqrt_sw, sigma_e, device, g_ev)
                out = model.forward_steps(toks, T_eval)
                for t in T_eval:
                    pred, h = out[t]
                    mse[t] += F.mse_loss(pred, yq).item()
                    hnorm[t] += h[:, -1, :].norm(dim=-1).mean().item()
                    if len(hcat[t]) < 2:
                        hcat[t].append(h[:, -1, :].detach())
        return {
            t: {
                "mse": mse[t] / n_b,
                "h_norm": hnorm[t] / n_b,
                "h_reff": effective_rank_of_batch(torch.cat(hcat[t], dim=0)),
            }
            for t in T_eval
        }

    r_cln = eval_reg(n_tr, sqrt_sx_tr, sqrt_sw_tr, 0.0)
    r_n05 = eval_reg(n_tr, sqrt_sx_tr, sqrt_sw_tr, 0.5)
    r_n08 = eval_reg(n_tr, sqrt_sx_tr, sqrt_sw_tr, 0.8)
    r_fl = eval_reg(n_tr, sqrt_sx_flat, sqrt_sw_flat, sigma_train)
    r_n60 = eval_reg(60, sqrt_sx_tr, sqrt_sw_tr, sigma_train, n_b=4, B_ev=128)

    # Jacobian noise sensitivity probe on 64 prompts (noisy context)
    g_jac = torch.Generator(device=device).manual_seed(8888)
    toks_j, _ = sample_batch(64, n_tr, d, sqrt_sx_tr, sqrt_sw_tr, 0.5, device, g_jac)
    jac_T = [t for t in [2, 4, 8, 16, 64] if t in T_eval]
    jac_sq = compute_label_jacobian_sqnorm(model, toks_j, jac_T)

    return {
        "clean": r_cln, "noisy05": r_n05, "noisy08": r_n08,
        "flat_orc": min(r_fl[t]["mse"] for t in T_eval),
        "n60_orc": min(r_n60[t]["mse"] for t in T_eval),
        "jac_sq": jac_sq,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Softmax regression suite on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    out_dir = os.environ.get("RESULTS_DIR", "results")
    os.makedirs(out_dir, exist_ok=True)

    # 3 regimes x key loop depths, 3 seeds each
    specs = [
        # (name, stable, sigma_train, mode)
        ("Bare NoisyPre T=4", False, 0.5, ("fixed", 4)),
        ("Stable NoisyPre T=2", True, 0.5, ("fixed", 2)),
        ("Stable NoisyPre T=4", True, 0.5, ("fixed", 4)),
        ("Stable NoisyPre T=16", True, 0.5, ("fixed", 16)),
        ("Stable NoisyPre Unif[1..16]", True, 0.5, ("random_unif", 16)),
        ("Stable CleanPre T=2", True, 0.0, ("fixed", 2)),
        ("Stable CleanPre T=4", True, 0.0, ("fixed", 4)),
        ("Stable CleanPre T=8", True, 0.0, ("fixed", 8)),
        ("Stable CleanPre T=16", True, 0.0, ("fixed", 16)),
        ("Stable CleanPre Unif[1..16]", True, 0.0, ("random_unif", 16)),
    ]

    seeds = [0, 1, 2]
    all_out = {}

    for name, stable, sig_tr, mode in specs:
        runs = [run_single(stable, sig_tr, mode, 1000 * s + 17, device) for s in seeds]
        # Aggregate mean +- std
        T_rep = [2, 4, 8, 16, 64]
        agg = {"runs": runs, "summary": {}}
        for key in ["clean", "noisy05", "noisy08"]:
            agg["summary"][key] = {}
            for t in T_rep:
                vals = [r[key][t]["mse"] for r in runs]
                agg["summary"][key][str(t)] = [float(np.mean(vals)), float(np.std(vals))]
        agg["summary"]["jac_sq"] = {
            str(t): [float(np.mean([r["jac_sq"][t] for r in runs])), float(np.std([r["jac_sq"][t] for r in runs]))]
            for t in [2, 4, 8, 16, 64]
        }
        agg["summary"]["h_norm_64"] = float(np.mean([r["noisy05"][64]["h_norm"] for r in runs]))
        agg["summary"]["flat_orc"] = [float(np.mean([r["flat_orc"] for r in runs])), float(np.std([r["flat_orc"] for r in runs]))]
        agg["summary"]["n60_orc"] = [float(np.mean([r["n60_orc"] for r in runs])), float(np.std([r["n60_orc"] for r in runs]))]
        all_out[name] = agg

        s = agg["summary"]
        print(
            f"{name:<27} | Cln(4/64)={s['clean']['4'][0]:.3f}/{s['clean']['64'][0]:.3f} | "
            f"N05(4/64)={s['noisy05']['4'][0]:.3f}+-{s['noisy05']['4'][1]:.3f} / {s['noisy05']['64'][0]:.3f}+-{s['noisy05']['64'][1]:.3f} | "
            f"JacSq(4/64)={s['jac_sq']['4'][0]:.3f}/{s['jac_sq']['64'][0]:.3f} | "
            f"n60={s['n60_orc'][0]:.3f}+-{s['n60_orc'][1]:.3f} | ||h64||={s['h_norm_64']:.1f}",
            flush=True,
        )

    with open(os.path.join(out_dir, "softmax_regression.json"), "w") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSoftmax regression finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
