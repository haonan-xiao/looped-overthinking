"""
Softmax regression with untied prelude and coda blocks around a weight-tied core.

Architecture: one untied Transformer block (prelude, runs once) produces an anchored state; one
weight-tied Input-Injected Post-Norm core block is iterated T times; one untied Transformer block
(coda, runs once) feeds the readout. Evaluated over 3 seeds with noiseless-context
(sigma_train=0.0) and noisy-context (sigma_train=0.5) pretraining. Reports clean and noisy MSE for
T_test in {1, 2, 3, 4, 8, 16, 32, 64}, Label Sensitivity, and n=60 length extrapolation
(untied prelude/coda ablation).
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
        return x * x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt() * self.weight


class StandardBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int = 2):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * mlp_ratio, bias=False)
        self.fc2 = nn.Linear(d_model * mlp_ratio, d_model, bias=False)
        self.outer_norm = RMSNorm(d_model)

    def forward(self, h: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = h.shape
        x = self.norm1(h)
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask).transpose(1, 2).contiguous().view(B, L, D)
        h = h + self.proj(out)
        h = h + self.fc2(F.gelu(self.fc1(self.norm2(h))))
        return self.outer_norm(h)


class RecallCoreBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int = 2):
        super().__init__()
        self.recall_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.inner = StandardBlock(d_model, n_heads, mlp_ratio=mlp_ratio)

    def forward(self, h: torch.Tensor, h_anchor: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        u = self.recall_proj(torch.cat([h, h_anchor], dim=-1))
        return self.inner(u, attn_mask)


class PreludeCoreCodaTransformer(nn.Module):
    def __init__(self, d_in: int, d_model: int = 128, n_heads: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(d_in + 1, d_model)
        self.prelude = StandardBlock(d_model, n_heads)
        self.core = RecallCoreBlock(d_model, n_heads)
        self.coda = StandardBlock(d_model, n_heads)
        self.out_head = nn.Linear(d_model, 1)

    def make_mask(self, L: int, device: torch.device) -> torch.Tensor:
        mask = torch.zeros(1, 1, L, L, device=device)
        mask[:, :, :, L - 1] = float("-inf")
        return mask

    def forward_steps(self, tokens: torch.Tensor, T_list):
        B, L, _ = tokens.shape
        mask = self.make_mask(L, tokens.device)
        h_pre = self.prelude(self.in_proj(tokens), mask)
        h = torch.zeros_like(h_pre)
        max_T = max(T_list)
        out = {}
        for t in range(1, max_T + 1):
            h = self.core(h, h_pre, mask)
            if t in T_list:
                h_out = self.coda(h, mask)
                pred = self.out_head(h_out[:, -1, :]).squeeze(-1)
                out[t] = (pred, h_out)
        return out


def sample_batch(B, n, d, sqrt_sx, sqrt_sw, sigma_eps, device, gen):
    X = torch.randn(B, n, d, generator=gen, device=device) * sqrt_sx.view(1, 1, d)
    xq = torch.randn(B, 1, d, generator=gen, device=device) * sqrt_sx.view(1, 1, d)
    w = torch.randn(B, d, 1, generator=gen, device=device) * sqrt_sw.view(1, d, 1)
    y = torch.bmm(X, w) + sigma_eps * torch.randn(B, n, 1, generator=gen, device=device)
    yq = torch.bmm(xq, w).squeeze(-1).squeeze(-1)
    tok_ctx = torch.cat([X, y], dim=-1)
    tok_q = torch.cat([xq, torch.zeros(B, 1, 1, device=device)], dim=-1)
    return torch.cat([tok_ctx, tok_q], dim=1), yq


def compute_jac_sq(model, toks, T_list):
    res = {}
    for t in T_list:
        tin = toks.detach().clone().requires_grad_(True)
        pred_sum = model.forward_steps(tin, [t])[t][0].sum()
        g = torch.autograd.grad(pred_sum, tin)[0][:, :-1, -1]
        res[t] = (g ** 2).sum(dim=-1).mean().item()
    return res


def run_one(sigma_train, mode, seed, device, d=64, n_tr=20, steps=4000, batch_size=256):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    sig_x = torch.arange(1, d + 1, dtype=torch.float32, device=device) ** (-1.5)
    sqrt_sx = torch.sqrt(sig_x)
    sig_w = torch.ones(d, dtype=torch.float32, device=device) / sig_x.sum()
    sqrt_sw = torch.sqrt(sig_w)

    model = PreludeCoreCodaTransformer(d_in=d, d_model=128, n_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    model.train()
    for _ in range(steps):
        toks, yq = sample_batch(batch_size, n_tr, d, sqrt_sx, sqrt_sw, sigma_train, device, gen)
        if mode[0] == "fixed":
            T_tr = mode[1]
            loss = F.mse_loss(model.forward_steps(toks, [T_tr])[T_tr][0], yq)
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
    T_eval = [1, 2, 3, 4, 8, 16, 32, 64]

    def eval_reg(n_ev, sigma_e, n_b=4, B_ev=256):
        g_ev = torch.Generator(device=device).manual_seed(9999)
        mse = {t: 0.0 for t in T_eval}
        with torch.no_grad():
            for _ in range(n_b):
                toks, yq = sample_batch(B_ev, n_ev, d, sqrt_sx, sqrt_sw, sigma_e, device, g_ev)
                out = model.forward_steps(toks, T_eval)
                for t in T_eval:
                    mse[t] += F.mse_loss(out[t][0], yq).item()
        return {t: mse[t] / n_b for t in T_eval}

    r_cln = eval_reg(n_tr, 0.0)
    r_n05 = eval_reg(n_tr, 0.5)
    r_n60 = eval_reg(60, sigma_train, n_b=4, B_ev=128)
    g_j = torch.Generator(device=device).manual_seed(8888)
    toks_j, _ = sample_batch(64, n_tr, d, sqrt_sx, sqrt_sw, 0.5, device, g_j)
    jac_sq = compute_jac_sq(model, toks_j, [2, 3, 4, 8, 64])
    return {
        "clean": r_cln, "noisy05": r_n05,
        "n60_orc": min(r_n60.values()), "jac_sq": jac_sq,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Prelude-Core-Coda Sandwich Suite on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    out_dir = os.environ.get("RESULTS_DIR", "results")
    os.makedirs(out_dir, exist_ok=True)

    specs = [
        ("PCC Clean T=2 (GLM-style 2x)", 0.0, ("fixed", 2)),
        ("PCC Clean T=3 (Inkling-style 3x)", 0.0, ("fixed", 3)),
        ("PCC Clean T=4 (Ouro-style 4x)", 0.0, ("fixed", 4)),
        ("PCC Clean T=8", 0.0, ("fixed", 8)),
        ("PCC Clean Unif[1..16] (Huginn-style)", 0.0, ("random_unif", 16)),
        ("PCC Noisy T=2 (GLM-style 2x)", 0.5, ("fixed", 2)),
        ("PCC Noisy T=3 (Inkling-style 3x)", 0.5, ("fixed", 3)),
        ("PCC Noisy T=4 (Ouro-style 4x)", 0.5, ("fixed", 4)),
        ("PCC Noisy Unif[1..16] (Huginn-style)", 0.5, ("random_unif", 16)),
    ]

    all_out = {}
    for name, sig_tr, mode in specs:
        runs = [run_one(sig_tr, mode, 100 * s + 7, device) for s in range(3)]
        t_ref = mode[1] if mode[0] == "fixed" else 4
        agg = {
            "runs": runs,
            "summary": {
                "t_ref": t_ref,
                "clean_ref": [float(np.mean([r["clean"][t_ref] for r in runs])), float(np.std([r["clean"][t_ref] for r in runs]))],
                "clean_64": [float(np.mean([r["clean"][64] for r in runs])), float(np.std([r["clean"][64] for r in runs]))],
                "noisy_ref": [float(np.mean([r["noisy05"][t_ref] for r in runs])), float(np.std([r["noisy05"][t_ref] for r in runs]))],
                "noisy_64": [float(np.mean([r["noisy05"][64] for r in runs])), float(np.std([r["noisy05"][64] for r in runs]))],
                "jac_ref": float(np.mean([r["jac_sq"][t_ref] for r in runs])),
                "jac_64": float(np.mean([r["jac_sq"][64] for r in runs])),
                "n60_orc": [float(np.mean([r["n60_orc"] for r in runs])), float(np.std([r["n60_orc"] for r in runs]))],
            },
        }
        all_out[name] = agg
        s = agg["summary"]
        print(
            f"{name:<37} | Cln({t_ref}/64)={s['clean_ref'][0]:.3f}/{s['clean_64'][0]:.3f} | "
            f"N05({t_ref}/64)={s['noisy_ref'][0]:.3f}+-{s['noisy_ref'][1]:.3f} / {s['noisy_64'][0]:.3f}+-{s['noisy_64'][1]:.3f} | "
            f"Jac({t_ref}/64)={s['jac_ref']:.3f}/{s['jac_64']:.3f} | n60={s['n60_orc'][0]:.3f}",
            flush=True,
        )

    with open(os.path.join(out_dir, "softmax_prelude_coda.json"), "w") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nPrelude-Core-Coda finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
