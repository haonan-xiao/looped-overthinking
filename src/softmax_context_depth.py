"""
Nonlinear softmax mechanism checks with the Input-Injected Post-Norm LoopedICLTransformer
(d=64, alpha=1.5, n_train=20, 3 seeds).

Part A: 2D context-length x test-depth grid and step-drift diagnostic.
Part B: tail-gradient-floor regularization on a Fixed T=4 model.
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from softmax_regression import LoopedICLTransformer
from spectrum_utils import effective_rank_tail, sample_prompts


def forward_with_drift(model, tok, T_list):
    B, L, _ = tok.shape
    device = tok.device
    attn_mask = model.make_mask(L, device)
    h0 = model.in_proj(tok)
    if model.stable:
        h0 = model.in_norm(h0)
    h = h0
    max_T = max(T_list)
    T_set = set(T_list)
    preds = {}
    h_prev = None
    drift_last = float("nan")
    for t in range(1, max_T + 1):
        h_next = model.blocks[0](h, h0, attn_mask)
        if t == max_T:
            diff = (h_next[:, -1, :] - h[:, -1, :]).norm(dim=-1)
            denom = h[:, -1, :].norm(dim=-1).clamp(min=1e-8)
            drift_last = float((diff / denom).mean().item())
        h = h_next
        if t in T_set:
            h_out = h if model.stable else model.out_norm(h)
            preds[t] = model.out_head(h_out[:, -1, :]).squeeze(-1)
    return preds, drift_last


def eval_grid(model, sig_x, sig_w, device, n_list=(10, 20, 40, 60), T_list=(4, 8, 16, 32, 64), B_eval=256):
    model.eval()
    d = len(sig_x)
    grid = {}
    for n_ev in n_list:
        ev_gen = torch.Generator(device=device).manual_seed(9000 + n_ev)
        tok_noisy, yq_noisy = sample_prompts(B_eval, n_ev, d, sig_x, sig_w, 0.5, ev_gen, device)
        ev_gen_c = torch.Generator(device=device).manual_seed(9500 + n_ev)
        tok_clean, yq_clean = sample_prompts(B_eval, n_ev, d, sig_x, sig_w, 0.0, ev_gen_c, device)

        with torch.no_grad():
            preds_n, drift_n = forward_with_drift(model, tok_noisy, T_list)
            preds_c, _ = forward_with_drift(model, tok_clean, T_list)

        row = {"step_drift_T63": drift_n, "per_T": {}}
        for T in T_list:
            mse_n = float(F.mse_loss(preds_n[T], yq_noisy).item())
            mse_c = float(F.mse_loss(preds_c[T], yq_clean).item())
            # Exact Jacobian J on 128 prompts
            tok_in = tok_noisy[:128].detach().clone().requires_grad_(True)
            p_in, _ = model.forward_steps(tok_in, [T])[T]
            g = torch.autograd.grad(p_in.sum(), tok_in)[0]
            gy = g[:, :n_ev, d]
            J_n = float((gy ** 2).sum(dim=1).mean().item())
            entry = {"mse_noisy": mse_n, "mse_clean": mse_c, "J_noisy": J_n}
            if n_ev == 20 and T == 4:
                gx = g[:, n_ev, :d]
                g2 = (gx ** 2).mean(dim=0).detach().cpu().numpy()
                entry["R10_grad2"] = effective_rank_tail(g2, 10)
                entry["tail_to_head_grad2"] = float(g2[10:].mean() / max(g2[:10].mean(), 1e-24))
            row["per_T"][str(T)] = entry
        grid[str(n_ev)] = row

    # Input projection tail-to-head column norm ratio
    with torch.no_grad():
        W = model.in_proj.weight[:, :d]
        col2 = (W ** 2).sum(dim=0).detach().cpu().numpy()
        in_ratio = float(col2[10:].mean() / max(col2[:10].mean(), 1e-24))
    return {"grid": grid, "in_proj_tail_head": in_ratio}


def train_model(mode, seed, device, d=64, n=20, alpha=1.5, steps=4000, batch_size=256, tail_reg_lam=0.0, tail_floor=0.065):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    sig_x = torch.arange(1, d + 1, dtype=torch.float32, device=device) ** (-alpha)
    sig_w = torch.ones(d, dtype=torch.float32, device=device) / sig_x.sum()

    model = LoopedICLTransformer(d_in=d, d_model=128, n_heads=4, stable=True, n_unique_layers=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    for step in range(steps):
        tok, yq = sample_prompts(batch_size, n, d, sig_x, sig_w, 0.0, gen, device)
        if mode == "unif16":
            t_samp = torch.randint(1, 17, (4,), generator=gen, device=device).tolist()
            out = model.forward_steps(tok, sorted(set(t_samp)))
            loss = sum(F.mse_loss(out[t][0], yq) for t in t_samp) / len(t_samp)
        elif tail_reg_lam > 0.0:
            T_cur = int(mode)
            pred, _ = model.forward_steps(tok, [T_cur])[T_cur]
            mse_loss = F.mse_loss(pred, yq)
            # Tail-to-head query-gradient floor on 16 prompts using MATH SDPA (supports double backward)
            tok_sub = tok[:16].detach().clone().requires_grad_(True)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                pred_sub, _ = model.forward_steps(tok_sub, [T_cur])[T_cur]
                g_sub = torch.autograd.grad(pred_sub.sum(), tok_sub, create_graph=True)[0][:, n, :d]
            g2_sub = (g_sub ** 2).mean(dim=0)
            ratio = g2_sub[10:].mean() / (g2_sub[:10].mean() + 1e-6)
            reg_loss = tail_reg_lam * (F.relu(tail_floor - ratio) ** 2) * 100.0
            loss = mse_loss + reg_loss
        else:
            T_cur = int(mode)
            pred, _ = model.forward_steps(tok, [T_cur])[T_cur]
            loss = F.mse_loss(pred, yq)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model, sig_x, sig_w


def summarize_runs(runs, n_list=(10, 20, 40, 60), T_list=(4, 8, 16, 32, 64)):
    summ = {"in_proj_tail_head": float(np.mean([r["in_proj_tail_head"] for r in runs])), "grid": {}}
    for n_ev in n_list:
        nk = str(n_ev)
        summ["grid"][nk] = {
            "step_drift_T63": [
                float(np.mean([r["grid"][nk]["step_drift_T63"] for r in runs])),
                float(np.std([r["grid"][nk]["step_drift_T63"] for r in runs])),
            ],
            "per_T": {},
        }
        for T in T_list:
            tk = str(T)
            row = {}
            for k in ("mse_noisy", "mse_clean", "J_noisy"):
                vals = [r["grid"][nk]["per_T"][tk][k] for r in runs]
                row[k] = [float(np.mean(vals)), float(np.std(vals))]
            if n_ev == 20 and T == 4:
                for k in ("R10_grad2", "tail_to_head_grad2"):
                    vals = [r["grid"][nk]["per_T"][tk][k] for r in runs]
                    row[k] = [float(np.mean(vals)), float(np.std(vals))]
            summ["grid"][nk]["per_T"][tk] = row
    return summ


if __name__ == "__main__":
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.environ.get("RESULTS_DIR", "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "softmax_context_depth.json")

    configs = [
        ("Fixed T=4", dict(mode=4, tail_reg_lam=0.0)),
        ("Fixed T=8", dict(mode=8, tail_reg_lam=0.0)),
        ("Rand Unif[1..16]", dict(mode="unif16", tail_reg_lam=0.0)),
        ("T4 + TailGradFloor(0.1)", dict(mode=4, tail_reg_lam=0.1)),
        ("T4 + TailGradFloor(0.5)", dict(mode=4, tail_reg_lam=0.5)),
    ]

    results = {}
    for name, kw in configs:
        t1 = time.time()
        runs = []
        for sd in (0, 1, 2):
            m, sig_x, sig_w = train_model(seed=sd, device=device, **kw)
            runs.append(eval_grid(m, sig_x, sig_w, device))
        summ = summarize_runs(runs)
        results[name] = {"summary": summ, "runs": runs}
        g20 = summ["grid"]["20"]["per_T"]
        g10 = summ["grid"]["10"]["per_T"]
        g60 = summ["grid"]["60"]["per_T"]
        print(
            f"{name:24s} ({time.time()-t1:5.1f}s) | R10={g20['4']['R10_grad2'][0]:4.1f} "
            f"t/h={g20['4']['tail_to_head_grad2'][0]:.3f} W_in={summ['in_proj_tail_head']:.3f} | "
            f"n10(4->64)={g10['4']['mse_noisy'][0]:.3f}->{g10['64']['mse_noisy'][0]:.3f} | "
            f"n20(4->64)={g20['4']['mse_noisy'][0]:.3f}->{g20['64']['mse_noisy'][0]:.3f} "
            f"J(4->64)={g20['4']['J_noisy'][0]:.2f}->{g20['64']['J_noisy'][0]:.2f} | "
            f"n60(4->64)={g60['4']['mse_noisy'][0]:.3f}->{g60['64']['mse_noisy'][0]:.3f} | "
            f"drift20={summ['grid']['20']['step_drift_T63'][0]:.2e}",
            flush=True,
        )
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
    print(f"ALL DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)
