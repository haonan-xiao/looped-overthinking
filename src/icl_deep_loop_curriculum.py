"""Deep-loop training for 4,500 steps with a 600-step T=4 depth warmup (3 seeds)."""
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from icl_classification import (
    LoopedICLClassifier,
    VectorizedICLSampler,
    compute_label_sensitivity,
    load_20newsgroups_features,
    load_cifar100_resnet_features,
)


def run_single_curriculum(sampler_tr, sampler_ev, mode, eta_tr, seed, device,
                          steps=4500, curr_steps=600, base_lr=3e-4, warmup=300):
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
            lr_cur = 3e-5 + 0.5 * (base_lr - 3e-5) * (1.0 + np.cos(np.pi * prog))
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
    T_eval = [2, 4, 8, 16, 32, 64]
    out = {}
    with torch.no_grad():
        for tag, n_ev, eta_ev in [("clean_n16", 16, 0.0), ("noisy_n16", 16, 0.25), ("noisy_n48", 48, 0.25)]:
            ev_gen = torch.Generator(device=device).manual_seed(77777)
            ce_sum = {t: 0.0 for t in T_eval}
            acc_sum = {t: 0.0 for t in T_eval}
            for _ in range(8):
                tok, yq = sampler_ev.sample(128, n_ctx=n_ev, label_noise_prob=eta_ev, gen=ev_gen)
                ld = model.forward_all_T(tok, 64, set(T_eval))
                for t in T_eval:
                    ce_sum[t] += F.cross_entropy(ld[t], yq).item()
                    acc_sum[t] += (ld[t].argmax(dim=-1) == yq).float().mean().item()
            out[tag] = {str(t): {"ce": ce_sum[t] / 8.0, "acc": acc_sum[t] / 8.0} for t in T_eval}

    j_gen = torch.Generator(device=device).manual_seed(88888)
    tok_j, _ = sampler_ev.sample(128, n_ctx=16, label_noise_prob=0.25, gen=j_gen)
    out["jac_sq"] = compute_label_sensitivity(model, tok_j, [4, 8, 16, 32, 64])
    return out


if __name__ == "__main__":
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = os.environ.get("DATA_DIR", "data")
    out_dir = os.environ.get("RESULTS_DIR", "results")
    os.makedirs(out_dir, exist_ok=True)

    jobs = [
        ("CIFAR100_Unseen", load_cifar100_resnet_features(data_dir, device), [
            ("CleanPre T=8", 8, 0.0),
            ("NoisyPre Unif[1..16]", "unif16", 0.20),
        ]),
        ("Newsgroups20_Unseen", load_20newsgroups_features(data_dir), [
            ("CleanPre T=8", 8, 0.0),
            ("CleanPre Unif[1..16]", "unif16", 0.0),
            ("NoisyPre Unif[1..16]", "unif16", 0.20),
        ]),
    ]

    seeds = [0, 1, 2]
    results = {}
    for ds_name, (X_tr, y_tr, X_ev, y_ev, spec), cfgs in jobs:
        print(f"\n=== {ds_name} (4500 steps, 600-step T=4 depth warmup, lr=3e-4) ===", flush=True)
        s_tr = VectorizedICLSampler(X_tr, y_tr, n_classes=4, device=device)
        s_ev = VectorizedICLSampler(X_ev, y_ev, n_classes=4, device=device)
        results[ds_name] = {"spectrum": spec, "models": {}}
        for name, mode, eta_tr in cfgs:
            runs = []
            for s in seeds:
                r = run_single_curriculum(s_tr, s_ev, mode, eta_tr, s, device, steps=4500, curr_steps=600)
                runs.append(r)
                t_ref = "8" if mode == 8 else "4"
                print(
                    f"  {name} seed={s} | clean@{t_ref}={r['clean_n16'][t_ref]['acc']*100:.1f}% "
                    f"| noisy@{t_ref}={r['noisy_n16'][t_ref]['acc']*100:.1f}% "
                    f"| noisy@64={r['noisy_n16']['64']['acc']*100:.1f}% "
                    f"| jac(4->64)={r['jac_sq']['4']:.3f}->{r['jac_sq']['64']:.3f}",
                    flush=True,
                )
            agg = {"per_seed": runs}
            for tag in ["clean_n16", "noisy_n16", "noisy_n48"]:
                agg[tag] = {}
                for t in ["2", "4", "8", "16", "32", "64"]:
                    ces = [r[tag][t]["ce"] for r in runs]
                    accs = [r[tag][t]["acc"] for r in runs]
                    agg[tag][t] = {
                        "ce": [float(np.mean(ces)), float(np.std(ces))],
                        "acc": [float(np.mean(accs)), float(np.std(accs))],
                    }
            agg["jac_sq"] = {
                t: [float(np.mean([r["jac_sq"][t] for r in runs])), float(np.std([r["jac_sq"][t] for r in runs]))]
                for t in ["4", "8", "16", "32", "64"]
            }
            results[ds_name]["models"][name] = agg

    out_path = os.path.join(out_dir, "icl_deep_loop_curriculum.json")
    with open(out_path, "w") as f:
        json.dump({"datasets": results, "steps": 4500, "curr_steps": 600, "base_lr": 3e-4, "seeds": seeds, "elapsed_sec": time.time() - t0}, f, indent=2)
    print(f"\nAll 5 configs done in {time.time() - t0:.1f}s -> {out_path}", flush=True)
