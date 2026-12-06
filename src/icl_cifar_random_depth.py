"""4,500-step CIFAR-100 run with randomized training depth Unif[1..16] (3 seeds)."""
import json
import os
import time
import numpy as np
import torch

from icl_classification import (
    VectorizedICLSampler,
    load_cifar100_resnet_features,
    run_single,
)

if __name__ == "__main__":
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = os.environ.get("DATA_DIR", "data")
    out_dir = os.environ.get("RESULTS_DIR", "results")
    os.makedirs(out_dir, exist_ok=True)

    X_tr, y_tr, X_ev, y_ev, spec = load_cifar100_resnet_features(data_dir, device)
    s_tr = VectorizedICLSampler(X_tr, y_tr, n_classes=4, device=device)
    s_ev = VectorizedICLSampler(X_ev, y_ev, n_classes=4, device=device)

    seeds = [0, 1, 2]
    runs = []
    for s in seeds:
        r = run_single(s_tr, s_ev, "unif16", 0.0, s, device, steps=4500)
        runs.append(r)
        print(
            f"seed={s} | clean_n16 acc(4->64): {r['clean_n16']['4']['acc']*100:.1f}->{r['clean_n16']['64']['acc']*100:.1f}% "
            f"| noisy_n16 acc(4->64): {r['noisy_n16']['4']['acc']*100:.1f}->{r['noisy_n16']['64']['acc']*100:.1f}% "
            f"| jac(4->64): {r['jac_sq']['4']:.3f}->{r['jac_sq']['64']:.3f}",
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

    out_path = os.path.join(out_dir, "icl_cifar_random_depth.json")
    with open(out_path, "w") as f:
        json.dump(
            {
                "dataset": "CIFAR100_Unseen",
                "config": "CleanPre Unif[1..16]",
                "steps": 4500,
                "seeds": seeds,
                "spectrum": spec,
                "result": agg,
                "elapsed_sec": time.time() - t0,
            },
            f,
            indent=2,
        )
    print(f"Done in {time.time() - t0:.1f}s -> {out_path}", flush=True)
