"""
Real-data 4-way in-context classification and the label-sensitivity diagnostic.

Datasets:
  1. CIFAR-100 (frozen ImageNet ResNet-18 features, unseen-class 4-way ICL: 60 train / 40 test classes)
  2. Fashion-MNIST (64-dim PCA pixel features, 4-way ICL on held-out test images)
  3. 20 Newsgroups (TF-IDF + SVD 64-dim text embeddings, unseen-topic 4-way ICL: 12 train / 8 test topics)
Measures:
  - Natural spectral slope alpha_hat and raw tail effective rank R_10 per dataset
  - Paired clean (eta=0) versus noisy (eta=0.25 label-flip) cross-entropy and accuracy at
    T_test in {2, 4, 8, 16, 32, 64}
  - Label Sensitivity E||d p_q / d Y||_F^2 at T_test in {4, 8, 16, 32, 64}, which needs no query label
  - Cross-dataset correlation between the change in Label Sensitivity and the change in noisy CE
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.models as M
import torchvision.transforms as T
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class InputInjectedPostNormBlock(nn.Module):
    def __init__(self, d_model=128, n_heads=4, mlp_mult=2):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.in_proj = nn.Linear(2 * d_model, d_model)
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_mult * d_model),
            nn.GELU(),
            nn.Linear(mlp_mult * d_model, d_model),
        )
        self.outer_norm = RMSNorm(d_model)
        # Mild residual scaling for rock-solid convergence across T_train in {2..16}
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.normal_(self.mlp[2].weight, std=0.02)

    def forward(self, h, h0, attn_mask):
        u = self.in_proj(torch.cat([h, h0], dim=-1))
        B, L, D = u.shape
        x = self.norm1(u)
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)
        scores = scores.masked_fill(attn_mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        u = u + self.out_proj(out)
        u = u + self.mlp(self.norm2(u))
        return self.outer_norm(u)


class LoopedICLClassifier(nn.Module):
    def __init__(self, d_in=64, n_classes=4, d_model=128, n_heads=4):
        super().__init__()
        self.embed = nn.Linear(d_in + n_classes + 1, d_model)
        self.block = InputInjectedPostNormBlock(d_model=d_model, n_heads=n_heads)
        self.head = nn.Linear(d_model, n_classes)

    def forward_all_T(self, tokens, max_T, collect_Ts):
        B, L, _ = tokens.shape
        mask = torch.zeros(1, 1, L, L, dtype=torch.bool, device=tokens.device)
        mask[:, :, :, -1] = True
        h0 = self.embed(tokens)
        h = h0
        logits_dict = {}
        for t in range(1, max_T + 1):
            h = self.block(h, h0, mask)
            if t in collect_Ts:
                logits_dict[t] = self.head(h[:, -1, :])
        return logits_dict


def spectrum_stats(X_np):
    Xc = X_np - X_np.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / len(Xc)
    evals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-12))[::-1]
    evals = evals / evals.sum()
    idx = np.arange(1, min(len(evals), 50) + 1, dtype=float)
    slope, _ = np.polyfit(np.log(idx), np.log(evals[:len(idx)]), 1)
    tail = evals[10:]
    r10 = float((tail.sum() ** 2) / (np.sum(tail ** 2) + 1e-12))
    return {"alpha_hat": float(-slope), "R10_raw": r10, "d": int(X_np.shape[1]), "N": int(len(X_np))}


def load_cifar100_resnet_features(data_dir, device, d_out=64):
    cache_path = os.path.join(data_dir, "cifar100_rn18_pca64.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        return z["X_tr"], z["y_tr"], z["X_ev"], z["y_ev"], json.loads(str(z["spec"]))

    tf = T.Compose([
        T.Resize(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds_tr = torchvision.datasets.CIFAR100(root=data_dir, train=True, download=False, transform=tf)
    ds_te = torchvision.datasets.CIFAR100(root=data_dir, train=False, download=False, transform=tf)
    backbone = M.resnet18(weights=M.ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()

    def extract(ds, max_per_cls=120):
        # Subsample balanced subset for fast feature extraction
        targets = np.array(ds.targets)
        keep = []
        for c in range(100):
            idxs = np.where(targets == c)[0][:max_per_cls]
            keep.extend(idxs.tolist())
        sub = torch.utils.data.Subset(ds, keep)
        loader = torch.utils.data.DataLoader(sub, batch_size=256, shuffle=False, num_workers=4)
        feats, labs = [], []
        with torch.no_grad():
            for xb, yb in loader:
                feats.append(backbone(xb.to(device)).cpu().numpy())
                labs.append(yb.numpy())
        return np.concatenate(feats, axis=0), np.concatenate(labs, axis=0)

    X_all, y_all = extract(ds_tr, max_per_cls=150)
    # Disjoint unseen-class split: classes 0..59 train, classes 60..99 test!
    pca = PCA(n_components=d_out, random_state=42)
    X_64 = pca.fit_transform(X_all).astype(np.float32)
    X_64 = X_64 / (np.sqrt(np.mean(np.sum(X_64 ** 2, axis=1))) + 1e-6)
    spec = spectrum_stats(X_64)
    tr_mask = y_all < 60
    ev_mask = y_all >= 60
    np.savez(cache_path, X_tr=X_64[tr_mask], y_tr=y_all[tr_mask], X_ev=X_64[ev_mask], y_ev=y_all[ev_mask], spec=json.dumps(spec))
    return X_64[tr_mask], y_all[tr_mask], X_64[ev_mask], y_all[ev_mask], spec


def load_fmnist_features(data_dir, d_out=64):
    ds_tr = torchvision.datasets.FashionMNIST(root=data_dir, train=True, download=False)
    ds_te = torchvision.datasets.FashionMNIST(root=data_dir, train=False, download=False)
    X_tr_raw = ds_tr.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    y_tr = ds_tr.targets.numpy().astype(np.int64)
    X_ev_raw = ds_te.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    y_ev = ds_te.targets.numpy().astype(np.int64)
    pca = PCA(n_components=d_out, random_state=42)
    X_tr = pca.fit_transform(X_tr_raw).astype(np.float32)
    X_ev = pca.transform(X_ev_raw).astype(np.float32)
    scale = float(np.sqrt(np.mean(np.sum(X_tr ** 2, axis=1))) + 1e-6)
    X_tr, X_ev = X_tr / scale, X_ev / scale
    spec = spectrum_stats(X_tr)
    return X_tr, y_tr, X_ev, y_ev, spec


def load_20newsgroups_features(data_dir, d_out=64):
    ds = fetch_20newsgroups(data_home=data_dir, subset="all", remove=("headers", "footers", "quotes"))
    vec = TfidfVectorizer(max_features=8000, stop_words="english", min_df=5)
    X_tfidf = vec.fit_transform(ds.data)
    svd = TruncatedSVD(n_components=d_out, random_state=42)
    X_64 = svd.fit_transform(X_tfidf).astype(np.float32)
    # Filter near-empty documents
    norms = np.linalg.norm(X_64, axis=1)
    keep = norms > 0.05
    X_64 = X_64[keep]
    y_all = np.array(ds.target, dtype=np.int64)[keep]
    X_64 = X_64 / (np.sqrt(np.mean(np.sum(X_64 ** 2, axis=1))) + 1e-6)
    spec = spectrum_stats(X_64)
    # Unseen-topic split: topics 0..11 train, topics 12..19 test!
    tr_mask = y_all < 12
    ev_mask = y_all >= 12
    return X_64[tr_mask], y_all[tr_mask], X_64[ev_mask], y_all[ev_mask], spec


class VectorizedICLSampler:
    def __init__(self, X_np, y_np, n_classes=4, device="cuda"):
        self.device = device
        self.n_classes = n_classes
        self.d = X_np.shape[1]
        uniq = np.unique(y_np)
        pools = [X_np[y_np == c] for c in uniq]
        min_len = min(len(p) for p in pools)
        self.n_total_cls = len(pools)
        self.pool_len = min_len
        self.pool = torch.stack(
            [torch.tensor(p[:min_len], dtype=torch.float32, device=device) for p in pools],
            dim=0,
        )

    def sample(self, B, n_ctx, label_noise_prob, gen):
        dev = self.device
        per_c = n_ctx // self.n_classes
        cls_scores = torch.rand(B, self.n_total_cls, device=dev, generator=gen)
        chosen = cls_scores.argsort(dim=1)[:, :self.n_classes]
        img_idx = torch.randint(0, self.pool_len, (B, self.n_classes, per_c), device=dev, generator=gen)
        chosen_exp = chosen.unsqueeze(-1).expand(B, self.n_classes, per_c)
        ctx_x = self.pool[chosen_exp, img_idx].reshape(B, n_ctx, self.d)
        ctx_y = torch.arange(self.n_classes, device=dev).view(1, self.n_classes, 1).expand(B, self.n_classes, per_c).reshape(B, n_ctx)
        perm = torch.rand(B, n_ctx, device=dev, generator=gen).argsort(dim=1)
        b_ar = torch.arange(B, device=dev).unsqueeze(1)
        ctx_x = ctx_x[b_ar, perm]
        ctx_y = ctx_y[b_ar, perm]
        if label_noise_prob > 0.0:
            flip = torch.rand(B, n_ctx, device=dev, generator=gen) < label_noise_prob
            shifts = torch.randint(1, self.n_classes, (B, n_ctx), device=dev, generator=gen)
            ctx_y = torch.where(flip, (ctx_y + shifts) % self.n_classes, ctx_y)
        y_q = torch.randint(0, self.n_classes, (B,), device=dev, generator=gen)
        q_cls = chosen[torch.arange(B, device=dev), y_q]
        q_idx = torch.randint(0, self.pool_len, (B,), device=dev, generator=gen)
        q_x = self.pool[q_cls, q_idx]
        tokens = torch.zeros(B, n_ctx + 1, self.d + self.n_classes + 1, device=dev)
        tokens[:, :n_ctx, :self.d] = ctx_x
        tokens[:, :n_ctx, self.d:self.d + self.n_classes] = F.one_hot(ctx_y, self.n_classes).float()
        tokens[:, n_ctx, :self.d] = q_x
        tokens[:, n_ctx, -1] = 1.0
        return tokens, y_q


def compute_label_sensitivity(model, tok, T_list, d_in=64, n_classes=4):
    """Ground-truth-free E[||d p_q(T) / d Y_ctx||_F^2] without using y_q."""
    res = {}
    for t in T_list:
        tok_in = tok.detach().clone().requires_grad_(True)
        logits = model.forward_all_T(tok_in, t, {t})[t]
        probs = F.softmax(logits, dim=-1)  # (B, K)
        jac_sq = torch.zeros(tok.shape[0], device=tok.device)
        for c in range(n_classes):
            g = torch.autograd.grad(probs[:, c].sum(), tok_in, retain_graph=(c < n_classes - 1))[0]
            g_y = g[:, :-1, d_in:d_in + n_classes]  # gradient wrt context one-hot labels Y
            jac_sq = jac_sq + (g_y ** 2).sum(dim=(1, 2))
        res[str(t)] = float(jac_sq.mean().item())
    return res


def run_single(sampler_tr, sampler_ev, mode, eta_tr, seed, device, steps=2500):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed + 1000)
    rng_t = np.random.default_rng(seed + 2000)
    model = LoopedICLClassifier(d_in=64, n_classes=4, d_model=128, n_heads=4).to(device)
    base_lr = 4e-4
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    warmup = 250

    for step in range(steps):
        # Linear warmup + cosine decay
        if step < warmup:
            lr_cur = base_lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr_cur = 4e-5 + 0.5 * (base_lr - 4e-5) * (1.0 + np.cos(np.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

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

    # Ground-truth-free label sensitivity on noisy_n16 (128 prompts)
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

    datasets = {}
    print("Loading CIFAR-100 (ResNet-18 PCA-64, unseen classes)...", flush=True)
    datasets["CIFAR100_Unseen"] = load_cifar100_resnet_features(data_dir, device)
    print("Loading Fashion-MNIST (PCA-64)...", flush=True)
    datasets["FashionMNIST"] = load_fmnist_features(data_dir)
    try:
        print("Loading 20Newsgroups (TF-IDF SVD-64, unseen topics)...", flush=True)
        datasets["Newsgroups20_Unseen"] = load_20newsgroups_features(data_dir)
    except Exception as e:
        print(f"20Newsgroups unavailable: {e}", flush=True)

    configs = [
        ("CleanPre T=2", 2, 0.0),
        ("CleanPre T=4", 4, 0.0),
        ("CleanPre T=8", 8, 0.0),
        ("CleanPre Unif[1..16]", "unif16", 0.0),
        ("NoisyPre T=4", 4, 0.20),
        ("NoisyPre Unif[1..16]", "unif16", 0.20),
    ]
    seeds = [0, 1, 2]
    full_summary = {}

    for ds_name, (X_tr, y_tr, X_ev, y_ev, spec) in datasets.items():
        print(f"\n=== {ds_name} | alpha_hat={spec['alpha_hat']:.2f}, R10={spec['R10_raw']:.1f} ===", flush=True)
        s_tr = VectorizedICLSampler(X_tr, y_tr, n_classes=4, device=device)
        s_ev = VectorizedICLSampler(X_ev, y_ev, n_classes=4, device=device)
        ds_res = {"spectrum": spec, "models": {}}
        for name, mode, eta_tr in configs:
            runs = [run_single(s_tr, s_ev, mode, eta_tr, s, device) for s in seeds]
            agg = {}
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
            ds_res["models"][name] = agg
            print(
                f"  {name:<22} | ClnAcc(4->64): {agg['clean_n16']['4']['acc'][0]*100:4.1f}->{agg['clean_n16']['64']['acc'][0]*100:4.1f}% "
                f"| NsyCE(4->64): {agg['noisy_n16']['4']['ce'][0]:.3f}->{agg['noisy_n16']['64']['ce'][0]:.3f} "
                f"| NsyAcc(4->64): {agg['noisy_n16']['4']['acc'][0]*100:4.1f}->{agg['noisy_n16']['64']['acc'][0]*100:4.1f}% "
                f"| Jac(4->64): {agg['jac_sq']['4'][0]:.3f}->{agg['jac_sq']['64'][0]:.3f}",
                flush=True,
            )
        full_summary[ds_name] = ds_res

    with open(os.path.join(out_dir, "icl_classification.json"), "w") as f:
        json.dump({"datasets": full_summary, "elapsed_sec": time.time() - t0}, f, indent=2)
    print(f"\nAll done in {time.time() - t0:.1f}s")
