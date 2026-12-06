"""Shared helpers for spectrum diagnostics and prompt sampling."""
import numpy as np
import torch


def effective_rank_tail(vec, k=10):
    """Tail effective rank R_k = (sum tail)^2 / sum(tail^2) after dropping the k largest entries."""
    s = np.sort(np.maximum(vec, 0.0))[::-1]
    tail = s[k:]
    s1 = tail.sum()
    s2 = (tail ** 2).sum()
    return float((s1 ** 2) / max(s2, 1e-24))


def sample_prompts(B, n, d, sig_x, sig_w, sigma_eps, gen, device):
    """Sample B regression prompts with n context pairs and one query token, as (tokens, query label)."""
    X = torch.randn(B, n, d, generator=gen, device=device) * torch.sqrt(sig_x).view(1, 1, d)
    xq = torch.randn(B, 1, d, generator=gen, device=device) * torch.sqrt(sig_x).view(1, 1, d)
    beta = torch.randn(B, d, 1, generator=gen, device=device) * torch.sqrt(sig_w).view(1, d, 1)
    y = torch.bmm(X, beta).squeeze(-1) + sigma_eps * torch.randn(B, n, generator=gen, device=device)
    yq = torch.bmm(xq, beta).squeeze(-1).squeeze(-1)
    tok = torch.zeros(B, n + 1, d + 1, device=device)
    tok[:, :n, :d] = X
    tok[:, :n, d] = y
    tok[:, n, :d] = xq.squeeze(1)
    return tok, yq
