"""
Generate the paper figures (PDF + 300-DPI PNG) from the JSON summaries written by the scripts in src/.

Environment variables:
  RESULTS_DIR  directory holding the JSON summaries (default: ./results)
  FIG_DIR      output directory for the figures (default: ./figures_out)
"""
import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

RES_DIR = os.environ.get("RESULTS_DIR", "results")
OUT_DIR = os.environ.get("FIG_DIR", "figures_out")
os.makedirs(OUT_DIR, exist_ok=True)


def load(name):
    with open(os.path.join(RES_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


exp1 = load("linear_diagonal_suite.json")
exp2 = load("softmax_regression.json")
exp4 = load("icl_classification.json")
figs23 = load("linear_frontier.json")
graft = load("nonneg_tail_graft.json")

# Unified ICML Publication Style (STIX serif text + STIX math — matches ICML Times body 100%)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.8,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#334155",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#1d4ed8"
RED = "#dc2626"
ORANGE = "#d97706"
ORANGE_BRIGHT = "#ea580c"
TEAL = "#0f766e"
SLATE = "#64748b"
LIGHT_GRAY = "#94a3b8"


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.5, color="#cbd5e1", alpha=0.7)
    ax.set_axisbelow(True)


def save_fig(fig, stem):
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


def compute_t1_safe_curve():
    """Exact closed-form T_train=1 tail-preserving P*(1) scaled by 0.5 (0/300 unstable)."""
    n, d, alpha, sigma_eps = 20, 100, 1.5, 0.5
    lam = np.arange(1, d + 1, dtype=np.float64) ** (-alpha)
    tau = lam.sum()
    sig_b2 = 1.0 / tau
    nu = (sigma_eps ** 2) / sig_b2
    p1_safe = 0.5 * (n / ((n + 1) * lam + tau + nu))
    Ts = [1, 2, 4, 8, 16, 32, 64]
    rng = np.random.default_rng(42)
    vals = {t: [] for t in Ts}
    for _ in range(200):
        X = rng.normal(size=(n, d)) * np.sqrt(lam)
        K = (X * p1_safe) @ X.T / n
        evals, evecs = np.linalg.eigh(K)
        for t in Ts:
            st = (1.0 - (1.0 - evals) ** t) / evals
            S = (evecs * st) @ evecs.T
            G = (p1_safe[:, None] * X.T) @ S / n
            GX = G @ X
            bias = sig_b2 * np.sum(lam[:, None] * ((GX - np.eye(d)) ** 2))
            var = (sigma_eps ** 2) * np.sum(lam[:, None] * (G ** 2))
            vals[t].append(bias + var)
    return [float(np.mean(vals[t])) for t in Ts]


# ===========================================================================
# FIGURE 1: Spectral Sharpening (R_10 Collapse) & Statistical Overthinking
# ===========================================================================
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.15), gridspec_kw={"wspace": 0.26})

    # Panel (a): R_10 vs T_train
    t_keys = ["Fixed T=1", "Fixed T=2", "Fixed T=4", "Fixed T=8", "Fixed T=16"]
    x_idx = np.arange(len(t_keys))
    t_lbls = ["1", "2", "4", "8", "16"]
    for a_key, col, lbl in [
        ("1.2", BLUE, r"$\alpha = 1.2$"),
        ("1.5", ORANGE, r"$\alpha = 1.5$"),
        ("2.0", RED, r"$\alpha = 2.0$"),
    ]:
        means = np.array([exp1["alpha_sweep"][a_key][k]["R10"][0] for k in t_keys])
        stds = np.array([exp1["alpha_sweep"][a_key][k]["R10"][1] for k in t_keys])
        ax1.plot(x_idx, means, marker="o", ms=4.5, lw=1.8, color=col, label=lbl)
        ax1.fill_between(x_idx, means - stds, means + stds, color=col, alpha=0.14)
    ax1.axhspan(0.0, 20.0, color="#fee2e2", alpha=0.42, zorder=0)
    ax1.axhline(20.0, ls="--", lw=1.1, color="#475569", zorder=2)
    ax1.text(2.35, 18.4, r"$n_{\mathrm{train}}=20$", ha="center", va="top", fontsize=7.6, color="#334155")
    ax1.text(4.02, 2.8, r"Harmful, $R_{10}<n_{\mathrm{train}}$", ha="right", va="bottom", fontsize=7.5, color="#991b1b")
    ax1.text(0.04, 71.0, r"Benign, $R_{10}\gg n_{\mathrm{train}}$", ha="left", va="top", fontsize=7.4, color="#0f766e")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(t_lbls)
    ax1.set_xlabel(r"Training loop depth $T_{\mathrm{train}}$")
    ax1.set_ylabel(r"Tail effective rank $R_{10}$")
    ax1.set_ylim(0, 84)
    ax1.set_title(r"(a) Tail Effective Rank $R_{10}$")
    style_ax(ax1)
    ax1.legend(loc="upper center", ncol=3, columnspacing=0.9, handletextpad=0.4,
               frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95, fontsize=7.5)

    # Panel (b): Unrolled Test Risk at alpha=1.5 (+ T_train=1 safe-step control!)
    Ts = ["1", "2", "4", "8", "16", "32", "64"]
    x2 = np.arange(len(Ts))
    t1_curve = compute_t1_safe_curve()
    ax2.plot(x2, t1_curve, ls="--", marker="^", ms=4.0, lw=1.6, color=TEAL, label=r"$T_{\mathrm{train}}=1$ control")

    # T_train=2 curve directly from exp1_full_summary (climbs off-scale past T_test=16: 0.86 at T=32, 3.91 at T=64)
    hm2 = exp1["grid_2d"]["Fixed T=2"]["20"]
    y2_vis = [hm2[t] for t in ["1", "2", "4", "8", "16"]]
    ax2.plot([0, 1, 2, 3, 4], y2_vis, marker="D", ms=4.0, lw=1.7, color=RED, label=r"$T_{\mathrm{train}}=2$")
    ax2.plot([4, 4.35], [y2_vis[-1], 0.505], ls=":", lw=1.5, color=RED)

    hm4 = exp1["grid_2d"]["Fixed T=4"]["20"]
    hm16 = exp1["grid_2d"]["Fixed T=16"]["20"]
    y4 = [hm4[t] for t in Ts]
    y16 = [hm16[t] for t in Ts]
    ax2.plot(x2, y4, marker="o", ms=4.5, lw=1.9, color=ORANGE, label=r"$T_{\mathrm{train}}=4$")
    ax2.plot(x2, y16, marker="s", ms=4.2, lw=1.9, color=BLUE, label=r"$T_{\mathrm{train}}=16$")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(Ts)
    ax2.set_xlabel(r"Test loop depth $T_{\mathrm{test}}$")
    ax2.set_ylabel(r"Test excess risk $\mathcal{L}(T_{\mathrm{test}})$")
    ax2.set_ylim(0.28, 0.67)
    ax2.set_title(r"(b) Test-Time Depth Extrapolation ($\alpha=1.5$)")
    style_ax(ax2)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95, fontsize=7.6)

    save_fig(fig, "fig1_spectral_sharpening")


# ===========================================================================
# FIGURE 2: 2D Depth x Context-Length Extrapolation Heatmaps
# ===========================================================================
def make_fig2():
    ns = ["10", "20", "40", "80", "160"]
    ts = ["1", "2", "4", "8", "16", "32", "64"]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.15), gridspec_kw={"wspace": 0.22})

    vmin, vmax = 0.08, 0.62
    for ax, key, title in [
        (axes[0], "Fixed T=4", r"(a) Short-Loop, $T_{\mathrm{train}}=4$"),
        (axes[1], "Fixed T=16", r"(b) Deep-Loop, $T_{\mathrm{train}}=16$"),
    ]:
        hm = figs23["grid_2d"][key]
        mat = np.zeros((len(ns), len(ts)))
        for i, n_s in enumerate(ns):
            for j, t_s in enumerate(ts):
                v = hm[n_s][t_s]
                mat[i, j] = np.nan if (not np.isfinite(v) or v > 1.5) else v
        cmap = plt.cm.YlGnBu_r.copy()
        cmap.set_bad(color="#fee2e2")
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
        for i, n_s in enumerate(ns):
            for j, t_s in enumerate(ts):
                v = hm[n_s][t_s]
                if not np.isfinite(v):
                    ax.text(j, i, r"$\infty$", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#991b1b")
                elif v > 10.0:
                    ax.text(j, i, ">10", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#991b1b")
                elif v > 1.5:
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#991b1b")
                else:
                    tc = "white" if v < 0.24 else "#0f172a"
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.0, color=tc)
        ax.set_xticks(range(len(ts)))
        ax.set_xticklabels(ts)
        ax.set_yticks(range(len(ns)))
        ax.set_yticklabels(ns if ax is axes[0] else [])
        ax.set_xlabel(r"Test loop depth $T_{\mathrm{test}}$")
        if ax is axes[0]:
            ax.set_ylabel(r"Context length $n_{\mathrm{test}}$")
        ax.set_title(title)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label(r"Test excess risk $\mathcal{L}$", fontsize=8.2)
    save_fig(fig, "fig2_2d_extrapolation")


# ===========================================================================
# FIGURE 3: Speed-Extrapolation Frontier (2-Step Risk) & Step-Size Decay Sweep
# ===========================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.25), gridspec_kw={"wspace": 0.28})

    # Panel (a): 2-Step Test Risk vs n_test=160 Best-Depth Risk (5-seed mean)
    fr = figs23["frontier"]
    frontier_keys = ["Fixed T=2", "Fixed T=4", "Fixed T=8", "Fixed T=16"]
    fx = [fr[k]["id_T2"][0] for k in frontier_keys]
    fy = [fr[k]["n160_best"][0] for k in frontier_keys]
    ax1.plot(fx, fy, marker="o", ms=5.4, lw=2.1, color=BLUE, zorder=4)
    for (x, y, k, (dx, dy), ha) in [
        (fx[0], fy[0], r"$T_{\mathrm{train}}=2$", (0.003, 0.002), "left"),
        (fx[1], fy[1], r"$T_{\mathrm{train}}=4$", (0.003, 0.004), "left"),
        (fx[2], fy[2], r"$T_{\mathrm{train}}=8$", (0.001, 0.006), "center"),
        (fx[3], fy[3], r"$T_{\mathrm{train}}=16$", (0.002, 0.007), "right"),
    ]:
        ax1.text(x + dx, y + dy, k, fontsize=8.0, color="#1e3a8a", ha=ha, fontweight="bold")

    ru = fr["Rand Unif[1..16]"]
    ax1.scatter([ru["id_T2"][0]], [ru["n160_best"][0]], marker="D", s=46, color=ORANGE, zorder=5)
    ax1.text(ru["id_T2"][0] + 0.002, ru["n160_best"][0] - 0.005, "Random-Depth", fontsize=8.0, color="#b45309", ha="left", va="top", fontweight="bold")

    runl = fr["Unlooped L=4"]
    ax1.axhline(runl["n160_best"][0], color=RED, ls="--", lw=1.4, zorder=3)
    ax1.text(0.461, runl["n160_best"][0] - 0.003, rf"Unlooped, $L=4$ ($n=20$ risk ${runl['id_n20'][0]:.3f}$)", fontsize=7.5, color="#991b1b", ha="right", va="top", fontweight="bold")

    # Subtle directional cue toward lower-left (no heavy box)
    ax1.annotate(
        "Better",
        xy=(0.371, 0.087),
        xytext=(0.384, 0.098),
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#15803d",
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.3),
    )

    ax1.set_xlim(0.365, 0.465)
    ax1.set_ylim(0.082, 0.184)
    ax1.set_xlabel(r"2-step test risk $\mathcal{L}(T_{\mathrm{test}}=2)$")
    ax1.set_ylabel("Long-context best-depth risk")
    ax1.set_title("(a) Speed vs. Context Extrapolation")
    style_ax(ax1, grid_axis="both")

    # Panel (b): Step-Size Decay Sweep vs. Tail-Preserving T_train=16 (5-seed mean)
    inter = figs23["interventions"]
    b_id = inter["Baseline T=4"]["ID_T64"][0]
    b_n160 = inter["Baseline T=4"]["n160_best"][0]
    bar_cfgs = [
        ("Decay\n" + r"$\gamma=0.2$", "Decay 0.2"),
        ("Decay\n" + r"$\gamma=0.5$", "Decay 0.5"),
        ("Decay\n" + r"$\gamma=1.0$", "Decay 1.0"),
        ("Tail-Pres.\n" + r"$T_{\mathrm{train}}=16$", "Fixed T=16"),
    ]
    id_red = [(b_id - inter[k]["ID_T64"][0]) / b_id * 100.0 for _, k in bar_cfgs]
    n160_red = [(b_n160 - inter[k]["n160_best"][0]) / b_n160 * 100.0 for _, k in bar_cfgs]

    x = np.arange(len(bar_cfgs))
    w = 0.34
    ax2.bar(x - w / 2, id_red, width=w, color=BLUE, label=r"Same-len ($n_{\mathrm{test}}=20$)")
    ax2.bar(x + w / 2, n160_red, width=w, color=ORANGE_BRIGHT, label=r"Long ($n_{\mathrm{test}}=160$)")
    ax2.axhline(0, color="#1e293b", lw=0.9)
    for i, (v1, v2) in enumerate(zip(id_red, n160_red)):
        ax2.text(i - w / 2, v1 + 2.5, f"+{v1:.0f}%", ha="center", va="bottom", fontsize=7.6, color=BLUE)
        if v2 >= 0:
            ax2.text(i + w / 2 + 0.04, v2 + 2.5, f"+{v2:.0f}%", ha="center", va="bottom", fontsize=7.6, color="#c2410c")
        else:
            ax2.text(i + w / 2, v2 - 3.0, f"{v2:.0f}%", ha="center", va="top", fontsize=7.6, color="#c2410c")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _ in bar_cfgs], fontsize=8.0)
    ax2.set_ylim(-78, 50)
    ax2.set_ylabel("Error reduction (%) vs. baseline")
    ax2.set_title("(b) Step-Size Decay vs. Tail Preservation")
    style_ax(ax2)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.4)

    save_fig(fig, "fig3_tradeoff_decay")


# ===========================================================================
# FIGURE 4: Nonlinear Softmax 3-Regime Boundary & Label Sensitivity J(T_test)
# ===========================================================================
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.15), gridspec_kw={"wspace": 0.28})
    items = [
        ("4", "Bare NoisyPre T=4"),
        ("4", "Stable NoisyPre T=4"),
        ("2", "Stable CleanPre T=2"),
        ("4", "Stable CleanPre T=4"),
        ("8", "Stable CleanPre T=8"),
        ("Unif", "Stable CleanPre Unif[1..16]"),
    ]
    xs = np.arange(len(items))
    w = 0.34

    # Panel (a): Noisy MSE
    v4_a = [exp2[k]["summary"]["noisy05"]["4"][0] for _, k in items]
    v64_a = [exp2[k]["summary"]["noisy05"]["64"][0] for _, k in items]
    ax1.bar(xs - w / 2, v4_a, width=w, color=LIGHT_GRAY, label=r"$T_{\mathrm{test}}=4$")
    bars_a = ax1.bar(xs + w / 2, v64_a, width=w, color=BLUE, label=r"$T_{\mathrm{test}}=64$")
    for bar, v in zip(bars_a, v64_a):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1e3a8a")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for lbl, _ in items])
    ax1.set_ylim(0, 1.25)
    ax1.set_ylabel(r"Noisy test MSE ($\sigma=0.5$)")
    ax1.set_title("(a) Softmax Noisy MSE")
    style_ax(ax1)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.4)

    # Panel (b): Label Sensitivity J(T_test) (exact same 6 models, capped break bar for T=2 = 3.49)
    v4_b = [exp2[k]["summary"]["jac_sq"]["4"][0] for _, k in items]
    v64_b = [exp2[k]["summary"]["jac_sq"]["64"][0] for _, k in items]
    ymax2 = 0.65
    v64_plot = [min(v, ymax2) for v in v64_b]
    ax2.bar(xs - w / 2, v4_b, width=w, color=LIGHT_GRAY, label=r"$T_{\mathrm{test}}=4$")
    bars_b = ax2.bar(xs + w / 2, v64_plot, width=w, color=ORANGE_BRIGHT, label=r"$T_{\mathrm{test}}=64$")
    for bar, v in zip(bars_b, v64_b):
        cx = bar.get_x() + bar.get_width() / 2
        if v > ymax2:
            # Diagonal white axis-break slash near top of bar
            ax2.plot([cx - w * 0.55, cx + w * 0.55], [ymax2 - 0.08, ymax2 - 0.05], color="white", lw=2.2, zorder=4)
            ax2.plot([cx - w * 0.55, cx + w * 0.55], [ymax2 - 0.11, ymax2 - 0.08], color="white", lw=2.2, zorder=4)
            ax2.text(cx, ymax2 + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#9a3412")
        else:
            ax2.text(cx, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#9a3412")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for lbl, _ in items])
    ax2.set_ylim(0, 0.72)
    ax2.set_ylabel(r"Label Sensitivity $J(T_{\mathrm{test}})$")
    ax2.set_title(r"(b) Label Sensitivity $J(T_{\mathrm{test}})$")
    style_ax(ax2)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.4)

    # Clean 2-line group brackets below both panels (zero overlap with xlabel)
    for ax, col_main in [(ax1, BLUE), (ax2, "#c2410c")]:
        ax.set_xlabel(r"Training depth $T_{\mathrm{train}}$", labelpad=30)
        trans = ax.get_xaxis_transform()
        for (x0, x1, txt, col) in [
            (-0.40, 0.40, "Std.\nPre", SLATE),
            (0.60, 1.40, "Post\n(Noisy)", SLATE),
            (1.62, 5.38, "Input-Injected Post-Norm\n(Noiseless Pretraining)", col_main),
        ]:
            ax.plot([x0, x1], [-0.14, -0.14], transform=trans, color=col, lw=1.1, clip_on=False)
            ax.text((x0 + x1) / 2, -0.17, txt, transform=trans, ha="center", va="top", fontsize=6.4, fontweight="bold", color=col, clip_on=False, linespacing=1.15)

    save_fig(fig, "fig4_softmax_boundary")


# ===========================================================================
# FIGURE 5: Real-World Multi-Class ICL — Mirror-Image Accuracy vs. log10 J(T)
# ===========================================================================
def make_fig5():
    fig, axes = plt.subplots(2, 2, figsize=(6.75, 2.80), sharex="col",
                             gridspec_kw={"hspace": 0.14, "wspace": 0.24})
    t_vals = ["4", "8", "16", "32", "64"]
    xs = np.arange(len(t_vals))

    # Unified CleanPre (standard real-label pretraining) across BOTH datasets — zero cherry-picking!
    cols_cfg = [
        (0, "CIFAR100_Unseen", "(a) CIFAR-100, Unseen Classes"),
        (1, "FashionMNIST", "(b) Fashion-MNIST, Held-Out Test"),
    ]
    series = [
        ("CleanPre T=4", RED, "o", r"Fixed $T_{\mathrm{train}}=4$"),
        ("CleanPre Unif[1..16]", BLUE, "s", r"Random-depth $\mathrm{Unif}[1,16]$"),
    ]

    cifar_unif4500 = load("icl_cifar_random_depth.json")["result"]

    for ci, ds_key, title in cols_cfg:
        d_ds = dict(exp4["datasets"][ds_key]["models"])
        if ds_key == "CIFAR100_Unseen":
            d_ds["CleanPre Unif[1..16]"] = cifar_unif4500
        ax_top, ax_bot = axes[0, ci], axes[1, ci]
        for m_key, col, mk, lbl in series:
            accs = np.array([d_ds[m_key]["noisy_n16"][t]["acc"][0] * 100.0 for t in t_vals])
            stds = np.array([d_ds[m_key]["noisy_n16"][t]["acc"][1] * 100.0 for t in t_vals])
            ax_top.plot(xs, accs, marker=mk, ms=4.5, lw=1.9, color=col, label=lbl)
            ax_top.fill_between(xs, accs - stds, accs + stds, color=col, alpha=0.12)

            js = np.array([math.log10(max(1e-3, d_ds[m_key]["jac_sq"][t][0])) for t in t_vals])
            ax_bot.plot(xs, js, marker=mk, ms=4.5, lw=1.9, color=col)

        # Mark 2*J(4) early-stopping threshold for Random-Depth (entry in bottom legend, zero inline crowding)
        j4_unif = d_ds["CleanPre Unif[1..16]"]["jac_sq"]["4"][0]
        ax_bot.axhline(math.log10(2.0 * j4_unif), ls=":", lw=1.2, color=BLUE, alpha=0.85,
                       label=r"$2\,J(4)$ stop threshold" if ci == 0 else None)

        ax_top.set_title(title)
        ax_top.set_ylim(20, 90)
        ax_top.set_yticks([25, 50, 75])
        ax_top.set_yticklabels(["25%", "50%", "75%"])
        style_ax(ax_top)

        ax_bot.set_ylim(-0.5, 4.6)
        ax_bot.set_yticks([0, 1, 2, 3, 4])
        ax_bot.set_yticklabels([r"$10^0$", r"$10^1$", r"$10^2$", r"$10^3$", r"$10^4$"])
        ax_bot.set_xticks(xs)
        ax_bot.set_xticklabels(t_vals)
        ax_bot.set_xlabel(r"Test loop depth $T_{\mathrm{test}}$")
        style_ax(ax_bot)

        if ci == 0:
            ax_top.set_ylabel("Noisy accuracy (%)")
            ax_bot.set_ylabel(r"Label Sensitivity $J(T_{\mathrm{test}})$")

    h_top, l_top = axes[0, 0].get_legend_handles_labels()
    h_bot, l_bot = axes[1, 0].get_legend_handles_labels()
    fig.legend(h_top + h_bot, l_top + l_bot, loc="lower center", ncol=3, frameon=True,
               facecolor="white", edgecolor="#e2e8f0", bbox_to_anchor=(0.5, -0.13))
    save_fig(fig, "fig5_real_diagnostic")


def make_fig_spectrum_graft():
    spec = graft
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.20), gridspec_kw={"wspace": 0.28})

    # Panel (a): Learned Preconditioned Spectrum p_j * lambda_j (P >= 0, alpha=1.5)
    js = np.arange(1, len(spec["p1_lam"]) + 1)
    floor = 1e-4
    p1_l = np.clip(spec["p1_lam"], floor, None)
    p2_l = np.clip(spec["p2_lam"], floor, None)
    p16_l = np.clip(spec["p16_lam"], floor, None)

    ax1.axvspan(len(spec["lam"]) - spec["p2_zeros"] + 0.5, 100.5, color="#fee2e2", alpha=0.40, zorder=0)
    ax1.plot(js, p1_l, ls="--", lw=1.7, color=TEAL, label=r"$T_{\mathrm{train}}=1$ (closed-form)")
    ax1.plot(js, p2_l, lw=2.0, color=RED, label=r"$T_{\mathrm{train}}=2$")
    ax1.plot(js, p16_l, lw=1.9, color=BLUE, label=r"$T_{\mathrm{train}}=16$")
    ax1.set_yscale("log")
    ax1.set_xlim(1, 100)
    ax1.set_ylim(floor, 1.4)
    ax1.text(68, 2.2e-4, f"Pruned to 0\n({spec['p2_zeros']} tail coords)", ha="center", va="bottom",
             fontsize=7.4, fontweight="bold", color="#991b1b")
    ax1.set_xlabel(r"Eigenvalue index $j$")
    ax1.set_ylabel(r"Preconditioned weight $p_j\lambda_j$")
    ax1.set_title(r"(a) Learned Preconditioned Spectrum ($\alpha=1.5$)")
    style_ax(ax1, grid_axis="both")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95, fontsize=7.4)

    # Panel (b): Causal Tail Graft (P >= 0, stable prompts)
    cats = ["2-step risk\n" + r"$\mathcal{L}(T_{\mathrm{test}}=2)$", "Limiting risk\n" + r"$\mathcal{L}_\infty$"]
    pruned = [graft["graft"]["pruned"]["L_T2"], graft["graft"]["pruned"]["L_inf"]]
    grafted = [graft["graft"]["grafted"]["L_T2"], graft["graft"]["grafted"]["L_inf"]]
    control = graft["graft"]["control"]["L_inf"]
    reduction = (pruned[1] - grafted[1]) / pruned[1] * 100.0
    x = np.arange(len(cats))
    w = 0.32
    ax2.bar(x - w / 2, pruned, width=w, color=RED, label=r"Pruned $T_{\mathrm{train}}=2$")
    ax2.bar(x + w / 2, grafted, width=w, color=BLUE, label="Tail grafted")
    ax2.axhline(control, ls="--", lw=1.3, color=TEAL, label=r"Control $0.5\,P^\ast(1)$")

    for i, (vp, vg) in enumerate(zip(pruned, grafted)):
        ax2.text(i - w / 2, vp + 0.025, f"{vp:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#991b1b")
        ax2.text(i + w / 2, vg + 0.025, f"{vg:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e3a8a")

    ax2.annotate(
        f"-{reduction:.0f}%",
        xy=(1 + w / 2, 0.5 * (pruned[1] + grafted[1])),
        xytext=(1 + w / 2 + 0.02, 0.5 * (pruned[1] + grafted[1]) + 0.3),
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#15803d",
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.5),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylim(0.0, 1.24)
    ax2.set_ylabel(r"Excess risk $\mathcal{L}$")
    ax2.set_title(r"(b) Causal Tail Restoration")
    style_ax(ax2)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95, fontsize=7.3)

    save_fig(fig, "fig_spectrum_graft")


def make_fig3_split():
    # Single-column Speed vs. Context Extrapolation (Sec. 4.2)
    fig, ax1 = plt.subplots(1, 1, figsize=(3.35, 2.25))
    fr = figs23["frontier"]
    frontier_keys = ["Fixed T=2", "Fixed T=4", "Fixed T=8", "Fixed T=16"]
    fx = [fr[k]["id_T2"][0] for k in frontier_keys]
    fy = [fr[k]["n160_best"][0] for k in frontier_keys]
    ax1.plot(fx, fy, marker="o", ms=5.2, lw=2.0, color=BLUE, zorder=4)
    for (x, y, k, (dx, dy), ha) in [
        (fx[0], fy[0], r"$T_{\mathrm{train}}=2$", (0.003, 0.002), "left"),
        (fx[1], fy[1], r"$T_{\mathrm{train}}=4$", (0.003, 0.004), "left"),
        (fx[2], fy[2], r"$T_{\mathrm{train}}=8$", (0.001, 0.006), "center"),
        (fx[3], fy[3], r"$T_{\mathrm{train}}=16$", (0.002, 0.007), "right"),
    ]:
        ax1.text(x + dx, y + dy, k, fontsize=7.6, color="#1e3a8a", ha=ha, fontweight="bold")

    ru = fr["Rand Unif[1..16]"]
    ax1.scatter([ru["id_T2"][0]], [ru["n160_best"][0]], marker="D", s=42, color=ORANGE, zorder=5)
    ax1.text(ru["id_T2"][0] + 0.002, ru["n160_best"][0] - 0.005, "Random-Depth", fontsize=7.6, color="#b45309", ha="left", va="top", fontweight="bold")

    runl = fr["Unlooped L=4"]
    ax1.axhline(runl["n160_best"][0], color=RED, ls="--", lw=1.3, zorder=3)
    ax1.text(0.461, runl["n160_best"][0] - 0.003, r"Unlooped, $L=4$", fontsize=7.5, color="#991b1b", ha="right", va="top", fontweight="bold")

    ax1.annotate(
        "Better",
        xy=(0.371, 0.087),
        xytext=(0.384, 0.098),
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#15803d",
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.3),
    )
    ax1.set_xlim(0.365, 0.465)
    ax1.set_ylim(0.082, 0.184)
    ax1.set_xlabel(r"2-step test risk $\mathcal{L}(T_{\mathrm{test}}=2)$")
    ax1.set_ylabel("Long-context best-depth risk")
    ax1.set_title("Speed vs. Context Extrapolation")
    style_ax(ax1, grid_axis="both")
    save_fig(fig, "fig3a_frontier")

    # Appendix Step-Size Decay figure (parameter c in {0.2, 0.5, 1.0})
    fig, ax2 = plt.subplots(1, 1, figsize=(4.5, 2.25))
    inter = figs23["interventions"]
    b_id = inter["Baseline T=4"]["ID_T64"][0]
    b_n160 = inter["Baseline T=4"]["n160_best"][0]
    bar_cfgs = [
        ("Decay\n" + r"$c=0.2$", "Decay 0.2"),
        ("Decay\n" + r"$c=0.5$", "Decay 0.5"),
        ("Decay\n" + r"$c=1.0$", "Decay 1.0"),
        ("Tail-Pres.\n" + r"$T_{\mathrm{train}}=16$", "Fixed T=16"),
    ]
    id_red = [(b_id - inter[k]["ID_T64"][0]) / b_id * 100.0 for _, k in bar_cfgs]
    n160_red = [(b_n160 - inter[k]["n160_best"][0]) / b_n160 * 100.0 for _, k in bar_cfgs]
    x = np.arange(len(bar_cfgs))
    w = 0.34
    ax2.bar(x - w / 2, id_red, width=w, color=BLUE, label=r"Same-len ($n_{\mathrm{test}}=20$)")
    ax2.bar(x + w / 2, n160_red, width=w, color=ORANGE_BRIGHT, label=r"Long ($n_{\mathrm{test}}=160$)")
    ax2.axhline(0, color="#1e293b", lw=0.9)
    for i, (v1, v2) in enumerate(zip(id_red, n160_red)):
        ax2.text(i - w / 2, v1 + 2.5, f"+{v1:.0f}%", ha="center", va="bottom", fontsize=7.6, color=BLUE)
        if v2 >= 0:
            ax2.text(i + w / 2 + 0.04, v2 + 2.5, f"+{v2:.0f}%", ha="center", va="bottom", fontsize=7.6, color="#c2410c")
        else:
            ax2.text(i + w / 2, v2 - 3.0, f"{v2:.0f}%", ha="center", va="top", fontsize=7.6, color="#c2410c")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _ in bar_cfgs], fontsize=8.0)
    ax2.set_ylim(-78, 50)
    ax2.set_ylabel("Error reduction (%) vs. baseline")
    ax2.set_title("Test-Time Step-Size Decay vs. Tail Preservation")
    style_ax(ax2)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.4)
    save_fig(fig, "fig_app_step_decay")


if __name__ == "__main__":
    make_fig1()
    make_fig_spectrum_graft()
    make_fig2()
    make_fig3()
    make_fig3_split()
    make_fig4()
    make_fig5()
    print("All ICML figures generated cleanly.")
