# When Looping Breaks Benign Overfitting: Spectral Sharpening and Statistical Overthinking in Looped Transformers

Code for the paper by Haonan Xiao (Iowa State University) and Chunlin Li (University of Virginia).

## Summary

A looped Transformer reuses one block for $T$ loops, so test-time depth can differ from training depth.
We show that training at a short loop depth *sharpens* the learned spectrum: the preconditioner prunes the
tail of the covariance spectrum, which removes the benign-overfitting behavior that protects the fixed point.
Extra test-time loops then amplify label noise even when the hidden state stays bounded and convergent.
We call this failure **statistical overthinking**, as opposed to dynamical failure (divergence or forgetting
the prompt).

The repository contains code for every experiment in the paper:

- exact linear theory on diagonal preconditioners (spectral sharpening, causal tail graft,
  context-length × depth extrapolation, speed-extrapolation frontier, step-size decay);
- trained full-matrix linear attention and non-Gaussian (Digits) regression;
- nonlinear softmax Transformers (Standard Pre-Norm versus Input-Injected Post-Norm, 2D context × depth grid,
  untied prelude/coda ablation);
- real-data 4-way in-context classification (CIFAR-100, Fashion-MNIST, 20 Newsgroups), the label-sensitivity
  diagnostic and per-prompt adaptive stopping baselines;
- a probe of the open-weight looped language model `ByteDance/Ouro-1.4B`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Install a `torch` build that matches your CUDA version from <https://pytorch.org>. The linear experiments
run on CPU in float64. The softmax, real-data and Ouro experiments use a CUDA GPU when one is available.

## Configuration

All scripts read two optional environment variables.

| Variable | Default | Meaning |
| --- | --- | --- |
| `RESULTS_DIR` | `./results` | Directory for JSON summaries written by `src/` scripts and read by `scripts/make_figures.py` |
| `DATA_DIR` | `./data` | Directory for downloaded datasets and cached features |

Model and dataset downloads from the Hugging Face Hub follow the standard `HF_HOME` / `HF_HUB_CACHE` variables.
`FIG_DIR` (default `./figures_out`) sets the output directory of `scripts/make_figures.py`.

## Dataset preparation

```bash
python src/prepare_data.py
```

This downloads CIFAR-100, Fashion-MNIST, the ImageNet ResNet-18 weights and 20 Newsgroups into `DATA_DIR`.
CIFAR-100 and 20 Newsgroups features are extracted and cached on first use. UCI Digits ships with
scikit-learn, and AG News (Ouro probe) is downloaded by `datasets` on first use.

## Reproducing the paper

Run every command from the repository root. Each `src/` script writes one JSON summary to `RESULTS_DIR`;
`scripts/make_figures.py` then renders the figures.

### Figures

| Paper item | Command | Output |
| --- | --- | --- |
| Fig. 1: spectral sharpening ($R_{10}$ versus $T_{\mathrm{train}}$) | `python src/linear_diagonal_suite.py` | `linear_diagonal_suite.json` |
| Fig. 2: causal tail graft | `python src/nonneg_tail_graft.py` | `nonneg_tail_graft.json` |
| Fig. 3: 2D context-length × depth extrapolation | `python src/linear_frontier.py` | `linear_frontier.json` |
| Fig. 4: speed-extrapolation frontier and step-size decay | `python src/linear_frontier.py` | `linear_frontier.json` |
| Fig. 5: Pre-Norm versus Input-Injected Post-Norm, Label Sensitivity | `python src/softmax_regression.py` | `softmax_regression.json` |
| Fig. 6: real-data 4-way ICL | `python src/icl_classification.py` and `python src/icl_cifar_random_depth.py` | `icl_classification.json`, `icl_cifar_random_depth.json` |
| Appendix figure: step-size decay | `python src/linear_frontier.py` | `linear_frontier.json` |
| All figure files (PDF and PNG) | `python scripts/make_figures.py` | `figures_out/` |

`scripts/make_figures.py` reads the summaries of `linear_diagonal_suite`, `nonneg_tail_graft`, `linear_frontier`,
`softmax_regression`, `icl_classification` and `icl_cifar_random_depth`, so run those six scripts first.
It writes `fig1_spectral_sharpening`, `fig_spectrum_graft`, `fig2_2d_extrapolation`, `fig3_tradeoff_decay`,
`fig3a_frontier`, `fig4_softmax_boundary`, `fig5_real_diagnostic` and `fig_app_step_decay`.

### Tables

| Paper item | Command | Output |
| --- | --- | --- |
| Table 1: full-matrix linear attention | `python src/linear_attention_full_matrix.py` (risks) and `SECTIONS=1 python src/stability_diagnostics.py` (convergent-prompt share and risk) | `linear_attention_full_matrix.json`, `stability_diagnostics.json` |
| Table 2: Ouro-1.4B probe ($n=24$) | `python src/ouro_probe.py` | `ouro_probe.json` |
| Table 3: 4,500-step deep-loop summary | `python src/icl_deep_loop_curriculum.py`, `python src/icl_cifar_random_depth.py` and `SECTIONS=4 python src/stability_diagnostics.py` | `icl_deep_loop_curriculum.json`, `icl_cifar_random_depth.json`, `stability_diagnostics.json` |
| Table 4: softmax 2D context × depth | `python src/softmax_context_depth.py` | `softmax_context_depth.json` |
| Table 5: per-prompt adaptive stopping baselines | `python src/adaptive_stopping_baselines.py` | `adaptive_stopping_baselines.json` |
| Table 6: Ouro-1.4B nested context-length sweep, $n \in \{12, 24, 48\}$ | `python src/ouro_context_sweep.py` | `ouro_context_sweep.json` |
| Table 7: Digits non-Gaussian regression | `python src/digits_regression.py` | `digits_regression.json` |
| Table 8: untied prelude/coda ablation | `python src/softmax_prelude_coda.py` | `softmax_prelude_coda.json` |

Tables 3 to 8 are appendix tables; Tables 1 and 2 appear in the main text. On Windows PowerShell, set `SECTIONS` with `$env:SECTIONS="1"; python src/stability_diagnostics.py`.

Example, with a custom output location:

```bash
export RESULTS_DIR=/path/to/results DATA_DIR=/path/to/data
python src/prepare_data.py
python src/linear_diagonal_suite.py
python scripts/make_figures.py
```

## Repository layout

```
src/
  linear_diagonal_suite.py          diagonal-preconditioner theory: R_10 sweep, extrapolation grid, interventions
  linear_frontier.py                five-seed grid, speed-extrapolation frontier, step-size decay
  nonneg_tail_graft.py              P >= 0 learned spectra and the causal tail graft
  linear_attention_full_matrix.py   free-matrix linear looped attention
  digits_regression.py              Digits (non-Gaussian) regression
  softmax_regression.py             Pre-Norm versus Input-Injected Post-Norm softmax Transformers
  softmax_context_depth.py          2D context-length × depth grid for softmax
  softmax_prelude_coda.py           untied prelude/coda ablation
  stability_diagnostics.py          contraction, Jacobian, gradient-spectrum and fixed-depth controls
  icl_classification.py             real-data 4-way ICL and the label-sensitivity diagnostic
  icl_cifar_random_depth.py         CIFAR-100 with randomized training depth
  icl_deep_loop_curriculum.py       deep-loop training with a depth warmup
  adaptive_stopping_baselines.py    per-prompt stopping rules
  ouro_probe.py                     Ouro-1.4B probe
  ouro_context_sweep.py             Ouro-1.4B nested context-length sweep
  prepare_data.py                   dataset download
  spectrum_utils.py                 shared spectrum and prompt-sampling helpers
scripts/
  make_figures.py                   figures from the JSON summaries
```

## Citation

```bibtex
@article{xiao2026looping,
  title   = {When Looping Breaks Benign Overfitting: Spectral Sharpening and Statistical Overthinking in Looped Transformers},
  author  = {Xiao, Haonan and Li, Chunlin},
  year    = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
