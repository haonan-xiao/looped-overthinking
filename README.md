# When Looping Breaks Benign Overfitting: Spectral Sharpening and Statistical Overthinking in Looped Transformers

[![arXiv](https://img.shields.io/badge/arXiv-2612.33405-b31b1b.svg)](https://arxiv.org/abs/2612.33405)

Official code for [When Looping Breaks Benign Overfitting: Spectral Sharpening and Statistical Overthinking in Looped Transformers](https://arxiv.org/abs/2612.33405) (Haonan Xiao, Chunlin Li).

Short multi-loop training prunes the spectral tail of the learned preconditioner, breaking benign overfitting so extra test-time loops degrade generalization even when hidden states remain bounded.

![Spectral sharpening and statistical overthinking](assets/overview.png)

## Setup

```bash
pip install -r requirements.txt
python src/prepare_data.py
```

Tested with Python 3.11 and PyTorch 2.5–2.6. Linear scripts run on CPU (~2–5 min each); softmax and real-data ICL scripts use one GPU (~10–25 min each on an A100); `ouro_*.py` requires one GPU with >=16 GB VRAM and downloads `ByteDance/Ouro-1.4B` (`trust_remote_code=True`) and AG News via Hugging Face. Optional environment variables: `RESULTS_DIR` (`./results`), `DATA_DIR` (`./data`), `FIG_DIR` (`./figures_out`), and `HF_HOME`.

## Reproducing the Paper

Run all commands from the repository root. Each script writes a JSON summary to `RESULTS_DIR`.

```bash
# Linear theory, full-matrix linear attention, and Digits regression
python src/linear_diagonal_suite.py       # Fig. 1
python src/nonneg_tail_graft.py           # Fig. 2
python src/linear_frontier.py             # Figs. 3, 4 & Appendix step-decay figure
python src/linear_attention_full_matrix.py && SECTIONS=1 python src/stability_diagnostics.py  # Table 1
python src/digits_regression.py           # Table 8

# Nonlinear softmax Transformers
python src/softmax_regression.py          # Fig. 5
python src/softmax_variance_decomp.py     # Table 2 & Table 5
python src/softmax_context_depth.py       # Tail-gradient-floor ablations
python src/softmax_prelude_coda.py        # Table 9

# Real-data 4-way ICL (CIFAR-100, Fashion-MNIST, 20 Newsgroups)
python src/icl_classification.py && python src/icl_cifar_random_depth.py                      # Fig. 6
python src/icl_deep_loop_curriculum.py && SECTIONS=4 python src/stability_diagnostics.py      # Table 4
python src/adaptive_stopping_baselines.py # Table 6

# Open-weight looped LLM probe (ByteDance/Ouro-1.4B)
python src/ouro_probe.py                  # Table 3
python src/ouro_context_sweep.py          # Table 7

# Render all paper figures (PDF/PNG) into FIG_DIR
python scripts/make_figures.py
```

On Windows PowerShell, set `SECTIONS` with `$env:SECTIONS="1"; python src/stability_diagnostics.py`.

## Citation

```bibtex
@misc{xiao2026loopingbreaksbenignoverfitting,
  title         = {When Looping Breaks Benign Overfitting: Spectral Sharpening and Statistical Overthinking in Looped Transformers},
  author        = {Haonan Xiao and Chunlin Li},
  year          = {2026},
  eprint        = {2612.33405},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ML},
  url           = {https://arxiv.org/abs/2612.33405}
}
```

## License

MIT. See [LICENSE](LICENSE).
