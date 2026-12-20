# When Looping Breaks Benign Overfitting: Spectral Sharpening and Statistical Overthinking in Looped Transformers

Official code for *When Looping Breaks Benign Overfitting: Spectral Sharpening and Statistical Overthinking in Looped Transformers*.

Short multi-loop training prunes the spectral tail of the learned preconditioner, breaking benign overfitting so extra test-time loops degrade generalization even when hidden states remain bounded.

## Setup

```bash
pip install -r requirements.txt
python src/prepare_data.py
```

Linear experiments run on CPU; softmax, real-data ICL, and Ouro-1.4B experiments use CUDA when available. Optional environment variables: `RESULTS_DIR` (`./results`), `DATA_DIR` (`./data`), `FIG_DIR` (`./figures_out`), and standard `HF_HOME` for Hugging Face downloads.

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
@article{xiao2026looping,
  title   = {When Looping Breaks Benign Overfitting: Spectral Sharpening and Statistical Overthinking in Looped Transformers},
  author  = {Xiao, Haonan and Li, Chunlin},
  year    = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
