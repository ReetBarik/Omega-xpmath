# Figures

Measured figures are stored by GPU generation:

- `GB300/` — current story and analysis figures (perf, digits, stability, …)
- `GB200/` — placeholder for forthcoming GB200 comparisons

Regenerate GB300 figures with:

```bash
python3 analysis/make_perf_figures.py --results results/GB300 --out figures/GB300
python3 analysis/plot_stability.py --results results/GB300/stability --out figures/GB300
```
