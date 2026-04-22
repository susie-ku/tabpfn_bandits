# Neural Posterior Sampling with TabPFN

Comparison of exploration strategies in the K-armed Gaussian bandit.
Four policies are evaluated: ε-greedy, UCB1, Gaussian Thompson Sampling (GTS),
and **TabPFN-TS** — Thompson Sampling over the predictive distribution of a
pre-trained tabular transformer.

## Setup

```bash
pip install -r requirements.txt
```

TabPFN requires a HuggingFace token for the first download:
```bash
export HF_TOKEN=hf_...
```

## Usage

```bash
# Main stationary experiment (all 4 policies, mean ± std over 20 seeds)
python main.py

# Skip the main experiment and run only a sweep
python main.py --skip-main --sweep-k

# All experiments at once
python main.py --sweep-k --sweep-prior --nonstationary
```

All plots are saved to `results/`.

## Experiments

| Flag | Description | Output |
|---|---|---|
| *(default)* | Stationary bandit, 4 policies | `cumulative_regret.png`, `final_regret_bar.png`, `per_step_regret.png` |
| `--sweep-k` | Final regret vs number of arms K | `k_sweep.png` |
| `--sweep-prior` | GTS sensitivity to prior misspecification | `prior_sweep.png` |
| `--nonstationary` | Random-walk drift, sliding-window variants | `nonstationary_regret.png` |

## Key options

| Option | Default | Description |
|---|---|---|
| `--K` | 3 | Number of arms |
| `--steps` | 200 | Horizon T |
| `--n-seeds` | 20 | Seeds for baseline averaging (TabPFN always uses 1) |
| `--noise-std` | 0.1 | Reward noise σ |
| `--no-tabpfn` | — | Skip TabPFN-TS |
| `--device` | auto | PyTorch device (`cpu`, `cuda`) |
| `--drift-std` | 0.02 | Per-step drift for `--nonstationary` |
| `--window` | 50 | Sliding-window size W |
| `--show` | — | Open plots interactively after saving |

## Code structure

```
bandit.py      — GaussianBandit, NonStationaryBandit
policies.py    — all algorithms + run_multi_seed
plot.py        — all plot functions
main.py        — entry point, experiment runners
```

## Report and slides

LaTeX source: `report.tex`, `slides.tex`.
Compile with:
```bash
pdflatex report.tex && pdflatex report.tex
```
