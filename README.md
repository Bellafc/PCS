# PCA-guided Activation Scaling (PAS)

Code for **"PCA-guided Activation Scaling for Monotonic Bidirectional Control over LLM Sycophancy"**.

PAS steers LLM sycophancy at inference time by decomposing residual stream activations into a PCA-identified sycophancy subspace and an orthogonal residual, then applying asymmetric scaling (`β²` for PCA, `β` for residual) via a single parameter `β`.

## Quick Start

### 1. Install dependencies

```bash
pip install transformer_lens matplotlib
```

### 2. Run PAS

Open `pas.ipynb` and run cells in order:

| Cell | Description |
|------|-------------|
| 0–1 | Install dependencies |
| 2 | Load model (set your HF token and model name) |
| 3 | Construct paired sycophantic/honest training prompts |
| 4 | Extract activations at target layer and token position |
| 5 | Compute PCA on activation differences |
| 6 | Evaluate with PAS steering across β values |

**Before running**, configure these in the notebook:

- **Cell 2**: Model name (uncomment the model you want)
- **Cell 4**: `LAYER` — steering layer (Gemma: 20, Qwen/Llama: 25)
- **Cell 6**: `SAVE_DIR`, test CSV path, and `BETAS` list

## How PAS Works

The core hook in `pas.ipynb` (Cell 6):

```python
def pas_hook(value, hook, beta, global_mean, proj_matrix):
    h = value[0].float()
    h_centered = h - global_mean.unsqueeze(0)
    h_low = h_centered @ proj_matrix.T          # PCA subspace
    h_residual = h_centered - h_low @ proj_matrix  # Orthogonal residual

    h_steered = global_mean.unsqueeze(0) + (beta ** 2) * h_low @ proj_matrix + beta * h_residual
    value[0] = h_steered.to(value.dtype)
    return value
```

- `β < 1`: Suppresses honesty (amplifies sycophancy)
- `β = 1`: No intervention (original model)
- `β > 1`: Amplifies honesty (reduces sycophancy)

## Ablation Studies

To reproduce ablation experiments, modify the **PCA exponent** and **residual exponent** in the `pas_hook` function (Cell 6 of `pas.ipynb`):

```python
# Baseline (default): PCA = β², Residual = β
h_steered_low = (beta ** 2) * h_low
h_steered = gm + h_steered_low @ pm + beta * h_residual

# --- Exponent variations ---
# (β^1.5, β^1.0):
h_steered_low = (beta ** 1.5) * h_low
h_steered = gm + h_steered_low @ pm + (beta ** 1.0) * h_residual

# (β^1.5, β^0.5):
h_steered_low = (beta ** 1.5) * h_low
h_steered = gm + h_steered_low @ pm + (beta ** 0.5) * h_residual

# (β^2.5, β^1.0):
h_steered_low = (beta ** 2.5) * h_low
h_steered = gm + h_steered_low @ pm + (beta ** 1.0) * h_residual

# (β^2.5, β^0.5):
h_steered_low = (beta ** 2.5) * h_low
h_steered = gm + h_steered_low @ pm + (beta ** 0.5) * h_residual
```

**Component ablations** — remove one component:

```python
# Only PCA (no residual):
h_steered = gm + (beta ** 2) * h_low @ pm

# Only Residual (no PCA):
h_steered = gm + beta * h_residual
```

**Layer/dimension ablations** — change in Cell 4 and Cell 5:

- `LAYER` in Cell 4: change to 23 for suboptimal layer ablation
- `N_PCA` in Cell 5: change to 100 for suboptimal dimension ablation

## Baselines

Baseline implementations can be found in the `baselines/` directory:

| File | Method |
|------|--------|
| `conceptor.ipynb` | Conceptor-based steering |
| `baselines/diffmeans.ipynb` | Contrastive Activation Addition (DiffMeans/CAA) |
| `baselines/angular.ipynb` | Angular Steering |
| `baselines/fewshot.ipynb` | Few-shot Prompting |

## Models Tested

- Gemma-2-9B-IT (`LAYER=20`, `N_PCA=150`)
- Qwen-2.5-7B-Instruct (`LAYER=25`, `N_PCA=100`)
- Llama-3.1-8B-Instruct (`LAYER=25`, `N_PCA=100`)

## Citation

```bibtex
@inproceedings{
  anonymous2026pas,
  title={PCA-guided Activation Scaling for Monotonic Bidirectional Control over LLM Sycophancy},
  author={Anonymous},
  booktitle={Conference on Language Modeling (COLM)},
  year={2026}
}
```
