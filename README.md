# RNA Recycling — Numerical Experiments

Numerics for the diffusion/sink–source model with a finite-capacity step closure (D1 baseline + hooks for D2/D3).

## Quickstart (with `uv`)

```bash
# 1) Create local venv and install deps
uv sync --dev

# 2) Install pre-commit hooks (ruff/black/nbstripout)
uv run pre-commit install

# 3) Run tests
uv run test

# 4) Run a demo simulation (D1 spectral solver) and plot
uv run simulate
```

## Project layout

```
rna-recycling-template/
├─ src/rna_recycling/
│  ├─ __init__.py
│  ├─ functions.py             # convenience re-exports
│  ├─ geometry.py              # Θ(ε,d), Ψ(d/ε), S0, Sd, ΩK
│  ├─ kernels.py               # gaussian kernel (continuous + discrete on grid)
│  ├─ closure.py               # step-closure j = min(k_cap c_ε, J_max)
│  ├─ projection.py            # K-convolution observables (c_ε etc.)
│  ├─ params.py                # dataclasses for model parameters
│  ├─ solvers/
│  │  ├─ d1_fft.py             # 3D periodic spectral solver (normal diffusion)
│  │  ├─ fractional_time.py    # scaffolding for RL/tempered operators
│  ├─ cli.py                   # CLI entrypoint: run demo D1 sim
├─ tests/
│  └─ test_geometry.py
├─ notebooks/
│  └─ 01_sanity_check.ipynb
├─ .github/workflows/ci.yml
├─ .vscode/settings.json
├─ .pre-commit-config.yaml
├─ pyproject.toml
├─ README.md
├─ LICENSE
└─ .gitignore
```

## VS Code

Open the folder, then:
- Select interpreter: `.venv/bin/python` (or use **Python: Select Interpreter**).
- Recommended tasks:
  - **Run tests**: `uv run test`
  - **Lint**: `uv run lint`
  - **Format**: `uv run fmt`

## CI

GitHub Actions workflow installs `uv`, syncs deps, lints and runs tests on each push/PR.