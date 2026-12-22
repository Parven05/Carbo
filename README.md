# Carbon ML Lab

A Python prototype for learning machine learning through construction-related regression experiments.

## Features

- Train and compare six regression models, including a mean baseline.
- Explore preprocessing, reproducible train/test splits and model evaluation.
- Compare MAE, RMSE, R² and sample predictions.

## Getting started

Requires Python 3.11–3.13.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

Run an experiment from the terminal.

```powershell
.venv\Scripts\python -m train --stage A1
```

## Datasets

| Stage | Dataset |
| :--- | :--- |
| A1 | Production |
| A2 | Transport to factory |
| A3 | Manufacturing |
| A4 | Transport to site |
| A5 | Construction |

The draft datasets use calculated emission targets for learning purposes. Model results are experimental and do not establish real-world emissions accuracy.

## Built with

Python · scikit-learn · pandas · NumPy · PySide6

## License

[MIT](LICENSE)
