# Carbo

[![AI-DECLARATION: pair](https://img.shields.io/badge/䷼%20AI--DECLARATION-pair-ffedd5?labelColor=ffedd5)](https://ai-declaration.md)

An educational Python desktop application for training and evaluating regression models on draft construction datasets. It uses PySide6 and scikit-learn to explore supervised learning.

![Carbo preview](docs/images/carbo.png)

## Features

- Five datasets covering construction-related stages
- Six regressors, including a mean baseline
- Reproducible training and test splits
- Model comparison using MAE, RMSE and R²
- Desktop interface and command-line experiments

## Getting started

Requires Python 3.11–3.13.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

Run a terminal experiment with `.venv\Scripts\python main.py train --dataset production`.

Follow the [setup guide](docs/getting-started.md) for detailed instructions.

## Documentation

| Guide | Description |
| --- | --- |
| [Getting started](docs/getting-started.md) | Installation, desktop and terminal usage |
| [Architecture](docs/architecture.md) | Application components and training pipeline |
| [Learning regression](docs/guide.md) | Datasets, models and evaluation metrics |

## Limitations

- **Data quality.** The draft datasets contain calculated targets and may not represent measured real-world emissions.
- **Model evaluation.** The models learn a formula from features also used to construct the target. High R² on held-out draft rows cannot establish real-world accuracy. See [Learning regression](docs/guide.md).
- **Generalization.** A single seeded holdout split is used. Evaluation across multiple independent datasets or split seeds remains future work.
- **Scope.** The application supports educational regression experiments. Model persistence, deployment and production carbon-accounting validation are outside its current workflow.

## AI declaration

AI contributed to the project's collaborative development and documentation. See the [AI declaration](AI-DECLARATION.md) for details.

## License

Licensed under the [MIT License](LICENSE).
