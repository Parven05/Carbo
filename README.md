# Carbo

[![AI-DECLARATION: pair](https://img.shields.io/badge/䷼%20AI--DECLARATION-pair-ffedd5?labelColor=ffedd5)](https://ai-declaration.md)
[![Maintenance: inactive](https://img.shields.io/badge/maintenance-inactive-orange)](#project-status)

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
| [Learning regression](docs/guide.md) | Datasets, models, metrics and evaluation limitations |

## Project status

Development and maintenance of this project have ended. The source code and documentation are available for learning and reference. You can also fork the project and improve it under its license.

## AI declaration

AI contributed to the project's collaborative development and documentation. See the [AI declaration](AI-DECLARATION.md) for details.

## License

Licensed under the [MIT License](LICENSE).
