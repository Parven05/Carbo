# Carbo

[![AI-DECLARATION: pair](https://img.shields.io/badge/䷼%20AI--DECLARATION-pair-ffedd5?labelColor=ffedd5)](https://ai-declaration.md)

An educational prototype for training and evaluating machine learning models using draft construction datasets. It is intended for learning and experimentation only.

## Getting started

Requires Python 3.11–3.13.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

Run an experiment from the terminal.

```powershell
.venv\Scripts\python main.py train --dataset production
```

## Documentation

Start with the [beginner's guide](docs/guide.md) to learn how the models are trained, how to run an experiment and how to interpret the results.

See the [AI declaration](AI-DECLARATION.md) for details of AI involvement in the project.

## Project structure

| File or folder     | Purpose                                         |
| ------------------ | ----------------------------------------------- |
| `main.py`          | Application entry point                         |
| `app.py`           | Desktop interface                               |
| `training.py`      | Data preparation, model training and evaluation |
| `styles.qss`       | Interface styles                                |
| `data/`            | Five datasets and the source workbook           |
| `docs/`            | Learning guide and screenshots                  |
| `requirements.txt` | Python dependencies                             |

## Stack

Python · scikit-learn · pandas · NumPy · PySide6

[MIT License](LICENSE)
