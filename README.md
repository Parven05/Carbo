# Carbo

<p align="center">
  <img src="docs/images/carbo.png" alt="Carbo showing a linear regression experiment" width="550">
</p>

An educational prototype for training and evaluating machine learning models using draft construction datasets. Built solely for learning and experimentation, with production use and real-world emissions assessment outside its scope.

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

## AI assistance

Carbo is a revival of an older personal project with assistance from GPT Sol, primarily for the GUI implementation, with additional support for training code, documentation and packaging.

[MIT License](LICENSE)
