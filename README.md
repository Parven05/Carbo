# Carbo

An educational prototype for experimenting with regression models using construction datasets.

## Run

Requires Python 3.11–3.13.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

Train from the terminal.

```powershell
.venv\Scripts\python main.py train --dataset production
```

## Project structure

```text
main.py           Entry point
app.py            Desktop interface
training.py       Data preparation, training and evaluation
styles.qss        Interface styles
data/             Five datasets and the source workbook
requirements.txt  Dependencies
```

## Experiments

Compare six regression models using reproducible train/test splits, MAE, RMSE and R². The datasets cover production, factory transport, manufacturing, site transport and construction.

Targets are calculated from draft data for learning purposes.

## Stack

Python · scikit-learn · pandas · NumPy · PySide6

[MIT License](LICENSE)
