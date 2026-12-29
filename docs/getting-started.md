# Getting started

[Back to README](../README.md)

## Requirements

Python 3.11–3.13 and Git. The application dependencies are listed in [requirements.txt](../requirements.txt).

## Build and run

Clone the repository, open a terminal in its root, and create a virtual environment.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

On Linux or macOS, use `python3 -m venv .venv` and `.venv/bin/python` in the remaining commands.

## First experiment

Select Production, choose **Compare all models**, and keep the default test size and seed. Then, click **Train and evaluate**. The table compares error metrics across models.

Run the same experiment from a terminal:

```powershell
.venv\Scripts\python main.py train --dataset production --test-size 0.2 --seed 42
.venv\Scripts\python main.py train --dataset production --model "Linear regression"
```

Dataset keys are `production`, `factory_transport`, `manufacturing`, `site_transport` and `construction`.

If Python reports a missing dependency, install the requirements using the same virtual environment that launches Carbo.

Compare models on the same split. Lower MAE and RMSE mean smaller errors. Try several random seeds to check how much the results vary.
