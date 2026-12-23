# Architecture

[Back to README](../README.md)

Carbo has a PySide6 desktop interface and a command-line interface. Both call the same regression experiment functions.

## Project structure

| Component | Responsibility |
| --- | --- |
| [main.py](../main.py) | Parses command-line options or launches the GUI. |
| [app.py](../app.py) | Desktop interface and experiment results. |
| [training.py](../training.py) | Dataset definitions, preprocessing, model training and evaluation. |
| [styles.qss](../styles.qss) | Qt interface styling. |
| [data/](../data/) | Draft CSV datasets and their source workbook. |
| [requirements.txt](../requirements.txt) | Python dependencies. |

## Experiment lifecycle

1. `load_dataset()` reads the chosen CSV, selects defined features, strips category whitespace and converts numeric values. It removes invalid rows and duplicates.
2. The target is calculated by multiplying the selected numeric columns for each valid example.
3. `run_experiment()` splits the features and targets into training and test rows using the selected seed.
4. `build_pipeline()` creates a scikit-learn pipeline with StandardScaler for numeric inputs and OneHotEncoder for categorical inputs.
5. Each model learns from the training rows, predicts the test targets, and receives MAE, RMSE and R² scores.
6. Results are sorted by MAE and returned to the calling interface.

Each run returns an `Experiment` containing row counts, actual target values and a list of `ModelResult` objects holding metrics and predictions.

## Extending the experiment

The dataset feature definitions are stored in the `DATASETS` dictionary. Regressor constructors are found in the `MODELS` dictionary. Ensure that new model constructors are compatible with the seed argument and the preprocessing pipeline. Then, the shared training function can run the same experiment from either interface.

The draft datasets use calculated targets. See [learning regression](guide.md) for interpreting the evaluation.