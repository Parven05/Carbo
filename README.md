# Carbon ML Lab

An educational prototype for learning supervised machine learning with construction-related datasets. The project uses regression to explore training, preprocessing, evaluation, and model comparison.

The bundled draft datasets contain input features rather than measured emission targets. Each exercise calculates its target by multiplying selected numeric features, then trains regressors to approximate that formula. The results are useful for studying model behavior and do not establish real-world carbon accounting accuracy.

## Setup

Use Python 3.11–3.13. From the repository directory, create an environment and install the dependencies.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

The graphical lab lets you choose one of five datasets, select a regression model or compare all models, adjust the test split, set a random seed, and inspect metrics and example predictions.

## Training from the command line

```powershell
.venv\Scripts\python -m train --stage A1
.venv\Scripts\python -m train --stage A3 --model "Random forest" --test-size 0.3 --seed 42
```

The original individual scripts under `train/` also run the corresponding stages.

| Stage | Dataset | Target formula |
| --- | --- | --- |
| A1 | Production | Mass × factor |
| A2 | Transport to factory | Mass × distance × fuel rate × factor |
| A3 | Manufacturing | Quantity × fuel rate × hours × factor |
| A4 | Transport to site | Mass × distance × fuel rate × factor |
| A5 | Construction | Quantity × fuel rate × hours × factor |

## Learning workflow

1. Load the corresponding CSV from `data/` and select the category and numeric features. Remove invalid and duplicate feature rows.
2. Calculate the illustrative target from the numeric features.
3. Split into training and held-out test rows using a reproducible random seed.
4. Fit one-hot encoding and scaling on the training data through a scikit-learn pipeline.
5. Train the selected regressors using the same split. Compare the mean baseline, linear regression, K-nearest neighbors, decision tree, random forest and gradient boosting.
6. Examine the held-out metrics and prediction errors. MAE and RMSE measure error magnitude. R² measures explained variation and can be negative.

Experiment with the random seed and test fraction to see how metrics change. Exact duplicate examples are removed before splitting, but similar observations can occur in both subsets. This is an introductory holdout evaluation.

The A4 transport dataset contains many repeated examples (1,000 source rows and 78 unique feature rows), making it a useful exercise in how dataset quality affects training and evaluation.

The historical pickle files in `models/` are retained for reference. The lab trains new models in memory from raw data, so running it does not require loading old serialized models.

## Optional packaging

```powershell
.venv\Scripts\python -m pip install pyinstaller
.venv\Scripts\python -m PyInstaller main.spec
.venv\Scripts\python release.py
```

The release script creates a source archive in `release/` and includes the executable if it has been built.
