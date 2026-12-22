"""Shared regression experiments for the five construction datasets."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]

TRANSPORT_FEATURES = (
    "Mass_used", "Distance_traveled", "Fuel_consumption_rate",
    "Carbon_emission_factor",
)
EQUIPMENT_FEATURES = (
    "Quantity", "Fuel_consumption_rate", "Hours_of_operation",
    "Carbon_emission_factor",
)


@dataclass(frozen=True)
class Stage:
    name: str
    filename: str
    category: str
    numeric: tuple[str, ...]

    @property
    def features(self) -> tuple[str, ...]:
        return (self.category, *self.numeric)


STAGES = {
    "A1": Stage(
        "Production", "A1-Production-Training.csv", "Raw_material",
        ("Mass_used", "Carbon_emission_factor"),
    ),
    "A2": Stage(
        "Transport to factory", "A2-Transportation-to-Factory-Training.csv",
        "Raw_material", TRANSPORT_FEATURES,
    ),
    "A3": Stage(
        "Manufacturing", "A3-Manufacturing-Training.csv",
        "Manufacturing_equipment", EQUIPMENT_FEATURES,
    ),
    "A4": Stage(
        "Transport to site", "A4-Transportation-to-Site-Training.csv",
        "Materials", TRANSPORT_FEATURES,
    ),
    "A5": Stage(
        "Construction", "A5-Construction-Training.csv", "Machinery",
        EQUIPMENT_FEATURES,
    ),
}

MODEL_NAMES = (
    "Mean baseline", "Linear regression", "K-nearest neighbors",
    "Decision tree", "Random forest", "Gradient boosting",
)


@dataclass
class ModelResult:
    name: str
    mae: float
    rmse: float
    r2: float
    predictions: np.ndarray


@dataclass
class Experiment:
    train_size: int
    test_size: int
    removed_rows: int
    actual: np.ndarray
    results: list[ModelResult]


def load_dataset(stage: Stage) -> tuple[pd.DataFrame, pd.Series, int]:
    """Load usable unique observations and calculate the illustrative target."""
    raw = pd.read_csv(ROOT / "data" / stage.filename)
    features = raw.loc[:, list(stage.features)].copy()
    features[stage.category] = features[stage.category].astype("string").str.strip()
    numeric_columns = list(stage.numeric)
    features[numeric_columns] = features[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    numeric = features[numeric_columns]
    valid = (
        features[stage.category].notna()
        & features[stage.category].ne("")
        & np.isfinite(numeric).all(axis=1)
        & numeric.ge(0).all(axis=1)
    )
    features = features.loc[valid].drop_duplicates().reset_index(drop=True)
    target = features[numeric_columns].prod(axis=1)
    return features, target, len(raw) - len(features)


def build_pipeline(stage: Stage, name: str, seed: int) -> Pipeline:
    """Fit preprocessing and regression together using training rows only."""
    models = {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear regression": LinearRegression(),
        "K-nearest neighbors": KNeighborsRegressor(n_neighbors=5),
        "Decision tree": DecisionTreeRegressor(random_state=seed),
        "Random forest": RandomForestRegressor(
            n_estimators=100, random_state=seed, n_jobs=1
        ),
        "Gradient boosting": GradientBoostingRegressor(random_state=seed),
    }
    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), list(stage.numeric)),
            ("category", OneHotEncoder(handle_unknown="ignore"), [stage.category]),
        ]
    )
    return Pipeline([("preprocess", preprocessor), ("regressor", models[name])])


def run_experiment(
    stage_code: str,
    model_names: tuple[str, ...] = MODEL_NAMES,
    test_size: float = 0.2,
    seed: int = 42,
) -> Experiment:
    """Compare regressors against one reproducible holdout split."""
    stage = STAGES[stage_code]
    features, target, removed = load_dataset(stage)
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=seed
    )
    results = []
    for name in model_names:
        pipeline = build_pipeline(stage, name, seed)
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        results.append(
            ModelResult(
                name,
                float(mean_absolute_error(y_test, predictions)),
                float(np.sqrt(mean_squared_error(y_test, predictions))),
                float(r2_score(y_test, predictions)),
                predictions,
            )
        )
    results.sort(key=lambda result: result.mae)
    return Experiment(len(x_train), len(x_test), removed, y_test.to_numpy(), results)
