"""Desktop learning prototype for training and evaluating regression models."""

import sys

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFormLayout, QHeaderView, QLabel, QMainWindow,
    QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from scripts.training import MODEL_NAMES, ROOT, STAGES, Experiment, run_experiment


class TrainingWorker(QThread):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, stage: str, models: tuple[str, ...], split: float, seed: int):
        super().__init__()
        self.stage = stage
        self.models = models
        self.split = split
        self.seed = seed

    def run(self) -> None:
        try:
            experiment = run_experiment(
                self.stage, self.models, self.split, self.seed
            )
        except Exception as error:
            self.failed.emit(str(error))
        else:
            self.completed.emit(experiment)


def make_table(headers: tuple[str, ...]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.verticalHeader().hide()
    table.setAlternatingRowColors(True)
    return table


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.worker = None
        self.experiment = None
        self.setWindowTitle("Carbon ML Lab")
        self.setWindowIcon(QIcon(str(ROOT / "resources/images/favicon.png")))
        self.resize(900, 780)
        self.setMinimumSize(640, 680)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)

        heading = QLabel("Carbon ML Lab")
        heading.setObjectName("heading")
        layout.addWidget(heading)
        introduction = QLabel(
            "Learning prototype for supervised regression using draft construction "
            "datasets. Train models, compare holdout errors and inspect predictions."
        )
        introduction.setWordWrap(True)
        layout.addWidget(introduction)

        form = QFormLayout()
        self.stage = QComboBox()
        for code, stage in STAGES.items():
            self.stage.addItem(f"{code} - {stage.name}", code)
        self.model = QComboBox()
        self.model.addItems(("Compare all models", *MODEL_NAMES))
        self.split = QSpinBox()
        self.split.setRange(10, 50)
        self.split.setValue(20)
        self.split.setSuffix("%")
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setValue(42)
        form.addRow("Dataset", self.stage)
        form.addRow("Regressor", self.model)
        form.addRow("Test set", self.split)
        form.addRow("Random seed", self.seed)
        layout.addLayout(form)

        self.dataset_info = QLabel()
        self.dataset_info.setWordWrap(True)
        self.dataset_info.setObjectName("muted")
        self.stage.currentIndexChanged.connect(self.update_dataset_info)
        self.update_dataset_info()
        layout.addWidget(self.dataset_info)

        self.run_button = QPushButton("Train and evaluate")
        self.run_button.clicked.connect(self.start_training)
        layout.addWidget(self.run_button)

        self.status = QLabel("Choose a dataset and start an experiment.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        layout.addWidget(QLabel("Holdout metrics"))
        self.metrics = make_table(("Model", "MAE", "RMSE", "R²"))
        self.metrics.currentCellChanged.connect(self.show_predictions)
        layout.addWidget(self.metrics, 2)

        explanation = QLabel(
            "MAE and RMSE measure prediction error (lower is better). "
            "R² measures explained variation (higher is better). "
            "The target is calculated from input columns, so these metrics "
            "describe formula approximation on the draft data."
        )
        explanation.setWordWrap(True)
        explanation.setObjectName("muted")
        layout.addWidget(explanation)

        self.prediction_heading = QLabel("Sample holdout predictions")
        layout.addWidget(self.prediction_heading)
        self.predictions = make_table(("Calculated target", "Prediction", "Error"))
        layout.addWidget(self.predictions, 2)

    def update_dataset_info(self) -> None:
        stage = STAGES[self.stage.currentData()]
        features = ", ".join(stage.features)
        formula = " × ".join(stage.numeric)
        self.dataset_info.setText(f"Features: {features}\nTarget: {formula}")

    def start_training(self) -> None:
        self.run_button.setEnabled(False)
        self.status.setText("Training models on the selected dataset…")
        self.experiment = None
        self.metrics.setRowCount(0)
        self.predictions.setRowCount(0)
        self.prediction_heading.setText("Sample holdout predictions")
        models = (
            MODEL_NAMES if self.model.currentIndex() == 0
            else (self.model.currentText(),)
        )
        self.worker = TrainingWorker(
            self.stage.currentData(), models, self.split.value() / 100,
            self.seed.value(),
        )
        self.worker.completed.connect(self.display_results)
        self.worker.failed.connect(self.display_error)
        self.worker.finished.connect(self.training_finished)
        self.worker.start()
        for control in (self.stage, self.model, self.split, self.seed):
            control.setEnabled(False)

    def training_finished(self) -> None:
        self.worker.deleteLater()
        self.worker = None
        for control in (self.stage, self.model, self.split, self.seed, self.run_button):
            control.setEnabled(True)

    def display_error(self, message: str) -> None:
        self.status.setText(f"Training failed. {message}")

    def display_results(self, experiment: Experiment) -> None:
        self.experiment = experiment
        self.status.setText(
            f"Training rows: {experiment.train_size}  |  "
            f"Held-out rows: {experiment.test_size}  |  "
            f"Invalid or duplicate rows excluded: {experiment.removed_rows}"
        )
        self.metrics.setRowCount(len(experiment.results))
        for row, result in enumerate(experiment.results):
            values = (
                result.name, f"{result.mae:,.2f}", f"{result.rmse:,.2f}",
                f"{result.r2:.4f}",
            )
            for column, value in enumerate(values):
                self.metrics.setItem(row, column, QTableWidgetItem(value))
        self.metrics.selectRow(0)
        self.show_predictions(0)

    def show_predictions(self, row: int, *_: int) -> None:
        if self.experiment is None or not 0 <= row < len(self.experiment.results):
            return
        result = self.experiment.results[row]
        self.prediction_heading.setText(f"Sample holdout predictions — {result.name}")
        samples = list(zip(self.experiment.actual, result.predictions))[:12]
        self.predictions.setRowCount(len(samples))
        for index, (actual, predicted) in enumerate(samples):
            for column, value in enumerate((actual, predicted, predicted - actual)):
                self.predictions.setItem(
                    index, column, QTableWidgetItem(f"{value:,.2f}")
                )

    def closeEvent(self, event) -> None:
        if self.worker is not None:
            self.status.setText("Please wait for the current experiment to finish.")
            event.ignore()
            return
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet((ROOT / "styles.qss").read_text(encoding="utf-8"))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
