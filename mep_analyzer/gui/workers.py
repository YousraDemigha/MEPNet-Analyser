"""
QThread workers for data loading, training, and prediction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import joblib
import torch
from PyQt5.QtCore import QThread, pyqtSignal

from ..core.data_loader import ExistingMarkedDataLoader
from ..core.trainer import ModelTrainer
from ..core.predictor import MEPPredictor


class DataLoadWorker(QThread):
    """Load parquet + zarr data in the background."""
    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    finished_ok = pyqtSignal(object)  # ExistingMarkedDataLoader
    finished_err = pyqtSignal(str)

    def __init__(self, parquet_path: str, zarr_path: str, parent=None):
        super().__init__(parent)
        self.parquet_path = parquet_path
        self.zarr_path = zarr_path

    def run(self):
        try:
            self.log.emit("Loading parquet metadata …")
            self.progress.emit(20)
            loader = ExistingMarkedDataLoader(self.parquet_path, self.zarr_path)
            self.progress.emit(100)
            self.log.emit(f"Loaded {len(loader)} samples, "
                          f"signal length = {loader.get_signal_length()}")
            self.finished_ok.emit(loader)
        except Exception as e:
            self.finished_err.emit(str(e))


class TrainWorker(QThread):
    """Run prepare_data → train → evaluate in background."""
    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    finished_ok = pyqtSignal(dict)   # evaluation results
    finished_err = pyqtSignal(str)

    def __init__(self, trainer: ModelTrainer, parent=None):
        super().__init__(parent)
        self.trainer = trainer

    def run(self):
        try:
            self.trainer.set_log_callback(lambda msg: self.log.emit(msg))
            self.trainer.set_progress_callback(lambda v: self.progress.emit(v))

            self.log.emit("Preparing data …")
            summary = self.trainer.prepare_data()
            self.log.emit(f"Data summary: {summary}")

            self.log.emit("Starting training …")
            self.trainer.train()

            self.log.emit("Evaluating on test set …")
            results = self.trainer.evaluate()

            # Save auxiliary artefacts
            out = self.trainer.output_dir
            joblib.dump(self.trainer.param_scaler, str(out / "mep_param_scaler.pkl"))
            info = {
                "mep_parameters": self.trainer.mep_parameters,
                "quality_map": self.trainer.QUALITY_MAP,
                "morphology_map": self.trainer.MORPHOLOGY_MAP,
                "signal_mean": self.trainer.signal_mean,
                "signal_std": self.trainer.signal_std,
                "test_accuracy": results["accuracy"],
                "test_morph_accuracy": results["morph_accuracy"],
                "test_indices": results.get("test_indices", []),
            }
            joblib.dump(info, str(out / "model_info.pkl"))
            self.log.emit(f"Model artefacts saved to {out}")

            self.finished_ok.emit(results)
        except InterruptedError:
            self.log.emit("Training cancelled by user.")
            self.finished_err.emit("Cancelled")
        except Exception as e:
            self.finished_err.emit(str(e))


class PredictWorker(QThread):
    """Predict on a batch of signals."""
    log = pyqtSignal(str)
    progress = pyqtSignal(int)
    finished_ok = pyqtSignal(list)  # list of result dicts
    finished_err = pyqtSignal(str)

    def __init__(self, predictor: MEPPredictor, signals: list[np.ndarray], true_values: list[dict] | None = None, parent=None):
        super().__init__(parent)
        self.predictor = predictor
        self.signals = signals
        self.true_values = true_values

    def run(self):
        try:
            results = []
            total = len(self.signals)
            for i, sig in enumerate(self.signals):
                res = self.predictor.predict(sig)
                res["index"] = i
                if self.true_values and i < len(self.true_values):
                    res["true_values"] = self.true_values[i]
                results.append(res)
                self.progress.emit(int((i + 1) / total * 100))
            self.finished_ok.emit(results)
        except Exception as e:
            self.finished_err.emit(str(e))
