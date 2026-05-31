"""
Tab 3 — Predict on New Signals
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QProgressBar, QPushButton, QTableWidget, QTableWidgetItem,
    QMessageBox, QFileDialog, QHeaderView, QSplitter,
)
from PyQt5.QtCore import Qt

from .widgets import make_path_row, make_log_widget
from .workers import PredictWorker
from ..core.predictor import MEPPredictor

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class SignalCanvas(FigureCanvas):
    """Embedded matplotlib canvas for displaying a single MEP waveform."""

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(8, 3), facecolor="#1e1e2e")
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#181825")
        self.ax.tick_params(colors="#cdd6f4")
        self.ax.xaxis.label.set_color("#cdd6f4")
        self.ax.yaxis.label.set_color("#cdd6f4")
        for spine in self.ax.spines.values():
            spine.set_color("#45475a")
        super().__init__(self.fig)

    def plot_signal(self, signal: np.ndarray, title: str = ""):
        self.ax.clear()
        self.ax.plot(signal, linewidth=1, color="#89b4fa")
        self.ax.set_xlabel("Sample")
        self.ax.set_ylabel("Amplitude")
        if title:
            self.ax.set_title(title, color="#f5c2e7", fontsize=11)
        self.ax.grid(True, alpha=0.15, color="#585b70")
        self.ax.tick_params(colors="#cdd6f4")
        self.fig.tight_layout()
        self.draw()


class PredictTab(QWidget):
    """Load a trained model, feed signals, inspect predictions."""

    def __init__(self, data_tab, parent=None):
        super().__init__(parent)
        self.data_tab = data_tab
        self._predictor = None
        self._signals = []
        self._results = []
        self._init_ui()

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(14)

        # --- model artefact paths ---
        model_box = QGroupBox("Model Artefacts")
        model_lay = QVBoxLayout(model_box)

        self._w_row, self.weights_edit, _ = make_path_row(
            "Weights (.pth):", "Select weights", "PyTorch (*.pth)"
        )
        self._s_row, self.scaler_edit, _ = make_path_row(
            "Scaler (.pkl):", "Select scaler", "Pickle (*.pkl)"
        )
        self._i_row, self.info_edit, _ = make_path_row(
            "Model info (.pkl):", "Select info", "Pickle (*.pkl)"
        )
        model_lay.addLayout(self._w_row)
        model_lay.addLayout(self._s_row)
        model_lay.addLayout(self._i_row)
        root.addWidget(model_box)

        # --- buttons ---
        btn_row = QHBoxLayout()
        self.load_model_btn = QPushButton("Load Model")
        self.load_model_btn.clicked.connect(self._on_load_model)
        self.predict_btn = QPushButton("Predict from Dataset")
        self.predict_btn.setObjectName("success")
        self.predict_btn.setEnabled(False)
        self.predict_btn.clicked.connect(self._on_predict)
        self.export_btn = QPushButton("Export CSV")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._on_export)
        btn_row.addWidget(self.load_model_btn)
        btn_row.addWidget(self.predict_btn)
        btn_row.addWidget(self.export_btn)
        btn_row.addStretch()
        root.addLayout(btn_row)

        # --- progress ---
        self.progress = QProgressBar()
        root.addWidget(self.progress)

        # --- splitter: table + plot ---
        splitter = QSplitter(Qt.Vertical)

        # Results table
        table_box = QGroupBox("Prediction Results")
        table_lay = QVBoxLayout(table_box)
        self.results_table = QTableWidget(0, 7)
        self.results_table.setHorizontalHeaderLabels(
            ["#", "Quality", "Morphology", "Morph. Conf.", "Shape", "Zero Crossings", "Key Parameters"]
        )
        self.results_table.horizontalHeader().setStretchLastSection(True)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.results_table.currentCellChanged.connect(self._on_row_selected)
        table_lay.addWidget(self.results_table)
        splitter.addWidget(table_box)

        # Signal canvas
        plot_box = QGroupBox("Signal Viewer")
        plot_lay = QVBoxLayout(plot_box)
        self.canvas = SignalCanvas()
        plot_lay.addWidget(self.canvas)
        splitter.addWidget(plot_box)

        root.addWidget(splitter, stretch=1)

        # --- log ---
        self.log = make_log_widget()
        root.addWidget(self.log)

    # ------------------------------------------------------------------
    def _on_load_model(self):
        w = self.weights_edit.text().strip()
        s = self.scaler_edit.text().strip()
        i = self.info_edit.text().strip()
        if not all([w, s, i]):
            QMessageBox.warning(self, "Missing files",
                                "Please select weights, scaler, and info files.")
            return
        try:
            self._predictor = MEPPredictor(w, s, i)
            self.predict_btn.setEnabled(True)
            self._append_log("Model loaded successfully.")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))
            self._append_log(f"ERROR: {e}")

    def _on_predict(self):
        loader = self.data_tab.loader
        if loader is None:
            QMessageBox.warning(self, "No data",
                                "Load data first in the Data tab.")
            return
        if self._predictor is None:
            QMessageBox.warning(self, "No model", "Load a model first.")
            return

        # Use test indices if available in model info, otherwise use all samples
        test_indices = getattr(self._predictor, "test_indices", [])
        if not test_indices:
            self._append_log("No test indices found in model info. Predicting on all samples.")
            test_indices = list(range(len(loader)))
        else:
            self._append_log(f"Predicting on {len(test_indices)} test samples.")

        self._signals = []
        true_values = []
        for idx in test_indices:
            sample = loader.get_sample(idx)
            self._signals.append(sample["x"])
            # Extract true values for CSV export
            true_val = {"quality": sample["y"]}
            true_val.update(sample["metadata"])
            true_values.append(true_val)

        self.predict_btn.setEnabled(False)
        self.progress.setValue(0)

        self._worker = PredictWorker(self._predictor, self._signals, true_values=true_values, parent=self)
        self._worker.progress.connect(self.progress.setValue)
        self._worker.finished_ok.connect(self._on_predict_ok)
        self._worker.finished_err.connect(self._on_predict_err)
        self._worker.start()

    def _on_predict_ok(self, results: list):
        self._results = results
        self.predict_btn.setEnabled(True)
        self.export_btn.setEnabled(True)

        self.results_table.setRowCount(len(results))
        for i, r in enumerate(results):
            self.results_table.setItem(i, 0, QTableWidgetItem(str(i)))
            self.results_table.setItem(i, 1, QTableWidgetItem(r["quality"]))
            self.results_table.setItem(i, 2, QTableWidgetItem(r["morphology"]))
            self.results_table.setItem(i, 3, QTableWidgetItem(f"{r['morphology_confidence']:.2%}"))
            self.results_table.setItem(i, 4, QTableWidgetItem(r["shape"]))
            
            params = r["parameters"]
            zc = params.get("manual_mep_zero_crossings", 0)
            self.results_table.setItem(i, 5, QTableWidgetItem(f"{int(zc)}"))
            
            # Key params summary
            summary_parts = []
            for key in ("manual_mep_onset_ms", "manual_mep_offset_ms", "manual_mep_duration_ms"):
                if key in params:
                    short = key.replace("manual_mep_", "")
                    summary_parts.append(f"{short}={params[key]:.1f}")
            self.results_table.setItem(i, 6, QTableWidgetItem(", ".join(summary_parts)))

        self._append_log(f"Predicted {len(results)} samples.")

    def _on_predict_err(self, msg):
        self.predict_btn.setEnabled(True)
        self._append_log(f"ERROR: {msg}")
        QMessageBox.critical(self, "Prediction Error", msg)

    def _on_row_selected(self, row, *_):
        if 0 <= row < len(self._signals):
            quality = self._results[row]["quality"] if row < len(self._results) else ""
            morph = self._results[row]["morphology"] if row < len(self._results) else ""
            conf = self._results[row]["confidence"] if row < len(self._results) else 0
            self.canvas.plot_signal(
                self._signals[row],
                title=f"Sample {row}  —  {quality} | {morph} ({conf:.1%})"
            )

    def _on_export(self):
        if not self._results:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save predictions", "predictions.csv", "CSV (*.csv)"
        )
        if not path:
            return
        import pandas as pd
        rows = []
        for r in self._results:
            true_vals = r.get("true_values", {})
            pred_params = r["parameters"]
            
            row = {}
            # Map parameters to the requested structure: true, pred, error
            for p in self._predictor.mep_parameters:
                true_p = true_vals.get(p, np.nan)
                
                # If true value is missing from metadata but is a calculable parameter
                if pd.isna(true_p) and "index" in r:
                    idx = r["index"]
                    if 0 <= idx < len(self._signals):
                        sig = self._signals[idx]
                        if p == "manual_mep_zero_crossings":
                            true_p = float(len(np.where(np.diff(np.sign(sig)))[0]))
                        elif p == "manual_mep_shape":
                            morph = true_vals.get("morphology", "Non-classified")
                            true_p = float(self._predictor.MORPHOLOGY_MAP.get(morph, 3))
                        elif p == "manual_mep_onset_idx":
                            true_p = float(true_vals.get("manual_mep_onset_ms", 0) * 5)
                        elif p == "manual_mep_offset_idx":
                            true_p = float(true_vals.get("manual_mep_offset_ms", 0) * 5)
                
                # Ensure true_p is numeric for error calculation, especially for manual_mep_shape
                if p == "manual_mep_shape":
                    # Always convert morphology string to its numeric representation if it's a string
                    if isinstance(true_p, str):
                        true_p = float(self._predictor.MORPHOLOGY_MAP.get(true_p, 3))
                    # If it's already numeric or NaN, keep it as is
                # Convert any other non-numeric true_p to float if possible, or NaN
                elif not isinstance(true_p, (int, float, np.number)) and not pd.isna(true_p):
                    try:
                        true_p = float(true_p)
                    except (ValueError, TypeError):
                        true_p = np.nan

                pred_p = pred_params.get(p, np.nan)
                row[f"true_{p}"] = true_p
                row[f"pred_{p}"] = pred_p
                
                # Calculate error only if both are numeric
                if not pd.isna(true_p) and not pd.isna(pred_p):
                    row[f"{p}_error"] = abs(float(true_p) - float(pred_p))
                else:
                    row[f"{p}_error"] = np.nan
            
            row["true_quality"] = true_vals.get("quality", "Unknown")
            row["pred_quality"] = r["quality"]
            row["true_morphology"] = true_vals.get("morphology", "Unknown")
            row["pred_morphology"] = r["morphology"]
            row["correct_quality"] = (row["true_quality"] == row["pred_quality"])
            row["correct_morphology"] = (row["true_morphology"] == row["pred_morphology"])
            rows.append(row)
            
        pd.DataFrame(rows).to_csv(path, index=False)
        self._append_log(f"Exported to {path}")

    def _append_log(self, msg: str):
        self.log.append(msg)
