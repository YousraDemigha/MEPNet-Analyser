"""
Tab 3 — Predict on New Signals
"""

from pathlib import Path

import numpy as np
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
        self.results_table = QTableWidget(0, 5)
        self.results_table.setHorizontalHeaderLabels(
            ["#", "Quality", "Confidence", "Shape", "Key Parameters"]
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

        # Use first N samples from the dataset
        n = min(100, len(loader))
        self._signals = []
        for idx in range(n):
            sample = loader.get_sample(idx)
            self._signals.append(sample["x"])

        self.predict_btn.setEnabled(False)
        self.progress.setValue(0)

        self._worker = PredictWorker(self._predictor, self._signals, parent=self)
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
            self.results_table.setItem(i, 2, QTableWidgetItem(f"{r['confidence']:.2%}"))
            self.results_table.setItem(i, 3, QTableWidgetItem(r["shape"]))
            # Key params summary
            params = r["parameters"]
            summary_parts = []
            for key in ("p2p_amplitude", "manual_mep_duration_ms", "delmep_latency_filtered_ms"):
                if key in params:
                    short = key.replace("manual_mep_", "").replace("delmep_", "")
                    summary_parts.append(f"{short}={params[key]:.1f}")
            self.results_table.setItem(i, 4, QTableWidgetItem(", ".join(summary_parts)))

        self._append_log(f"Predicted {len(results)} samples.")

    def _on_predict_err(self, msg):
        self.predict_btn.setEnabled(True)
        self._append_log(f"ERROR: {msg}")
        QMessageBox.critical(self, "Prediction Error", msg)

    def _on_row_selected(self, row, *_):
        if 0 <= row < len(self._signals):
            quality = self._results[row]["quality"] if row < len(self._results) else ""
            conf = self._results[row]["confidence"] if row < len(self._results) else 0
            self.canvas.plot_signal(
                self._signals[row],
                title=f"Sample {row}  —  {quality} ({conf:.1%})"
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
            row = {"index": r["index"], "quality": r["quality"],
                   "confidence": r["confidence"], "shape": r["shape"]}
            row.update(r["parameters"])
            rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False)
        self._append_log(f"Exported to {path}")

    def _append_log(self, msg: str):
        self.log.append(msg)
