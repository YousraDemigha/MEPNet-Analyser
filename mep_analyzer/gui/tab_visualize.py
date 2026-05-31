"""
Tab 4 — Visualize Predicted Features on MEPs
"""

import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QPushButton, QTableWidget, QTableWidgetItem,
    QSplitter, QComboBox, QSpinBox
)
from PyQt5.QtCore import Qt

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class FeatureCanvas(FigureCanvas):
    """Matplotlib canvas for displaying MEP with predicted features (onset, offset)."""

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(10, 5), facecolor="#1e1e2e")
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#181825")
        self.ax.tick_params(colors="#cdd6f4")
        self.ax.xaxis.label.set_color("#cdd6f4")
        self.ax.yaxis.label.set_color("#cdd6f4")
        for spine in self.ax.spines.values():
            spine.set_color("#45475a")
        super().__init__(self.fig)

    def plot_mep_features(self, signal: np.ndarray, params: dict, title: str = ""):
        self.ax.clear()
        
        # Plot raw signal
        self.ax.plot(signal, linewidth=1.5, color="#89b4fa", label="MEP Signal")
        
        # Plot predicted features
        onset_ms = params.get("manual_mep_onset_ms", 0)
        offset_ms = params.get("manual_mep_offset_ms", 0)
        
        # Assuming 5kHz sampling rate (5 samples per ms)
        onset_idx = int(onset_ms * 5)
        offset_idx = int(offset_ms * 5)
        
        if 0 <= onset_idx < len(signal):
            self.ax.axvline(onset_idx, color="#a6e3a1", linestyle="--", linewidth=2, label=f"Onset ({onset_ms:.1f}ms)")
            self.ax.plot(onset_idx, signal[onset_idx], "o", color="#a6e3a1", markersize=8)
            
        if 0 <= offset_idx < len(signal):
            self.ax.axvline(offset_idx, color="#f38ba8", linestyle="--", linewidth=2, label=f"Offset ({offset_ms:.1f}ms)")
            self.ax.plot(offset_idx, signal[offset_idx], "o", color="#f38ba8", markersize=8)

        self.ax.set_xlabel("Sample Index")
        self.ax.set_ylabel("Amplitude (uV)")
        if title:
            self.ax.set_title(title, color="#f5c2e7", fontsize=12, fontweight="bold")
        
        self.ax.legend(facecolor="#1e1e2e", edgecolor="#45475a", labelcolor="#cdd6f4")
        self.ax.grid(True, alpha=0.15, color="#585b70")
        self.fig.tight_layout()
        self.draw()


class VisualizeTab(QWidget):
    """Visualize predicted features (onset, offset, amplitude) on the MEP waveform."""

    def __init__(self, predict_tab, parent=None):
        super().__init__(parent)
        self.predict_tab = predict_tab
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        
        # --- Controls ---
        ctrl_box = QGroupBox("Visualization Controls")
        ctrl_lay = QHBoxLayout(ctrl_box)
        
        self.refresh_btn = QPushButton("Sync from Predict Tab")
        self.refresh_btn.clicked.connect(self._on_sync)
        
        self.sample_selector = QSpinBox()
        self.sample_selector.setRange(0, 0)
        self.sample_selector.valueChanged.connect(self._on_sample_changed)
        
        ctrl_lay.addWidget(self.refresh_btn)
        ctrl_lay.addWidget(QLabel("Select Sample Index:"))
        ctrl_lay.addWidget(self.sample_selector)
        ctrl_lay.addStretch()
        
        layout.addWidget(ctrl_box)
        
        # --- Splitter ---
        splitter = QSplitter(Qt.Vertical)
        
        # Plot
        plot_box = QGroupBox("Feature Visualization")
        plot_lay = QVBoxLayout(plot_box)
        self.canvas = FeatureCanvas()
        plot_lay.addWidget(self.canvas)
        splitter.addWidget(plot_box)
        
        # Info Table
        info_box = QGroupBox("Predicted Parameters")
        info_lay = QVBoxLayout(info_box)
        self.info_table = QTableWidget(0, 2)
        self.info_table.setHorizontalHeaderLabels(["Parameter", "Predicted Value"])
        self.info_table.horizontalHeader().setStretchLastSection(True)
        info_lay.addWidget(self.info_table)
        splitter.addWidget(info_box)
        
        layout.addWidget(splitter)

    def _on_sync(self):
        results = self.predict_tab._results
        signals = self.predict_tab._signals
        
        if not results or not signals:
            return
            
        self.sample_selector.setRange(0, len(results) - 1)
        self._update_display(0)

    def _on_sample_changed(self, idx):
        self._update_display(idx)

    def _update_display(self, idx):
        results = self.predict_tab._results
        signals = self.predict_tab._signals
        
        if not results or idx >= len(results):
            return
            
        res = results[idx]
        sig = signals[idx]
        params = res["parameters"]
        
        title = f"Sample {idx} | Quality: {res['quality']} | Morphology: {res['morphology']}"
        self.canvas.plot_mep_features(sig, params, title)
        
        # Update table
        self.info_table.setRowCount(len(params))
        for i, (k, v) in enumerate(params.items()):
            self.info_table.setItem(i, 0, QTableWidgetItem(k.replace("manual_mep_", "")))
            self.info_table.setItem(i, 1, QTableWidgetItem(f"{v:.3f}"))
