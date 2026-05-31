"""
Main application window — assembles all tabs.
"""

from PyQt5.QtWidgets import QMainWindow, QTabWidget, QStatusBar, QLabel
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QIcon

from .widgets import STYLESHEET
from .tab_data import DataTab
from .tab_train import TrainTab
from .tab_predict import PredictTab
from .tab_visualize import VisualizeTab


class MainWindow(QMainWindow):
    """Top-level window for the MEP Analyzer application."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("MEP Multi-Task CNN Analyzer")
        self.setMinimumSize(1050, 750)
        self.resize(1200, 850)
        self.setStyleSheet(STYLESHEET)

        # --- tabs ---
        self.tabs = QTabWidget()
        self.data_tab = DataTab()
        self.train_tab = TrainTab(self.data_tab)
        self.predict_tab = PredictTab(self.data_tab)
        self.visualize_tab = VisualizeTab(self.predict_tab)

        self.tabs.addTab(self.data_tab, "  Data  ")
        self.tabs.addTab(self.train_tab, "  Train  ")
        self.tabs.addTab(self.predict_tab, "  Predict  ")
        self.tabs.addTab(self.visualize_tab, "  Visualize  ")

        self.setCentralWidget(self.tabs)

        # --- status bar ---
        self.status = QStatusBar()
        self.status.setStyleSheet(
            "background: #181825; color: #7f849c; font-size: 12px; padding: 2px 8px;"
        )
        self.status.showMessage("Ready — load data to begin")
        self.setStatusBar(self.status)

        # Update status when data loads
        self.data_tab.log.textChanged = self._on_data_log_changed

    def _on_data_log_changed(self):
        if self.data_tab.loader:
            n = len(self.data_tab.loader)
            self.status.showMessage(f"Dataset loaded — {n} samples")
