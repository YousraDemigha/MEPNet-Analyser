"""
Tab 1 — Load & Explore Data
"""

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QProgressBar, QPushButton, QTableWidget, QTableWidgetItem,
    QHeaderView, QMessageBox,
)
from PyQt5.QtCore import Qt

from .widgets import make_path_row, make_log_widget, make_section_label
from .workers import DataLoadWorker


class DataTab(QWidget):
    """Panel for selecting parquet / zarr paths, loading, and inspecting data."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.loader = None
        self._worker = None
        self._init_ui()

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(14)

        # --- file paths ---
        paths_box = QGroupBox("Data Sources")
        paths_lay = QVBoxLayout(paths_box)

        self._pq_row, self.parquet_edit, _ = make_path_row(
            "Parquet file:", "Select Parquet", "Parquet (*.parquet)"
        )
        self._zr_row, self.zarr_edit, _ = make_path_row(
            "Zarr store:", "Select Zarr folder"
        )
        paths_lay.addLayout(self._pq_row)
        paths_lay.addLayout(self._zr_row)
        root.addWidget(paths_box)

        # --- buttons ---
        btn_row = QHBoxLayout()
        self.load_btn = QPushButton("Load Data")
        self.load_btn.clicked.connect(self._on_load)
        btn_row.addWidget(self.load_btn)
        btn_row.addStretch()
        root.addLayout(btn_row)

        # --- progress ---
        self.progress = QProgressBar()
        self.progress.setValue(0)
        root.addWidget(self.progress)

        # --- summary table ---
        summary_box = QGroupBox("Dataset Summary")
        summary_lay = QVBoxLayout(summary_box)
        self.summary_table = QTableWidget(0, 2)
        self.summary_table.setHorizontalHeaderLabels(["Property", "Value"])
        self.summary_table.horizontalHeader().setStretchLastSection(True)
        self.summary_table.verticalHeader().setVisible(False)
        summary_lay.addWidget(self.summary_table)
        root.addWidget(summary_box)

        # --- log ---
        self.log = make_log_widget()
        root.addWidget(self.log)

        root.addStretch()

    # ------------------------------------------------------------------
    def _on_load(self):
        pq = self.parquet_edit.text().strip()
        zr = self.zarr_edit.text().strip()
        if not pq or not zr:
            QMessageBox.warning(self, "Missing paths",
                                "Please select both the Parquet file and Zarr folder.")
            return

        self.load_btn.setEnabled(False)
        self.progress.setValue(0)
        self.log.clear()

        self._worker = DataLoadWorker(pq, zr, parent=self)
        self._worker.log.connect(self._append_log)
        self._worker.progress.connect(self.progress.setValue)
        self._worker.finished_ok.connect(self._on_load_ok)
        self._worker.finished_err.connect(self._on_load_err)
        self._worker.start()

    def _on_load_ok(self, loader):
        self.loader = loader
        self.load_btn.setEnabled(True)
        self._populate_summary()
        self._append_log("Data loaded successfully.")

    def _on_load_err(self, msg):
        self.load_btn.setEnabled(True)
        self._append_log(f"ERROR: {msg}")
        QMessageBox.critical(self, "Load Error", msg)

    def _populate_summary(self):
        if not self.loader:
            return
        meta = self.loader.metadata
        rows = [
            ("Total samples", str(len(meta))),
            ("Signal length", str(self.loader.get_signal_length())),
            ("Columns", str(len(meta.columns))),
            ("Level columns", ", ".join(self.loader.level_cols)),
        ]
        dist = self.loader.get_quality_distribution()
        for q, cnt in dist.items():
            rows.append((f"Quality: {q}", f"{cnt} ({cnt / len(meta) * 100:.1f}%)"))

        self.summary_table.setRowCount(len(rows))
        for i, (prop, val) in enumerate(rows):
            self.summary_table.setItem(i, 0, QTableWidgetItem(prop))
            self.summary_table.setItem(i, 1, QTableWidgetItem(val))

    def _append_log(self, msg: str):
        self.log.append(msg)
