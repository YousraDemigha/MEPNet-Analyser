"""
Tab 2 — Train Model
"""

from pathlib import Path

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QProgressBar, QPushButton, QSpinBox, QDoubleSpinBox,
    QTableWidget, QTableWidgetItem, QMessageBox, QFileDialog,
)
from PyQt5.QtCore import Qt

from .widgets import make_log_widget, make_section_label
from .workers import TrainWorker
from ..core.trainer import ModelTrainer
from ..utils import plot_training_history, plot_confusion_matrix, plot_parameter_correlations


class TrainTab(QWidget):
    """Configure hyper-parameters, train, and view results."""

    def __init__(self, data_tab, parent=None):
        super().__init__(parent)
        self.data_tab = data_tab  # reference to DataTab for loader access
        self._worker = None
        self._trainer = None
        self._results = None
        self._init_ui()

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(14)

        # --- hyperparams ---
        hp_box = QGroupBox("Hyperparameters")
        hp_lay = QHBoxLayout(hp_box)

        def _spin(label, lo, hi, val, is_float=False):
            lay = QVBoxLayout()
            lay.addWidget(QLabel(label))
            if is_float:
                sb = QDoubleSpinBox()
                sb.setDecimals(5)
                sb.setRange(lo, hi)
                sb.setValue(val)
                sb.setSingleStep(0.0001)
            else:
                sb = QSpinBox()
                sb.setRange(lo, hi)
                sb.setValue(val)
            lay.addWidget(sb)
            return lay, sb

        l1, self.epochs_spin = _spin("Epochs", 1, 500, 50)
        l2, self.batch_spin = _spin("Batch Size", 8, 512, 64)
        l3, self.lr_spin = _spin("Learning Rate", 0.00001, 1.0, 0.001, is_float=True)
        l4, self.test_spin = _spin("Test Size (%)", 10, 50, 30)

        for l in (l1, l2, l3, l4):
            hp_lay.addLayout(l)
        
        # Auto-detect button
        auto_lay = QVBoxLayout()
        auto_lay.addWidget(QLabel(" ")) # Spacer
        self.auto_btn = QPushButton("Auto-detect")
        self.auto_btn.setToolTip("Automatically estimate optimal hyperparameters")
        self.auto_btn.clicked.connect(self._on_autodetect)
        auto_lay.addWidget(self.auto_btn)
        hp_lay.addLayout(auto_lay)
        
        hp_lay.addStretch()
        root.addWidget(hp_box)

        # --- output directory ---
        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("Output folder:"))
        self.out_label = QLabel("outputs/")
        self.out_label.setStyleSheet("color: #a6e3a1; font-weight: 600;")
        out_row.addWidget(self.out_label)
        self.out_btn = QPushButton("Change")
        self.out_btn.setFixedWidth(90)
        self.out_btn.clicked.connect(self._choose_output)
        out_row.addWidget(self.out_btn)
        out_row.addStretch()
        root.addLayout(out_row)

        # --- buttons ---
        btn_row = QHBoxLayout()
        self.train_btn = QPushButton("Train Model")
        self.train_btn.setObjectName("success")
        self.train_btn.clicked.connect(self._on_train)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("danger")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._on_cancel)
        self.save_plots_btn = QPushButton("Save Plots")
        self.save_plots_btn.setEnabled(False)
        self.save_plots_btn.clicked.connect(self._on_save_plots)
        btn_row.addWidget(self.train_btn)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.save_plots_btn)
        btn_row.addStretch()
        root.addLayout(btn_row)

        # --- progress ---
        self.progress = QProgressBar()
        root.addWidget(self.progress)

        # --- results table ---
        res_box = QGroupBox("Evaluation Results")
        res_lay = QVBoxLayout(res_box)
        self.results_table = QTableWidget(0, 5)
        self.results_table.setHorizontalHeaderLabels(
            ["Parameter", "RMSE", "MAE", "R²", "Correlation"]
        )
        self.results_table.horizontalHeader().setStretchLastSection(True)
        self.results_table.verticalHeader().setVisible(False)
        res_lay.addWidget(self.results_table)
        root.addWidget(res_box)

        # --- log ---
        self.log = make_log_widget()
        root.addWidget(self.log)

        root.addStretch()

        self._output_dir = "outputs"

    # ------------------------------------------------------------------
    def _choose_output(self):
        d = QFileDialog.getExistingDirectory(self, "Select output folder")
        if d:
            self._output_dir = d
            self.out_label.setText(d)

    def _on_autodetect(self):
        loader = self.data_tab.loader
        if loader is None:
            QMessageBox.warning(self, "No data", "Load data first in the Data tab.")
            return
            
        temp_trainer = ModelTrainer(loader=loader)
        params = temp_trainer.autodetect_hyperparameters()
        
        self.lr_spin.setValue(params["lr"])
        self.batch_spin.setValue(params["batch_size"])
        self.epochs_spin.setValue(params["epochs"])
        self._append_log(f"Auto-detected: LR={params['lr']}, Batch={params['batch_size']}, Epochs={params['epochs']}")

    def _on_train(self):
        loader = self.data_tab.loader
        if loader is None:
            QMessageBox.warning(self, "No data",
                                "Please load data first in the Data tab.")
            return

        self.train_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.save_plots_btn.setEnabled(False)
        self.progress.setValue(0)
        self.log.clear()

        self._trainer = ModelTrainer(
            loader=loader,
            output_dir=self._output_dir,
            batch_size=self.batch_spin.value(),
            epochs=self.epochs_spin.value(),
            lr=self.lr_spin.value(),
            test_size=self.test_spin.value() / 100.0,
        )

        self._worker = TrainWorker(self._trainer, parent=self)
        self._worker.log.connect(self._append_log)
        self._worker.progress.connect(self.progress.setValue)
        self._worker.finished_ok.connect(self._on_train_ok)
        self._worker.finished_err.connect(self._on_train_err)
        self._worker.start()

    def _on_cancel(self):
        if self._trainer:
            self._trainer.request_cancel()
        self.cancel_btn.setEnabled(False)
        self._append_log("Cancel requested …")

    def _on_train_ok(self, results: dict):
        self._results = results
        self.train_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.save_plots_btn.setEnabled(True)

        # Populate table
        pm = results["param_metrics"]
        self.results_table.setRowCount(len(pm) + 4)
        for i, (name, m) in enumerate(pm.items()):
            self.results_table.setItem(i, 0, QTableWidgetItem(name))
            self.results_table.setItem(i, 1, QTableWidgetItem(f"{m['rmse']:.4f}"))
            self.results_table.setItem(i, 2, QTableWidgetItem(f"{m['mae']:.4f}"))
            self.results_table.setItem(i, 3, QTableWidgetItem(f"{m['r2']:.4f}"))
            self.results_table.setItem(i, 4, QTableWidgetItem(f"{m['correlation']:.4f}"))

        # Overall accuracy rows
        row = len(pm)
        self.results_table.setItem(row, 0, QTableWidgetItem("Quality Accuracy"))
        self.results_table.setItem(row, 3, QTableWidgetItem(f"{results['accuracy']:.4f}"))
        
        row += 1
        self.results_table.setItem(row, 0, QTableWidgetItem("Quality F1-Score"))
        self.results_table.setItem(row, 3, QTableWidgetItem(f"{results['f1_quality']:.4f}"))

        row += 1
        self.results_table.setItem(row, 0, QTableWidgetItem("Morphology Accuracy"))
        self.results_table.setItem(row, 3, QTableWidgetItem(f"{results['morph_accuracy']:.4f}"))
        
        row += 1
        self.results_table.setItem(row, 0, QTableWidgetItem("Morphology F1-Score"))
        self.results_table.setItem(row, 3, QTableWidgetItem(f"{results['f1_morphology']:.4f}"))

        self._append_log(f"Quality accuracy: {results['accuracy']:.4f} (F1: {results['f1_quality']:.4f})")
        self._append_log(f"Morphology accuracy: {results['morph_accuracy']:.4f} (F1: {results['f1_morphology']:.4f})")

    def _on_train_err(self, msg):
        self.train_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self._append_log(f"ERROR: {msg}")
        if msg != "Cancelled":
            QMessageBox.critical(self, "Training Error", msg)

    def _on_save_plots(self):
        if not self._results or not self._trainer:
            return
        out = Path(self._output_dir)
        try:
            h = self._trainer.history.to_dict()
            plot_training_history(h, out / "training_history.png")
            
            plot_confusion_matrix(
                self._results["confusion_matrix"],
                list(ModelTrainer.QUALITY_MAP.keys()),
                out / "confusion_matrix_quality.png",
            )
            
            plot_confusion_matrix(
                self._results["confusion_matrix_morphology"],
                list(ModelTrainer.MORPHOLOGY_MAP.keys()),
                out / "confusion_matrix_morphology.png",
            )
            
            plot_parameter_correlations(
                self._results["param_metrics"],
                out / "parameter_correlations.png",
            )
            self._append_log(f"Plots saved to {out}")
            QMessageBox.information(self, "Saved", f"Plots saved to:\n{out}")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def _append_log(self, msg: str):
        self.log.append(msg)
