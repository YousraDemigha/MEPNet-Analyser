"""
Training loop for the multi-task MEP CNN.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Callable
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, accuracy_score

from .model import MEPMultiTaskCNN


class TrainingHistory:
    """Container for metric history across epochs."""

    def __init__(self):
        self.train_loss: List[float] = []
        self.val_loss: List[float] = []
        self.val_r2: List[float] = []
        self.val_acc: List[float] = []

    def append(self, train_loss: float, val_loss: float, val_r2: float, val_acc: float):
        self.train_loss.append(train_loss)
        self.val_loss.append(val_loss)
        self.val_r2.append(val_r2)
        self.val_acc.append(val_acc)

    def to_dict(self) -> Dict[str, List[float]]:
        return {
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "val_r2": self.val_r2,
            "val_acc": self.val_acc,
        }


class ModelTrainer:
    """
    Orchestrates data preparation, training, and evaluation for the
    multi-task MEP CNN.
    """

    QUALITY_MAP = {"Good": 0, "Noisy": 1, "Artifact": 2}
    DEFAULT_MEP_PARAMS = [
        "manual_mep_onset_ms",
        "manual_mep_offset_ms",
        "manual_mep_onset_amp_uV",
        "manual_mep_offset_amp_uV",
        "manual_mep_duration_ms",
        "p2p_amplitude",
        "delmep_latency_filtered_ms",
    ]

    def __init__(
        self,
        loader,
        output_dir: str | Path = "outputs",
        batch_size: int = 64,
        epochs: int = 20,
        lr: float = 0.001,
        test_size: float = 0.3,
        random_state: int = 42,
        device: Optional[str] = None,
    ):
        self.loader = loader
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.test_size = test_size
        self.random_state = random_state
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Determined during prepare_data()
        self.mep_parameters: List[str] = []
        self.param_scaler: Optional[StandardScaler] = None
        self.signal_mean: float = 0.0
        self.signal_std: float = 0.0
        self.model: Optional[MEPMultiTaskCNN] = None
        self.history: Optional[TrainingHistory] = None

        # Data splits (numpy)
        self._X_train = self._X_val = self._X_test = None
        self._yp_train = self._yp_val = self._yp_test = None
        self._yq_train = self._yq_val = self._yq_test = None

        # Callbacks
        self._progress_callback: Optional[Callable] = None
        self._log_callback: Optional[Callable] = None
        self._cancel_flag = False

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def set_progress_callback(self, cb: Callable):
        self._progress_callback = cb

    def set_log_callback(self, cb: Callable):
        self._log_callback = cb

    def request_cancel(self):
        self._cancel_flag = True

    def _log(self, msg: str):
        if self._log_callback:
            self._log_callback(msg)

    def _progress(self, value: int):
        if self._progress_callback:
            self._progress_callback(value)

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------
    def prepare_data(self) -> Dict[str, int]:
        """
        Filter metadata, load signals, normalise, split.
        Returns a summary dict.
        """
        self._cancel_flag = False
        self._log("Filtering metadata …")

        # Determine available MEP parameters
        available = [p for p in self.DEFAULT_MEP_PARAMS if p in self.loader.metadata.columns]
        self.mep_parameters = available
        self._log(f"MEP parameters ({len(available)}): {available}")

        # Filter rows with complete data
        df = self.loader.metadata.copy()
        for p in self.mep_parameters:
            df = df[df[p].notna()]
        df = df[df["manual_mep_quality"].isin(self.QUALITY_MAP.keys())]
        df["quality_label"] = df["manual_mep_quality"].map(self.QUALITY_MAP)
        self._log(f"Samples with complete data: {len(df)}")

        # Load signals
        self._log("Loading signals into RAM …")
        all_signals, all_params, all_qualities = [], [], []
        total = len(df)
        for i, (_, row) in enumerate(df.iterrows()):
            if self._cancel_flag:
                raise InterruptedError("Cancelled by user")
            sample = self.loader.get_sample(row["_original_row_idx"])
            all_signals.append(sample["x"].astype(np.float32))
            all_params.append([row[p] for p in self.mep_parameters])
            all_qualities.append(row["quality_label"])
            if i % max(1, total // 100) == 0:
                self._progress(int(i / total * 40))  # 0-40 %

        X = np.array(all_signals)
        y_params = np.array(all_params, dtype=np.float32)
        y_quality = np.array(all_qualities)

        # Normalise signals
        self.signal_mean = float(X.mean())
        self.signal_std = float(X.std())
        X = (X - self.signal_mean) / (self.signal_std + 1e-8)
        X = X[:, np.newaxis, :]  # add channel dim

        # Normalise regression targets
        self.param_scaler = StandardScaler()
        y_params_norm = self.param_scaler.fit_transform(y_params)

        # Split
        X_train, X_temp, yp_train, yp_temp, yq_train, yq_temp = train_test_split(
            X, y_params_norm, y_quality,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y_quality,
        )
        X_val, X_test, yp_val, yp_test, yq_val, yq_test = train_test_split(
            X_temp, yp_temp, yq_temp,
            test_size=0.5,
            random_state=self.random_state,
            stratify=yq_temp,
        )

        self._X_train, self._X_val, self._X_test = X_train, X_val, X_test
        self._yp_train, self._yp_val, self._yp_test = yp_train, yp_val, yp_test
        self._yq_train, self._yq_val, self._yq_test = yq_train, yq_val, yq_test

        self._progress(45)

        summary = {
            "total_samples": len(df),
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "test_samples": len(X_test),
            "signal_length": X.shape[2],
            "num_params": len(self.mep_parameters),
        }
        for q, label in self.QUALITY_MAP.items():
            summary[f"class_{q}"] = int((y_quality == label).sum())

        self._log(f"Data ready — Train {summary['train_samples']}, "
                  f"Val {summary['val_samples']}, Test {summary['test_samples']}")
        return summary

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _make_loaders(self):
        def _ds(X, yp, yq):
            return TensorDataset(
                torch.from_numpy(X).float(),
                torch.from_numpy(yp).float(),
                torch.from_numpy(yq).long(),
            )
        train_ds = _ds(self._X_train, self._yp_train, self._yq_train)
        val_ds = _ds(self._X_val, self._yp_val, self._yq_val)
        test_ds = _ds(self._X_test, self._yp_test, self._yq_test)

        kw = dict(batch_size=self.batch_size, num_workers=0)
        return (
            DataLoader(train_ds, shuffle=True, **kw),
            DataLoader(val_ds, shuffle=False, **kw),
            DataLoader(test_ds, shuffle=False, **kw),
        )

    def train(self) -> TrainingHistory:
        """Run full training loop. Call prepare_data() first."""
        if self._X_train is None:
            raise RuntimeError("Call prepare_data() before train().")

        self._cancel_flag = False
        train_loader, val_loader, _ = self._make_loaders()

        self.model = MEPMultiTaskCNN(
            num_mep_params=len(self.mep_parameters),
            num_quality_classes=len(self.QUALITY_MAP),
        ).to(self.device)

        self._log(f"Model created on {self.device.upper()} — "
                  f"{self.model.count_parameters():,} parameters")

        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=5, factor=0.5
        )
        reg_loss_fn = nn.MSELoss()
        cls_loss_fn = nn.CrossEntropyLoss()

        self.history = TrainingHistory()
        best_val_r2 = -float("inf")

        for epoch in range(self.epochs):
            if self._cancel_flag:
                self._log("Training cancelled.")
                break

            # --- train ---
            self.model.train()
            running_loss = 0.0
            for bx, bp, bq in train_loader:
                bx, bp, bq = bx.to(self.device), bp.to(self.device), bq.to(self.device)
                optimizer.zero_grad()
                pred_p, pred_q = self.model(bx)
                loss = reg_loss_fn(pred_p, bp) + cls_loss_fn(pred_q, bq)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            avg_train = running_loss / len(train_loader)

            # --- validate ---
            self.model.eval()
            val_loss = 0.0
            pred_params_list, true_params_list = [], []
            pred_qual_list, true_qual_list = [], []

            with torch.no_grad():
                for bx, bp, bq in val_loader:
                    bx, bp, bq = bx.to(self.device), bp.to(self.device), bq.to(self.device)
                    pp, pq = self.model(bx)
                    val_loss += (reg_loss_fn(pp, bp) + cls_loss_fn(pq, bq)).item()
                    pred_params_list.extend(pp.cpu().numpy())
                    true_params_list.extend(bp.cpu().numpy())
                    pred_qual_list.extend(torch.argmax(pq, dim=1).cpu().numpy())
                    true_qual_list.extend(bq.cpu().numpy())

            avg_val = val_loss / len(val_loader)
            try:
                val_r2 = r2_score(true_params_list, pred_params_list, multioutput="variance_weighted")
                val_acc = accuracy_score(true_qual_list, pred_qual_list)
            except Exception:
                val_r2, val_acc = -1.0, 0.0

            self.history.append(avg_train, avg_val, val_r2, val_acc)
            scheduler.step(avg_val)

            # Save best
            if val_r2 > best_val_r2:
                best_val_r2 = val_r2
                weights_path = self.output_dir / "best_mep_model.pth"
                torch.save(self.model.state_dict(), weights_path)

            pct = 45 + int((epoch + 1) / self.epochs * 45)  # 45-90 %
            self._progress(pct)
            self._log(
                f"Epoch {epoch + 1:>3d}/{self.epochs} | "
                f"Loss {avg_train:.4f}/{avg_val:.4f} | "
                f"R² {val_r2:.4f} | Acc {val_acc:.4f}"
            )

        self._progress(90)
        self._log(f"Training done — best R² = {best_val_r2:.4f}")
        return self.history

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def evaluate(self) -> Dict:
        """Evaluate on held-out test set. Returns metrics dict."""
        if self.model is None:
            raise RuntimeError("No trained model available.")

        # Try loading best weights
        weights_path = self.output_dir / "best_mep_model.pth"
        if weights_path.exists():
            self.model.load_state_dict(
                torch.load(weights_path, map_location=self.device, weights_only=False)
            )

        _, _, test_loader = self._make_loaders()
        self.model.eval()

        pred_params_all, true_params_all = [], []
        pred_qual_all, true_qual_all = [], []
        all_probs = []

        with torch.no_grad():
            for bx, bp, bq in test_loader:
                bx = bx.to(self.device)
                pp, pq = self.model(bx)
                pred_params_all.extend(pp.cpu().numpy())
                true_params_all.extend(bp.cpu().numpy())
                pred_qual_all.extend(torch.argmax(pq, dim=1).cpu().numpy())
                true_qual_all.extend(bq.cpu().numpy())
                all_probs.extend(torch.softmax(pq, dim=1).cpu().numpy())

        # Inverse-transform parameters
        pred_params_orig = self.param_scaler.inverse_transform(np.array(pred_params_all))
        true_params_orig = self.param_scaler.inverse_transform(np.array(true_params_all))

        from sklearn.metrics import (
            confusion_matrix, classification_report,
            mean_squared_error, mean_absolute_error,
        )

        accuracy = accuracy_score(true_qual_all, pred_qual_all)
        cm = confusion_matrix(true_qual_all, pred_qual_all)
        cls_report = classification_report(
            true_qual_all, pred_qual_all,
            target_names=list(self.QUALITY_MAP.keys()),
            output_dict=True,
        )

        param_metrics = {}
        for i, p in enumerate(self.mep_parameters):
            rmse = float(np.sqrt(mean_squared_error(true_params_orig[:, i], pred_params_orig[:, i])))
            r2 = float(r2_score(true_params_orig[:, i], pred_params_orig[:, i]))
            corr = float(np.corrcoef(true_params_orig[:, i], pred_params_orig[:, i])[0, 1])
            param_metrics[p] = {"rmse": rmse, "r2": r2, "correlation": corr}

        self._progress(100)

        return {
            "accuracy": accuracy,
            "confusion_matrix": cm,
            "classification_report": cls_report,
            "param_metrics": param_metrics,
            "pred_params": pred_params_orig,
            "true_params": true_params_orig,
            "pred_quality": np.array(pred_qual_all),
            "true_quality": np.array(true_qual_all),
        }
