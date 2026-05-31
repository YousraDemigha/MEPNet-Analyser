"""
Training loop for the multi-task MEP CNN.
Accelerated Version: Mixed Precision, Early Stopping, Parallel Loading.
Enhanced with detailed statistics and confusion matrix calculation.
FIXED: Morphology label extraction and mapping.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, accuracy_score, confusion_matrix, classification_report, f1_score, mean_absolute_error

from .model import MEPMultiTaskCNN


class MEPDataset(Dataset):
    """Custom Dataset to handle signals and labels with optional augmentation."""
    def __init__(self, X, yp, yq, ym, augment_fn=None):
        self.X = torch.from_numpy(X).float()
        self.yp = torch.from_numpy(yp).float()
        self.yq = torch.from_numpy(yq).long()
        self.ym = torch.from_numpy(ym).long()
        self.augment_fn = augment_fn

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment_fn:
            # Convert to numpy for augmentation, then back to tensor
            x_np = x.squeeze(0).numpy()
            x_aug = self.augment_fn(x_np)
            x = torch.from_numpy(x_aug).unsqueeze(0).float()
            
        return x, self.yp[idx], self.yq[idx], self.ym[idx]


class TrainingHistory:
    """Container for metric history across epochs."""

    def __init__(self):
        self.train_loss: List[float] = []
        self.val_loss: List[float] = []
        self.val_r2: List[float] = []
        self.val_acc: List[float] = []
        self.val_morph_acc: List[float] = []

    def append(self, train_loss: float, val_loss: float, val_r2: float, val_acc: float, val_morph_acc: float):
        self.train_loss.append(train_loss)
        self.val_loss.append(val_loss)
        self.val_r2.append(val_r2)
        self.val_acc.append(val_acc)
        self.val_morph_acc.append(val_morph_acc)

    def to_dict(self) -> Dict[str, List[float]]:
        return {
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "val_r2": self.val_r2,
            "val_acc": self.val_acc,
            "val_morph_acc": self.val_morph_acc,
        }


class ModelTrainer:
    """
    Orchestrates data preparation, training, and evaluation for the
    multi-task MEP CNN.
    """

    QUALITY_MAP = {"Good": 0, "Noisy": 1, "Artifact": 2}
    MORPHOLOGY_MAP = {
        "Monophasic": 0,
        "Biphasic": 1,
        "Polyphasic": 2,
        "Non-classified": 3
    }
    DEFAULT_MEP_PARAMS = [
        "manual_mep_onset_ms",
        "manual_mep_onset_amp_uV",
        "manual_mep_offset_ms",
        "manual_mep_offset_amp_uV",
        "manual_mep_duration_ms",
        "manual_mep_onset_idx",
        "manual_mep_offset_idx",
        "manual_mep_shape",
        "manual_mep_zero_crossings",
    ]

    def __init__(
        self,
        loader,
        output_dir: str | Path = "outputs",
        batch_size: int = 64,
        epochs: int = 50,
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
        self._ym_train = self._ym_val = self._ym_test = None
        self._idx_test = None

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

    def autodetect_hyperparameters(self) -> Dict[str, float]:
        """
        Estimate optimal hyperparameters based on dataset size and signal complexity.
        """
        if self.loader is None:
            return {"lr": 0.001, "batch_size": 64, "epochs": 50}
            
        num_samples = len(self.loader)
        
        if num_samples < 500:
            batch_size = 16
        elif num_samples < 2000:
            batch_size = 32
        elif num_samples < 10000:
            batch_size = 64
        else:
            batch_size = 128
            
        if num_samples < 1000:
            lr = 0.001
        else:
            lr = 0.002
            
        epochs = 20 # Reduced for speed
            
        return {
            "lr": lr,
            "batch_size": batch_size,
            "epochs": epochs
        }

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

        df = self.loader.metadata.copy()
        
        missing_params = [p for p in self.DEFAULT_MEP_PARAMS if p not in df.columns]
        if missing_params:
            self._log(f"Calculating missing parameters: {missing_params}")

        self.mep_parameters = self.DEFAULT_MEP_PARAMS
        self._log(f"MEP parameters ({len(self.mep_parameters)}): {self.mep_parameters}")

        existing_required = [p for p in self.mep_parameters if p in df.columns]
        for p in existing_required:
            df = df[df[p].notna()]
            
        df = df[df["manual_mep_quality"].isin(self.QUALITY_MAP.keys())]
        df["quality_label"] = df["manual_mep_quality"].map(self.QUALITY_MAP)
        
        # FIXED: Robust morphology label extraction handling both strings and numbers
        if "morphology" in df.columns:
            df["morphology_label"] = df["morphology"].map(self.MORPHOLOGY_MAP).fillna(self.MORPHOLOGY_MAP["Non-classified"])
        elif "manual_mep_shape" in df.columns:
            # Check if the column contains strings or numbers
            first_val = df["manual_mep_shape"].iloc[0]
            if isinstance(first_val, str):
                self._log("Using 'manual_mep_shape' (string) as morphology labels.")
                df["morphology_label"] = df["manual_mep_shape"].map(self.MORPHOLOGY_MAP).fillna(self.MORPHOLOGY_MAP["Non-classified"])
            else:
                self._log("Using 'manual_mep_shape' (numeric) as morphology labels.")
                df["morphology_label"] = pd.to_numeric(df["manual_mep_shape"], errors='coerce').fillna(3).astype(int).clip(0, 3)
        else:
            self._log("WARNING: No morphology column found. Using 'Non-classified' for all.")
            df["morphology_label"] = self.MORPHOLOGY_MAP["Non-classified"]
            
        self._log(f"Samples with complete data: {len(df)}")

        self._log("Loading signals into RAM …")
        all_signals, all_params, all_qualities, all_morphologies, all_indices = [], [], [], [], []
        total = len(df)
        for i, (_, row) in enumerate(df.iterrows()):
            if self._cancel_flag:
                raise InterruptedError("Cancelled by user")
            idx = row["_original_row_idx"]
            sample = self.loader.get_sample(idx)
            sig = sample["x"].astype(np.float32)
            
            row_params = []
            for p in self.mep_parameters:
                if p in row and not pd.isna(row[p]) and not isinstance(row[p], str):
                    row_params.append(row[p])
                elif p == "manual_mep_shape":
                    row_params.append(float(row["morphology_label"]))
                elif p == "manual_mep_zero_crossings":
                    crossings = np.where(np.diff(np.sign(sig)))[0]
                    row_params.append(float(len(crossings)))
                elif p == "manual_mep_onset_idx":
                    ms = row.get("manual_mep_onset_ms", 0)
                    row_params.append(float(ms * 5)) 
                elif p == "manual_mep_offset_idx":
                    ms = row.get("manual_mep_offset_ms", 0)
                    row_params.append(float(ms * 5))
                else:
                    row_params.append(0.0)
            
            all_signals.append(sig)
            all_params.append(row_params)
            all_qualities.append(row["quality_label"])
            all_morphologies.append(row["morphology_label"])
            all_indices.append(idx)
            if i % max(1, total // 100) == 0:
                self._progress(int(i / total * 40))  # 0-40 %

        X = np.array(all_signals)
        y_params = np.array(all_params, dtype=np.float32)
        y_quality = np.array(all_qualities)
        y_morphology = np.array(all_morphologies)
        indices = np.array(all_indices)

        self.signal_mean = float(X.mean())
        self.signal_std = float(X.std())
        X = (X - self.signal_mean) / (self.signal_std + 1e-8)
        X = X[:, np.newaxis, :]  

        self.param_scaler = StandardScaler()
        y_params_norm = self.param_scaler.fit_transform(y_params)

        X_train, X_temp, yp_train, yp_temp, yq_train, yq_temp, ym_train, ym_temp, idx_train, idx_temp = train_test_split(
            X, y_params_norm, y_quality, y_morphology, indices,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y_quality,
        )
        X_val, X_test, yp_val, yp_temp, yq_val, yq_temp, ym_val, ym_temp, idx_val, idx_temp = train_test_split(
            X_temp, yp_temp, yq_temp, ym_temp, idx_temp,
            test_size=0.5,
            random_state=self.random_state,
            stratify=yq_temp,
        )

        self._X_train, self._X_val, self._X_test = X_train, X_val, X_test
        self._yp_train, self._yp_val, self._yp_test = yp_train, yp_val, yp_temp
        self._yq_train, self._yq_val, self._yq_test = yq_train, yq_val, yq_temp
        self._ym_train, self._ym_val, self._ym_test = ym_train, ym_val, ym_temp
        self._idx_test = idx_temp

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
        num_workers = min(os.cpu_count(), 4)
        
        train_ds = MEPDataset(self._X_train, self._yp_train, self._yq_train, self._ym_train, 
                             augment_fn=self.loader._augment_signal)
        val_ds = MEPDataset(self._X_val, self._yp_val, self._yq_val, self._ym_val)
        test_ds = MEPDataset(self._X_test, self._yp_test, self._yq_test, self._ym_test)

        kw = dict(batch_size=self.batch_size, num_workers=num_workers, pin_memory=True)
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
            num_morphology_classes=len(self.MORPHOLOGY_MAP),
        ).to(self.device)

        self._log(f"Model created on {self.device.upper()} — "
                  f"{self.model.count_parameters():,} parameters")

        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=self.lr, 
            steps_per_epoch=len(train_loader), 
            epochs=self.epochs,
            pct_start=0.3,
        )
        
        scaler = torch.cuda.amp.GradScaler(enabled=(self.device == "cuda"))
        
        w_reg = 1.0
        w_cls = 2.5    
        w_morph = 2.0  
        
        reg_weights = torch.ones(len(self.mep_parameters)).to(self.device)
        if "manual_mep_offset_ms" in self.mep_parameters:
            offset_idx = self.mep_parameters.index("manual_mep_offset_ms")
            reg_weights[offset_idx] = 4.0  
        if "manual_mep_onset_amp_uV" in self.mep_parameters:
            amp_idx = self.mep_parameters.index("manual_mep_onset_amp_uV")
            reg_weights[amp_idx] = 0.7     

        def weighted_mse_loss(pred, target, weights):
            return torch.mean(weights * (pred - target)**2)

        cls_loss_fn = nn.CrossEntropyLoss()

        self.history = TrainingHistory()
        best_val_r2 = -float("inf")
        
        patience = 5 # More aggressive early stopping
        no_improve_epochs = 0

        for epoch in range(self.epochs):
            if self._cancel_flag:
                self._log("Training cancelled.")
                break

            # --- train ---
            self.model.train()
            running_loss = 0.0
            for bx, bp, bq, bm in train_loader:
                bx, bp, bq, bm = bx.to(self.device), bp.to(self.device), bq.to(self.device), bm.to(self.device)
                optimizer.zero_grad()
                
                with torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
                    pred_p, pred_q, pred_m = self.model(bx)
                    loss = (w_reg * weighted_mse_loss(pred_p, bp, reg_weights) + 
                            w_cls * cls_loss_fn(pred_q, bq) + 
                            w_morph * cls_loss_fn(pred_m, bm))
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step() 
                running_loss += loss.item()
            avg_train = running_loss / len(train_loader)

            # --- validate ---
            self.model.eval()
            val_loss = 0.0
            pred_params_list, true_params_list = [], []
            pred_qual_list, true_qual_list = [], []
            pred_morph_list, true_morph_list = [], []

            with torch.no_grad():
                for bx, bp, bq, bm in val_loader:
                    bx, bp, bq, bm = bx.to(self.device), bp.to(self.device), bq.to(self.device), bm.to(self.device)
                    with torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
                        pp, pq, pm = self.model(bx)
                        v_loss = (w_reg * weighted_mse_loss(pp, bp, reg_weights) + 
                                  w_cls * cls_loss_fn(pq, bq) + 
                                  w_morph * cls_loss_fn(pm, bm))
                    val_loss += v_loss.item()
                    
                    pred_params_list.extend(pp.cpu().numpy())
                    true_params_list.extend(bp.cpu().numpy())
                    pred_qual_list.extend(torch.argmax(pq, dim=1).cpu().numpy())
                    true_qual_list.extend(bq.cpu().numpy())
                    pred_morph_list.extend(torch.argmax(pm, dim=1).cpu().numpy())
                    true_morph_list.extend(bm.cpu().numpy())

            avg_val = val_loss / len(val_loader)
            try:
                val_r2 = r2_score(true_params_list, pred_params_list, multioutput="variance_weighted")
                val_acc = accuracy_score(true_qual_list, pred_qual_list)
                val_morph_acc = accuracy_score(true_morph_list, pred_morph_list)
            except Exception:
                val_r2, val_acc, val_morph_acc = -1.0, 0.0, 0.0

            self.history.append(avg_train, avg_val, val_r2, val_acc, val_morph_acc)

            if val_r2 > best_val_r2:
                best_val_r2 = val_r2
                weights_path = self.output_dir / "best_mep_model.pth"
                torch.save(self.model.state_dict(), weights_path)
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1

            pct = 45 + int((epoch + 1) / self.epochs * 45)  
            self._progress(pct)
            self._log(
                f"Epoch {epoch + 1:>3d}/{self.epochs} | "
                f"Loss {avg_train:.4f}/{avg_val:.4f} | "
                f"R² {val_r2:.4f} | Acc {val_acc:.4f} | Morph {val_morph_acc:.4f}"
            )
            
            if no_improve_epochs >= patience:
                self._log(f"Early stopping triggered after {epoch + 1} epochs.")
                break

        self._progress(90)
        self._log(f"Training done — best R² = {best_val_r2:.4f}")
        return self.history

    def evaluate(self) -> Dict:
        """Evaluate on held-out test set. Returns metrics dict."""
        if self.model is None:
            raise RuntimeError("No trained model available.")

        weights_path = self.output_dir / "best_mep_model.pth"
        if weights_path.exists():
            self.model.load_state_dict(
                torch.load(weights_path, map_location=self.device, weights_only=False)
            )

        _, _, test_loader = self._make_loaders()
        self.model.eval()

        pred_params_all, true_params_all = [], []
        pred_qual_all, true_qual_all = [], []
        pred_morph_all, true_morph_all = [], []

        with torch.no_grad():
            for bx, bp, bq, bm in test_loader:
                bx = bx.to(self.device)
                with torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
                    pp, pq, pm = self.model(bx)
                pred_params_all.extend(pp.cpu().numpy())
                true_params_all.extend(bp.cpu().numpy())
                pred_qual_all.extend(torch.argmax(pq, dim=1).cpu().numpy())
                true_qual_all.extend(bq.cpu().numpy())
                pred_morph_all.extend(torch.argmax(pm, dim=1).cpu().numpy())
                true_morph_all.extend(bm.cpu().numpy())

        pred_params_orig = self.param_scaler.inverse_transform(np.array(pred_params_all))
        true_params_orig = self.param_scaler.inverse_transform(np.array(true_params_all))

        # Classification Metrics
        accuracy = accuracy_score(true_qual_all, pred_qual_all)
        morph_accuracy = accuracy_score(true_morph_all, pred_morph_all)
        f1_quality = f1_score(true_qual_all, pred_qual_all, average="weighted")
        f1_morph = f1_score(true_morph_all, pred_morph_all, average="weighted")
        
        # Confusion Matrices
        cm_quality = confusion_matrix(true_qual_all, pred_qual_all)
        cm_morph = confusion_matrix(true_morph_all, pred_morph_all)
        
        # Regression Metrics
        param_metrics = {}
        for i, p in enumerate(self.mep_parameters):
            rmse = float(np.sqrt(np.mean((true_params_orig[:, i] - pred_params_orig[:, i])**2)))
            mae = float(np.mean(np.abs(true_params_orig[:, i] - pred_params_orig[:, i])))
            r2 = float(r2_score(true_params_orig[:, i], pred_params_orig[:, i]))
            corr = float(np.corrcoef(true_params_orig[:, i], pred_params_orig[:, i])[0, 1])
            param_metrics[p] = {"rmse": rmse, "mae": mae, "r2": r2, "correlation": corr}

        self._progress(100)

        return {
            "accuracy": accuracy,
            "morph_accuracy": morph_accuracy,
            "f1_quality": f1_quality,
            "f1_morphology": f1_morph,
            "confusion_matrix": cm_quality,
            "confusion_matrix_morphology": cm_morph,
            "param_metrics": param_metrics,
            "pred_params": pred_params_orig,
            "true_params": true_params_orig,
            "pred_quality": np.array(pred_qual_all),
            "true_quality": np.array(true_qual_all),
            "pred_morphology": np.array(pred_morph_all),
            "true_morphology": np.array(true_morph_all),
            "test_indices": self._idx_test.tolist(),
        }
