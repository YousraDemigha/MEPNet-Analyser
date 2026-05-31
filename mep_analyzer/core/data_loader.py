"""
Data loader for MEP signals stored in Parquet (metadata) + Zarr (arrays).
"""

import hashlib
from pathlib import Path
from typing import Optional, Dict, List, Any

import numpy as np
import pandas as pd
import zarr


class ExistingMarkedDataLoader:
    """
    Loads MEP data from a paired Parquet metadata file and Zarr array store.
    
    The Parquet file contains per-channel rows with level_* hierarchy columns,
    epoch/channel identifiers, and manual MEP annotations. The Zarr store
    holds the raw waveform arrays keyed by epoch.
    """

    def __init__(self, parquet_path: str | Path, zarr_path: str | Path):
        self.parquet_path = Path(parquet_path)
        self.zarr_path = Path(zarr_path)

        if not self.parquet_path.exists():
            raise FileNotFoundError(f"Parquet file not found: {self.parquet_path}")
        if not self.zarr_path.exists():
            raise FileNotFoundError(f"Zarr store not found: {self.zarr_path}")

        self.metadata = pd.read_parquet(self.parquet_path).copy()
        self.zarr_root = zarr.open(str(self.zarr_path), mode="r")

        if "arrays" not in self.zarr_root:
            raise KeyError("Zarr store does not contain 'arrays' group")

        self.metadata = self.metadata.reset_index(drop=False).rename(
            columns={"index": "_original_row_idx"}
        )

        self.level_cols = sorted(
            [c for c in self.metadata.columns if c.startswith("level_")]
        )
        if not self.level_cols:
            raise ValueError("No level_* columns found in parquet")

        for col in ("epoch", "channel"):
            if col not in self.metadata.columns:
                raise ValueError(f"Column '{col}' not found in parquet")

        self.metadata["combo_str"] = self.metadata.apply(
            self._build_combo_str_from_row, axis=1
        )
        self.metadata["combo_hash"] = self.metadata["combo_str"].apply(
            lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
        )
        self.metadata["epoch_key"] = self.metadata.apply(
            lambda row: f"{row['combo_hash']}_epoch_{int(row['epoch'])}", axis=1
        )

        self.channel_orders = self._build_channel_orders()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _build_combo_str_from_row(self, row: pd.Series) -> str:
        level_combination = {col: row[col] for col in self.level_cols}
        return "_".join(f"{k}_{v}" for k, v in sorted(level_combination.items()))

    def _build_channel_orders(self) -> Dict[str, List[str]]:
        channel_orders: Dict[str, List[str]] = {}
        grouped = self.metadata.sort_values("_original_row_idx").groupby(
            ["combo_hash", "epoch"], sort=False
        )
        for (combo_hash, _epoch), g in grouped:
            ch_list = g["channel"].tolist()
            if combo_hash not in channel_orders:
                channel_orders[combo_hash] = ch_list
            else:
                if channel_orders[combo_hash] != ch_list:
                    raise ValueError(
                        f"Channel order mismatch for combo_hash={combo_hash}."
                    )
        return channel_orders

    def _augment_signal(self, x: np.ndarray) -> np.ndarray:
        """Apply random 1D signal augmentations (Refined probabilities)."""
        x_aug = x.copy()
        
        # 1. Gaussian Noise (Reduced probability to 0.2)
        if np.random.rand() < 0.2:
            noise_level = np.random.uniform(0.01, 0.03) # Slightly lower noise
            noise = np.random.normal(0, noise_level * np.std(x_aug), x_aug.shape)
            x_aug += noise
            
        # 2. Amplitude Scaling (0.9x to 1.1x - tighter range)
        if np.random.rand() < 0.3:
            scale = np.random.uniform(0.9, 1.1)
            x_aug *= scale
            
        # 3. Baseline Wander (Reduced probability to 0.15)
        if np.random.rand() < 0.15:
            length = len(x_aug)
            freq = np.random.uniform(0.5, 1.5)
            phase = np.random.uniform(0, 2 * np.pi)
            amp = np.random.uniform(0.03, 0.10) * np.std(x_aug) # Lower amplitude
            t = np.linspace(0, 1, length)
            wander = amp * np.sin(2 * np.pi * freq * t + phase)
            x_aug += wander
            
        return x_aug

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.metadata)

    def get_row(self, idx: int) -> pd.Series:
        return self.metadata.iloc[idx]

    def get_epoch_array(self, epoch_key: str) -> np.ndarray:
        arrays_group = self.zarr_root["arrays"]
        if epoch_key not in arrays_group:
            available = list(arrays_group.keys())[:10]
            raise KeyError(
                f"Epoch key '{epoch_key}' not found. "
                f"Example available keys: {available}"
            )
        return arrays_group[epoch_key][:]

    def get_sample(self, idx: int, augment: bool = False) -> Dict[str, Any]:
        """Return waveform + metadata for a single channel-epoch sample."""
        row = self.get_row(idx)
        epoch_key = row["epoch_key"]
        combo_hash = row["combo_hash"]
        channel_name = row["channel"]

        epoch_array = self.get_epoch_array(epoch_key)

        if epoch_array.ndim != 2:
            raise ValueError(
                f"Expected 2-D epoch array (n_channels, n_samples), "
                f"got shape {epoch_array.shape}"
            )

        channel_order = self.channel_orders[combo_hash]
        if channel_name not in channel_order:
            raise KeyError(
                f"Channel '{channel_name}' not in order {channel_order}"
            )

        channel_index = channel_order.index(channel_name)
        if channel_index >= epoch_array.shape[0]:
            raise IndexError(
                f"Channel index {channel_index} out of bounds for shape "
                f"{epoch_array.shape}"
            )

        x = epoch_array[channel_index, :]
        
        if augment:
            x = self._augment_signal(x)

        return {
            "x": x,
            "y": row.get("manual_mep_quality"),
            "metadata": row.to_dict(),
            "channel_index": channel_index,
        }

    def get_available_columns(self) -> List[str]:
        """Return all column names in the metadata DataFrame."""
        return list(self.metadata.columns)

    def get_quality_distribution(self) -> Dict[str, int]:
        """Return counts per quality label."""
        if "manual_mep_quality" not in self.metadata.columns:
            return {}
        return self.metadata["manual_mep_quality"].value_counts().to_dict()

    def get_signal_length(self) -> int:
        """Get the number of time-points in each waveform."""
        sample = self.get_sample(0)
        return sample["x"].shape[0]
