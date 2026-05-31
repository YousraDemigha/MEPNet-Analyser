"""
Utility functions shared across the project.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import matplotlib

matplotlib.use("Agg")  # non-interactive backend by default
import matplotlib.pyplot as plt
import seaborn as sns


# ------------------------------------------------------------------
# Safe file saving with permission-error fallback
# ------------------------------------------------------------------
def safe_save_file(filepath: str | Path, save_func: Callable, *args, **kwargs) -> str:
    """
    Call *save_func* and, on PermissionError, retry with a timestamped name.
    Returns the path actually written.
    """
    filepath = str(filepath)
    try:
        save_func(*args, **kwargs)
        return filepath
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name, ext = os.path.splitext(filepath)
        alt = f"{name}_{ts}{ext}"
        save_func(*args, **kwargs)  # caller should use the new path
        return alt


# ------------------------------------------------------------------
# Plotting helpers
# ------------------------------------------------------------------
def plot_training_history(history_dict: dict, save_path: str | Path) -> str:
    """Generate and save a two-panel training history plot."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history_dict["train_loss"], label="Train", linewidth=2)
    axes[0].plot(history_dict["val_loss"], label="Validation", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history_dict["val_r2"], label="R²", linewidth=2, color="green")
    axes[1].plot(history_dict["val_acc"], label="Accuracy", linewidth=2, color="orange")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation Metrics")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = str(save_path)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_confusion_matrix(
    cm: np.ndarray, labels: list, save_path: str | Path
) -> str:
    """Generate and save a confusion-matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    save_path = str(save_path)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_parameter_correlations(
    param_metrics: dict, save_path: str | Path
) -> str:
    """Horizontal bar chart of per-parameter correlations."""
    names = list(param_metrics.keys())
    corrs = [param_metrics[n]["correlation"] for n in names]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(names, corrs, color="steelblue")
    ax.set_xlabel("Correlation Coefficient")
    ax.set_title("Prediction Accuracy by Parameter")
    ax.set_xlim(0, 1)
    ax.axvline(x=0.7, color="red", linestyle="--", label="Good threshold")
    ax.legend()
    plt.tight_layout()
    save_path = str(save_path)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_signal(signal: np.ndarray, title: str = "MEP Signal", save_path=None):
    """Plot a single 1-D waveform. Returns the Figure."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(signal, linewidth=1, color="steelblue")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(str(save_path), dpi=150)
    return fig
