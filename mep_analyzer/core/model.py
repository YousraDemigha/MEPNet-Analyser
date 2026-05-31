"""
Multi-task 1-D CNN for MEP quality classification, parameter regression, and morphology classification.
Enhanced with Residual Connections and deeper architecture.
"""

import torch
import torch.nn as nn


class ResidualBlock1D(nn.Module):
    """A simple 1-D Residual Block."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, 1, padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out


class MEPMultiTaskCNN(nn.Module):
    """
    Shared-backbone 1-D CNN with Residual Connections and three heads:
      - regression_head     → predicts continuous MEP parameters
      - classification_head → predicts quality class (Good / Noisy / Artifact)
      - morphology_head     → predicts morphology (Monophasic / Biphasic / Polyphasic / Non-classified)
    """

    def __init__(self, num_mep_params: int = 9, num_quality_classes: int = 3, num_morphology_classes: int = 4):
        super().__init__()
        self.num_mep_params = num_mep_params
        self.num_quality_classes = num_quality_classes
        self.num_morphology_classes = num_morphology_classes

        # ---- shared backbone (High-Speed Optimized) ----
        self.initial = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=15, padding=7, stride=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )

        self.layer1 = ResidualBlock1D(16, 32, kernel_size=7, stride=2, padding=3)
        self.layer2 = ResidualBlock1D(32, 64, kernel_size=5, stride=2, padding=2)
        self.layer3 = ResidualBlock1D(64, 128, kernel_size=3, stride=2, padding=1)

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # ---- task-specific heads (Optimized for Speed) ----
        self.regression_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_mep_params),
        )

        self.classification_head = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_quality_classes),
        )

        self.morphology_head = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_morphology_classes),
        )

    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : Tensor of shape (batch, 1, signal_length)

        Returns
        -------
        reg_out : (batch, num_mep_params)
        cls_out : (batch, num_quality_classes) — raw logits
        morph_out : (batch, num_morphology_classes) — raw logits
        """
        x = self.initial(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)  # (batch, 128)

        return self.regression_head(x), self.classification_head(x), self.morphology_head(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
