"""
Multi-task 1-D CNN for MEP quality classification + parameter regression.
"""

import torch
import torch.nn as nn


class MEPMultiTaskCNN(nn.Module):
    """
    Shared-backbone 1-D CNN with two heads:
      - regression_head  → predicts continuous MEP parameters
      - classification_head → predicts quality class (Good / Noisy / Artifact)
    """

    def __init__(self, num_mep_params: int = 7, num_quality_classes: int = 3):
        super().__init__()
        self.num_mep_params = num_mep_params
        self.num_quality_classes = num_quality_classes

        # ---- shared backbone ----
        self.conv1 = nn.Conv1d(1, 32, kernel_size=7, padding=3, stride=2)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2, stride=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(2)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # ---- task-specific heads ----
        self.regression_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_mep_params),
        )

        self.classification_head = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_quality_classes),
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
        """
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = torch.relu(self.bn3(self.conv3(x)))
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)  # (batch, 128)

        return self.regression_head(x), self.classification_head(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
