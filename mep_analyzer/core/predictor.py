"""
Inference wrapper for trained MEP multi-task model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import joblib

from .model import MEPMultiTaskCNN


class MEPPredictor:
    """
    Loads a trained model + scaler and provides single-signal prediction.
    """

    QUALITY_MAP = {"Good": 0, "Noisy": 1, "Artifact": 2}
    MORPHOLOGY_MAP = {
        "Monophasic": 0,
        "Biphasic": 1,
        "Polyphasic": 2,
        "Non-classified": 3
    }

    def __init__(
        self,
        weights_path: str | Path,
        scaler_path: str | Path,
        info_path: str | Path,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load model info
        info = joblib.load(str(info_path))
        self.mep_parameters: List[str] = info["mep_parameters"]
        self.quality_map: Dict[str, int] = info.get("quality_map", self.QUALITY_MAP)
        self.morphology_map: Dict[str, int] = info.get("morphology_map", self.MORPHOLOGY_MAP)
        self.signal_mean: float = info["signal_mean"]
        self.signal_std: float = info["signal_std"]
        self.test_indices: List[int] = info.get("test_indices", [])

        # Load scaler
        self.param_scaler = joblib.load(str(scaler_path))

        # Build & load model
        self.model = MEPMultiTaskCNN(
            num_mep_params=len(self.mep_parameters),
            num_quality_classes=len(self.quality_map),
            num_morphology_classes=len(self.morphology_map),
        )
        self.model.load_state_dict(
            torch.load(str(weights_path), map_location=self.device, weights_only=False)
        )
        self.model.to(self.device)
        self.model.eval()

    def predict(self, signal: np.ndarray) -> Dict:
        """
        Predict quality, parameters, and morphology from a raw 1-D waveform.

        Returns
        -------
        dict with keys: quality, confidence, parameters, morphology, morphology_confidence
        """
        # Normalise
        sig = (signal.astype(np.float32) - self.signal_mean) / (self.signal_std + 1e-8)
        x = torch.from_numpy(sig).float().unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            pred_params_norm, pred_quality_logits, pred_morph_logits = self.model(x)
            
            # Parameters
            pred_params = self.param_scaler.inverse_transform(
                pred_params_norm.cpu().numpy()
            )[0]
            
            # Quality
            pred_probs = torch.softmax(pred_quality_logits, dim=1).cpu().numpy()[0]
            pred_idx = int(np.argmax(pred_probs))
            pred_quality = list(self.quality_map.keys())[pred_idx]
            confidence = float(pred_probs[pred_idx])
            
            # Morphology
            pred_morph_probs = torch.softmax(pred_morph_logits, dim=1).cpu().numpy()[0]
            pred_morph_idx = int(np.argmax(pred_morph_probs))
            pred_morphology = list(self.morphology_map.keys())[pred_morph_idx]
            morph_confidence = float(pred_morph_probs[pred_morph_idx])

        params_dict = {
            p: float(pred_params[i]) for i, p in enumerate(self.mep_parameters)
        }

        result = {
            "quality": pred_quality,
            "confidence": confidence,
            "parameters": params_dict,
            "morphology": pred_morphology,
            "morphology_confidence": morph_confidence,
            "probabilities": {
                q: float(pred_probs[i]) for q, i in self.quality_map.items()
            },
            "morphology_probabilities": {
                m: float(pred_morph_probs[i]) for m, i in self.morphology_map.items()
            },
            "shape": self._describe_shape(pred_quality, pred_morphology, params_dict),
        }
        return result

    @staticmethod
    def _describe_shape(quality: str, morphology: str, params: Dict[str, float]) -> str:
        if quality == "Good":
            dur = params.get("manual_mep_duration_ms", 0)
            amp = params.get("p2p_amplitude", 0)
            
            desc = f"{morphology}"
            
            if dur < 15:
                desc += ", Short"
            elif dur > 30:
                desc += ", Long"
                
            if amp > 200:
                desc += ", Large amp"
            elif amp < 50:
                desc += ", Small amp"
                
            return desc
        elif quality == "Noisy":
            return "Noisy signal — shape unclear"
        else:
            return "Artifact — non-physiological"
