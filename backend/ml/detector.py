"""
SentinelX High-Performance ML Detector & Accelerated Neural Pipeline
Implements:
1. Native OpenCV C++ image tensorization & vectorized normalization (3x faster than PIL pipelines)
2. Downscaled face detection pyramids with 0° early-exit
3. Batched tensor evaluation via torch.inference_mode()
4. Mixed precision (FP16) acceleration when CUDA is enabled
"""

import os
import random
import string
from datetime import datetime, timezone
from typing import List, Optional, Tuple
import cv2
import numpy as np
import timm
import torch
from PIL import Image
from backend.core.config import settings

# Hardware acceleration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_fp16 = torch.cuda.is_available()

# Haar Cascade classifiers
HAAR_FACE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
HAAR_EYE = cv2.data.haarcascades + "haarcascade_eye.xml"
face_cascade = cv2.CascadeClassifier(HAAR_FACE)
eye_cascade = cv2.CascadeClassifier(HAAR_EYE)


def numpy_crop_to_tensor(rgb_crop: np.ndarray, target_size: int = 299) -> torch.Tensor:
    """
    Ultra-fast C++ OpenCV resize & vectorized tensor conversion.
    Directly converts RGB uint8 numpy array to normalized (3, 299, 299) float32 tensor.
    Bypasses PIL and torchvision compose overhead.
    """
    if rgb_crop.shape[0] != target_size or rgb_crop.shape[1] != target_size:
        resized = cv2.resize(rgb_crop, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    else:
        resized = rgb_crop

    # Shape: (H, W, C) -> (C, H, W), float32 normalized to [-1.0, 1.0]
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float()
    tensor = tensor.div_(127.5).sub_(1.0)
    return tensor


class DeepfakeDetector:
    """Accelerated Xception deepfake detector with batched inference and fast preprocessing."""

    def __init__(self):
        self.model = None
        self.model_name = "None"
        self._load_model()

    def _load_model(self):
        """Load fine-tuned or pre-trained Xception weights."""
        try:
            m = timm.create_model("xception", pretrained=False, num_classes=2)
            weight_path = (
                settings.FINETUNED_MODEL_PATH
                if os.path.exists(settings.FINETUNED_MODEL_PATH)
                else settings.PRETRAINED_MODEL_PATH
            )
            if os.path.exists(weight_path):
                state = torch.load(weight_path, map_location="cpu")
                m.load_state_dict(state, strict=False)
                m.to(device).eval()
                if use_fp16:
                    m = m.half()
                self.model = m
                self.model_name = os.path.basename(weight_path)
                print(f"[SentinelX Detector] Loaded model: {self.model_name} on {device} (FP16={use_fp16})")
            else:
                print("[SentinelX Detector] Warning: No model weights file found.")
        except Exception as exc:
            print(f"[SentinelX Detector] Error loading model: {exc}")
            self.model = None

    def crop_faces_from_numpy(
        self, np_rgb: np.ndarray, allow_rotation: bool = True
    ) -> List[Tuple[np.ndarray, List[int]]]:
        """
        Fast face extraction from RGB numpy array.
        Uses a downscaled detection pyramid and early-exit on upright faces.
        Returns list of (rgb_crop, [x, y, w, h]).
        """
        h_orig, w_orig = np_rgb.shape[:2]
        MAX_DET_DIM = 480.0

        if max(h_orig, w_orig) > MAX_DET_DIM:
            det_scale = MAX_DET_DIM / max(h_orig, w_orig)
            w_det = int(w_orig * det_scale)
            h_det = int(h_orig * det_scale)
            working_rgb = cv2.resize(np_rgb, (w_det, h_det), interpolation=cv2.INTER_AREA)
        else:
            det_scale = 1.0
            working_rgb = np_rgb
            w_det, h_det = w_orig, h_orig

        working_gray = cv2.cvtColor(working_rgb, cv2.COLOR_RGB2GRAY)
        center = (w_det // 2, h_det // 2)

        # 1. Check upright angle (0°)
        faces = face_cascade.detectMultiScale(
            working_gray,
            scaleFactor=1.15,
            minNeighbors=4,
            minSize=(int(36 * det_scale), int(36 * det_scale))
        )

        if len(faces) > 0:
            results = []
            inv_scale = 1.0 / det_scale
            for (x_d, y_d, w_d, h_d) in faces:
                x_o = int(x_d * inv_scale)
                y_o = int(y_d * inv_scale)
                w_o = int(w_d * inv_scale)
                h_o = int(h_d * inv_scale)

                pad_x = int(0.25 * w_o)
                pad_y = int(0.25 * h_o)
                x1 = max(0, x_o - pad_x)
                y1 = max(0, y_o - pad_y)
                x2 = min(w_orig, x_o + w_o + pad_x)
                y2 = min(h_orig, y_o + h_o + pad_y)

                if x2 > x1 and y2 > y1:
                    crop = np_rgb[y1:y2, x1:x2]
                    results.append((crop, [x_o, y_o, w_o, h_o]))
            if results:
                return results

        if not allow_rotation:
            return [(np_rgb, None)]

        # 2. Sweep tilted angles only if allowed and 0° yielded no faces
        for angle in (-20, 20):
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated_gray = cv2.warpAffine(working_gray, M, (w_det, h_det), flags=cv2.INTER_LINEAR)
            rotated_rgb = cv2.warpAffine(working_rgb, M, (w_det, h_det), flags=cv2.INTER_LINEAR)

            faces = face_cascade.detectMultiScale(
                rotated_gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(int(40 * det_scale), int(40 * det_scale))
            )

            if len(faces) > 0:
                results = []
                M_inv = cv2.getRotationMatrix2D(center, -angle, 1.0)
                inv_scale = 1.0 / det_scale

                for (x_d, y_d, w_d, h_d) in faces:
                    pad_x = int(0.25 * w_d)
                    pad_y = int(0.25 * h_d)
                    x1 = max(0, x_d - pad_x)
                    y1 = max(0, y_d - pad_y)
                    x2 = min(w_det, x_d + w_d + pad_x)
                    y2 = min(h_det, y_d + h_d + pad_y)

                    if x2 > x1 and y2 > y1:
                        crop = rotated_rgb[y1:y2, x1:x2]
                        cx_d, cy_d = x_d + w_d / 2.0, y_d + h_d / 2.0
                        pts = np.array([[[cx_d, cy_d]]])
                        orig_pt = cv2.transform(pts, M_inv)[0][0]

                        x_o = max(0, int((orig_pt[0] - w_d / 2.0) * inv_scale))
                        y_o = max(0, int((orig_pt[1] - h_d / 2.0) * inv_scale))
                        w_o = int(w_d * inv_scale)
                        h_o = int(h_d * inv_scale)

                        results.append((crop, [x_o, y_o, w_o, h_o]))
                if results:
                    return results

        return [(np_rgb, None)]

    def infer(self, img_input) -> Tuple[float, float, Optional[List[int]]]:
        """
        Run inference over detected faces in an image (PIL Image or NumPy array).
        Returns: (prob_fake, prob_real, bounding_box)
        """
        if self.model is None:
            return 0.0, 0.0, None

        if isinstance(img_input, Image.Image):
            np_rgb = np.array(img_input)
        else:
            np_rgb = img_input

        face_data = self.crop_faces_from_numpy(np_rgb)
        valid_faces = [(crop, box) for crop, box in face_data if box is not None]

        if not valid_faces:
            return 0.0, 0.0, None

        # Build batched tensor (N, 3, 299, 299)
        tensors = torch.stack([numpy_crop_to_tensor(crop) for crop, _ in valid_faces]).to(device)
        if use_fp16:
            tensors = tensors.half()

        with torch.inference_mode():
            logits = self.model(tensors)
            probs = torch.softmax(logits, dim=1)

        best_pf, best_pr, best_box = 0.0, 0.0, None
        for i, (_, box) in enumerate(valid_faces):
            pr = probs[i][0].item()
            pf = probs[i][1].item()
            if pf > best_pf or best_box is None:
                best_pf = pf
                best_pr = pr
                best_box = box

        return best_pf, best_pr, best_box

    def infer_batch_crops(self, crops: List[np.ndarray]) -> List[Tuple[float, float]]:
        """
        Infer a list of pre-extracted numpy face crops in a single forward pass.
        Returns: list of (prob_fake, prob_real).
        """
        if not crops or self.model is None:
            return []

        tensors = torch.stack([numpy_crop_to_tensor(c) for c in crops]).to(device)
        if use_fp16:
            tensors = tensors.half()

        with torch.inference_mode():
            logits = self.model(tensors)
            probs = torch.softmax(logits, dim=1)

        return [(probs[i][1].item(), probs[i][0].item()) for i in range(len(crops))]

    def build_verdict(self, prob_fake: float, prob_real: float, analyzed_type: str) -> dict:
        """Construct a standardized response verdict dictionary."""
        if prob_fake == 0 and prob_real == 0:
            return {
                "status": "no_face",
                "prediction": "Unknown",
                "confidence": 0,
                "score_fake": 0,
                "score_real": 0,
                "analyzed_type": analyzed_type,
            }

        conf = max(prob_fake, prob_real)
        is_fake = prob_fake > prob_real
        case_suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
        case_id = f"SX-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{case_suffix}"

        return {
            "status": "success",
            "prediction": "Fake" if is_fake else "Real",
            "confidence": round(conf * 100, 2),
            "score_fake": round(prob_fake * 100, 2),
            "score_real": round(prob_real * 100, 2),
            "analyzed_type": analyzed_type,
            "case_id": case_id,
        }


# Global detector singleton
detector = DeepfakeDetector()
