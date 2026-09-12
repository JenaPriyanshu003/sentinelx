"""
SentinelX High-Throughput Predict Endpoints
Handles real-time image, video (with batched neural forward pass), and streaming frame requests.
"""

import base64
import os
import tempfile
from datetime import datetime, timezone
from typing import Optional
import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from PIL import Image
from backend.core.security import bearer_scheme, get_current_user_email
import backend.db.mongodb as db
from backend.ml.detector import detector
from backend.ml.evidence import generate_forensic_evidence, get_analysis_explanation

router = APIRouter(prefix="", tags=["Inference"])


@router.post("/predict/image")
async def predict_image(
    file: UploadFile = File(...),
    user_email: Optional[str] = Depends(get_current_user_email),
):
    """Analyze an uploaded image for deepfake facial manipulation."""
    if detector.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Neural model not initialized or unavailable."
        )

    try:
        raw_bytes = await file.read()
        nparr = np.frombuffer(raw_bytes, np.uint8)
        bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file format.")

    pf, pr, box = detector.infer(rgb)
    result = detector.build_verdict(pf, pr, "image")

    # Generate forensic visual slides & explanation
    pil_img = Image.fromarray(rgb)
    evidence = generate_forensic_evidence(pil_img, box, result["prediction"])
    why = get_analysis_explanation(result["prediction"] == "Fake", result["confidence"])
    result["evidence"] = evidence
    result["why"] = why

    if user_email and db.scans_col is not None:
        await db.scans_col.insert_one({
            **result,
            "user_email": user_email,
            "timestamp": datetime.now(timezone.utc),
        })

    return result


@router.post("/predict/video")
async def predict_video(
    file: UploadFile = File(...),
    user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    High-throughput video analysis.
    Extracts faces across sampled frames and executes inference in a single batched tensor pass.
    """
    if detector.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Neural model not initialized or unavailable."
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        num_samples = min(8, max(1, total))
        step = max(1, total // num_samples)

        sampled_crops = []
        best_crop_meta = {"pf": -1.0, "pil": None, "box": None}

        # Step 1: Rapid frame decoding & face cropping (fast upright pass)
        for i in range(num_samples):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
            ok, bgr_frame = cap.read()
            if ok:
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                face_data = detector.crop_faces_from_numpy(rgb_frame, allow_rotation=False)
                for crop, box in face_data:
                    if box is not None:
                        sampled_crops.append((crop, box, rgb_frame))

        # Fallback: if no faces detected in fast mode, try tilted sweep on middle frame
        if not sampled_crops and total > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
            ok, bgr_frame = cap.read()
            if ok:
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                face_data = detector.crop_faces_from_numpy(rgb_frame, allow_rotation=True)
                for crop, box in face_data:
                    if box is not None:
                        sampled_crops.append((crop, box, rgb_frame))

        cap.release()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    if not sampled_crops:
        raise HTTPException(status_code=400, detail="Could not detect facial features in video frames.")

    # Step 2: High-speed batched forward pass on ALL video faces at once
    crops_only = [c for c, _, _ in sampled_crops]
    scores = detector.infer_batch_crops(crops_only)

    fakes = [pf for pf, _ in scores]
    reals = [pr for _, pr in scores]

    for (pf, _), (_, box, rgb_frame) in zip(scores, sampled_crops):
        if pf > best_crop_meta["pf"]:
            best_crop_meta["pf"] = pf
            best_crop_meta["pil"] = Image.fromarray(rgb_frame)
            best_crop_meta["box"] = box

    avg_pf = sum(fakes) / len(fakes)
    avg_pr = sum(reals) / len(reals)
    result = detector.build_verdict(avg_pf, avg_pr, "video")

    if best_crop_meta["pil"] and best_crop_meta["box"]:
        evidence = generate_forensic_evidence(best_crop_meta["pil"], best_crop_meta["box"], result["prediction"])
    else:
        evidence = []

    why = get_analysis_explanation(result["prediction"] == "Fake", result["confidence"])
    result["evidence"] = evidence
    result["why"] = why

    if user_email and db.scans_col is not None:
        await db.scans_col.insert_one({
            **result,
            "user_email": user_email,
            "timestamp": datetime.now(timezone.utc),
        })

    return result


@router.post("/predict/frame")
async def predict_frame(request: Request):
    """
    Sub-50ms latency frame analysis endpoint for WebRTC and Chrome Extension lens.
    """
    if detector.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Neural model not initialized."
        )

    try:
        content_type = request.headers.get("content-type", "")
        raw = None

        if "application/json" in content_type:
            data = await request.json()
            if "frame_base64" in data and data["frame_base64"]:
                raw = base64.b64decode(data["frame_base64"].split(",")[-1])
        elif "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
            form = await request.form()
            if "file" in form:
                raw = await form["file"].read()
            elif "frame_base64" in form and form["frame_base64"]:
                raw = base64.b64decode(form["frame_base64"].split(",")[-1])

        if not raw:
            raise HTTPException(status_code=400, detail="No frame payload found in request.")

        nparr = np.frombuffer(raw, np.uint8)
        bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"status": "no_face", "prediction": "Unknown", "confidence": 0}

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pf, pr, box = detector.infer(rgb)

        if box is None:
            return {"status": "no_face", "prediction": "Unknown", "confidence": 0}

        result = detector.build_verdict(pf, pr, "frame")
        if box:
            result["face_box"] = box

        # Generate forensic slides and explanation
        pil_img = Image.fromarray(rgb)
        evidence = generate_forensic_evidence(pil_img, box, result["prediction"])
        why = get_analysis_explanation(result["prediction"] == "Fake", result["confidence"])
        result["evidence"] = evidence
        result["why"] = why

        auth_cred = await bearer_scheme(request)
        auth_user = await get_current_user_email(auth_cred) if auth_cred else None

        if auth_user and result["prediction"] == "Fake" and result["confidence"] > 85 and db.scans_col is not None:
            await db.scans_col.insert_one({
                **result,
                "user_email": auth_user,
                "timestamp": datetime.now(timezone.utc),
            })

        return result
    except Exception as exc:
        return {"status": "no_face", "prediction": "Unknown", "confidence": 0, "error": str(exc)}
