"""Vehicle appearance features: segmentation-aware paint colour and optional trained OSNet Re-ID.

OSNet is loaded lazily from Torchreid. If its optional dependencies/weights are
unavailable, the API reports that state and uses a clearly-labelled handcrafted
fallback; it never calls the fallback a trained embedding.
"""
from __future__ import annotations
import os
from functools import lru_cache
import cv2
import numpy as np


def _body_roi(crop: np.ndarray, mask: np.ndarray | None = None):
    """Prefer the central visible body panels; avoid much of the roof, glass and tyres."""
    h, w = crop.shape[:2]
    x1, x2 = int(w * .10), max(int(w * .90), 1)
    y1, y2 = int(h * .20), max(int(h * .82), 1)
    roi = crop[y1:y2, x1:x2]
    roi_mask = mask[y1:y2, x1:x2] if mask is not None and mask.shape[:2] == crop.shape[:2] else None
    return roi, roi_mask


def colour_profile(crop: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Estimate broad paint colour from the central, segmented vehicle body."""
    unknown = {
        "colour": "unknown",
        "secondary_colour": "unknown",
        "colour_confidence": 0.0,
        "colour_detail": "Insufficient usable vehicle-body pixels",
    }
    if crop is None or crop.size == 0 or crop.shape[0] < 24 or crop.shape[1] < 24:
        return {**unknown, "colour_detail": "Vehicle crop is too small for reliable paint estimation"}

    roi, roi_mask = _body_roi(crop, mask)
    if roi.size == 0:
        return unknown

    # Reject heavily blurred crops: motion blur and distant vehicles can create
    # misleading mixed HSV votes even when a detector returns a valid box.
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())
    if sharpness < 10.0:
        return {**unknown, "colour_detail": f"Vehicle crop too blurred for paint estimate (sharpness {sharpness:.1f})"}

    has_mask = roi_mask is not None
    if has_mask:
        binary = (roi_mask > 0).astype(np.uint8)
        eroded = cv2.erode(binary, np.ones((3, 3), np.uint8), iterations=1)
        if int(eroded.sum()) >= 35:
            roi_mask = eroded

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    hue, saturation, value = cv2.split(hsv)

    # Discard deep shadows and clipped highlights. The instance mask, when present,
    # prevents road/grass pixels outside the detected vehicle from entering the vote.
    valid = (value >= 24) & (value <= 245)
    if has_mask:
        valid &= roi_mask > 0
    pixel_count = int(valid.sum())
    if pixel_count < (80 if has_mask else 120):
        return {**unknown, "colour_detail": f"Insufficient usable body pixels ({pixel_count})"}

    chromatic = valid & (saturation >= 42)
    chromatic_count = int(chromatic.sum())
    chromatic_ratio = chromatic_count / max(1, pixel_count)
    median_value = float(np.median(value[valid]))
    median_lightness = float(np.median(lab[:, :, 0][valid]))

    # Neutral classes use robust brightness/lightness statistics, not a single
    # bright reflection or dark tyre pixel. Grey and silver intentionally share a class.
    if chromatic_ratio < 0.22:
        lightness = lab[:, :, 0][valid].astype(np.float32)
        spread = float(np.percentile(lightness, 85) - np.percentile(lightness, 15))
        if median_value < 72 and median_lightness < 100:
            name = "black"
        elif median_value > 185 and median_lightness > 175:
            name = "white"
        else:
            name = "silver / gray"
        consistency = max(0.0, 1.0 - min(1.0, spread / 105.0))
        sample_quality = min(1.0, pixel_count / 700.0)
        confidence = 0.50 + 0.24 * consistency + 0.10 * sample_quality
        if not has_mask:
            confidence = min(confidence, 0.60)
        return {
            "colour": name,
            "secondary_colour": "unknown",
            "colour_confidence": round(float(np.clip(confidence, 0.45, 0.88)), 3),
            "colour_detail": (
                f"{'Masked' if has_mask else 'Unmasked fallback'} neutral body estimate; "
                f"{pixel_count} usable pixels; median brightness {median_value:.0f}/255"
            ),
        }

    # Bound saturation weights so one vivid reflection or stray pixel cannot
    # overwhelm the rest of the body-panel colour distribution.
    h = hue[chromatic]
    s = saturation[chromatic].astype(np.float32)
    weights = np.clip(s, 55.0, 190.0)
    families = {
        "red": ((h < 10) | (h >= 170)),
        "orange": ((h >= 10) & (h < 22)),
        "yellow": ((h >= 22) & (h < 35)),
        "green": ((h >= 35) & (h < 85)),
        "blue": ((h >= 85) & (h < 130)),
        "purple": ((h >= 130) & (h < 170)),
    }
    family_weights = {
        name: float(weights[family_mask].sum())
        for name, family_mask in families.items()
    }
    total_weight = sum(family_weights.values())
    if total_weight <= 1e-6:
        return unknown

    ranked = sorted(family_weights.items(), key=lambda item: item[1], reverse=True)
    primary, primary_weight = ranked[0]
    primary_share = primary_weight / total_weight
    secondary, secondary_weight = ranked[1]
    secondary_share = secondary_weight / total_weight
    margin = primary_share - secondary_share

    # If no hue family clearly dominates, report unknown rather than inventing a colour.
    if primary_share < 0.32:
        return {
            "colour": "unknown",
            "secondary_colour": "unknown",
            "colour_confidence": 0.0,
            "colour_detail": (
                f"Ambiguous mixed/reflected colour; strongest family {primary} "
                f"accounts for only {primary_share:.0%} of chromatic body pixels"
            ),
        }

    if secondary_share < 0.20 or secondary_share < primary_share * 0.35:
        secondary = "unknown"

    sample_quality = min(1.0, chromatic_count / 500.0)
    confidence = 0.38 + 0.34 * primary_share + 0.16 * max(0.0, margin) + 0.08 * sample_quality
    if margin < 0.08:
        confidence = min(confidence, 0.62)
    if not has_mask:
        confidence = min(confidence, 0.58)
    confidence = float(np.clip(confidence, 0.42, 0.88))

    return {
        "colour": primary,
        "secondary_colour": secondary,
        "colour_confidence": round(confidence, 3),
        "colour_detail": (
            f"{'Masked' if has_mask else 'Unmasked fallback'} body hue estimate; "
            f"{pixel_count} usable pixels; {primary} share {primary_share:.0%}; "
            f"chromatic pixels {chromatic_count}"
        ),
    }

def segmentation_mask(result, index: int, frame_shape: tuple[int,int], box: tuple[int,int,int,int]) -> np.ndarray | None:
    """Return an instance mask resized to frame dimensions and cropped to bbox."""
    try:
        if result.masks is None or result.masks.data is None: return None
        data = result.masks.data[index].cpu().numpy()
        h,w = frame_shape
        full = cv2.resize(data.astype(np.float32),(w,h),interpolation=cv2.INTER_LINEAR)
        x1,y1,x2,y2 = box
        return (full[y1:y2,x1:x2] > .5).astype(np.uint8)*255
    except Exception:
        return None


@lru_cache(maxsize=1)
def _osnet_extractor():
    if os.getenv('REID_ENGINE','osnet').lower() != 'osnet':
        raise RuntimeError('Trained OSNet engine disabled by REID_ENGINE setting')
    from torchreid.utils import FeatureExtractor
    weights = os.getenv('REID_WEIGHTS', '').strip()
    if not weights or not os.path.isfile(weights):
        raise RuntimeError('Set REID_WEIGHTS to a local OSNet checkpoint fine-tuned for vehicle Re-ID (for example on VeRi-776/VehicleID).')
    device = os.getenv('REID_DEVICE','cuda' if _cuda_available() else 'cpu')
    return FeatureExtractor(model_name=os.getenv('REID_MODEL','osnet_x1_0'), model_path=weights, device=device)


def _cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def reid_engine_status():
    try:
        _osnet_extractor()
        return {"engine":"OSNet","trained":True,"available":True,"note":"OSNet checkpoint loaded; confirm it was trained/fine-tuned for vehicle Re-ID. Candidate matches still require human review."}
    except Exception as exc:
        return {"engine":"HSV+HOG fallback","trained":False,"available":False,"note":f"OSNet is not ready: {exc}. Install optional dependencies and configure/download weights; handcrafted fallback remains active."}


def appearance_descriptor(crop: np.ndarray) -> np.ndarray | None:
    if crop is None or crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16: return None
    try:
        extractor = _osnet_extractor()
        rgb = cv2.cvtColor(cv2.resize(crop,(256,128)),cv2.COLOR_BGR2RGB)
        feature = extractor([rgb])[0].detach().cpu().numpy().astype(np.float32).ravel()
        return feature/(np.linalg.norm(feature)+1e-8)
    except Exception:
        # Explicit fallback. API health identifies this as non-trained.
        roi,_ = _body_roi(crop)
        resized=cv2.resize(roi,(96,64),interpolation=cv2.INTER_AREA)
        hsv=cv2.cvtColor(resized,cv2.COLOR_BGR2HSV)
        hist=cv2.calcHist([hsv],[0,1,2],None,[16,4,3],[0,180,0,256,0,256]).flatten().astype(np.float32)
        hist/=np.linalg.norm(hist)+1e-8
        gray=cv2.cvtColor(resized,cv2.COLOR_BGR2GRAY).astype(np.float32)
        # OpenCV wheels without the objdetect module do not expose HOGDescriptor.
        # Keep the same 8x8-cell / 9-bin / 2x2-cell-block HOG layout using
        # Sobel gradients so the fallback remains available instead of raising 500.
        if hasattr(cv2, "HOGDescriptor"):
            hog=cv2.HOGDescriptor((96,64),(16,16),(8,8),(8,8),9).compute(gray.astype(np.uint8)).flatten().astype(np.float32)
        else:
            gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
            gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
            magnitude, angle=cv2.cartToPolar(gx,gy,angleInDegrees=True)
            angle=np.mod(angle,180.0)
            cell_hist=np.zeros((8,12,9),dtype=np.float32)
            bin_pos=angle*(9.0/180.0)
            lower=np.floor(bin_pos).astype(np.int32)%9
            upper=(lower+1)%9
            upper_weight=bin_pos-np.floor(bin_pos)
            yy,xx=np.indices(gray.shape)
            cell_y=yy//8
            cell_x=xx//8
            np.add.at(cell_hist,(cell_y,cell_x,lower),magnitude*(1.0-upper_weight))
            np.add.at(cell_hist,(cell_y,cell_x,upper),magnitude*upper_weight)
            blocks=[]
            for by in range(7):
                for bx in range(11):
                    block=cell_hist[by:by+2,bx:bx+2,:].reshape(-1)
                    block=block/(np.linalg.norm(block)+1e-6)
                    blocks.append(block)
            hog=np.concatenate(blocks).astype(np.float32)
        hog/=np.linalg.norm(hog)+1e-8
        vec=np.concatenate([hist*.65,hog*.75]).astype(np.float32)
        return vec/(np.linalg.norm(vec)+1e-8)


def cosine_similarity(a: bytes | np.ndarray, b: bytes | np.ndarray) -> float:
    va=np.frombuffer(a,dtype=np.float32) if isinstance(a,(bytes,bytearray)) else np.asarray(a,dtype=np.float32)
    vb=np.frombuffer(b,dtype=np.float32) if isinstance(b,(bytes,bytearray)) else np.asarray(b,dtype=np.float32)
    if va.size==0 or va.size!=vb.size:return 0.0
    denom=float(np.linalg.norm(va)*np.linalg.norm(vb))
    return float(np.clip(np.dot(va,vb)/denom,0,1)) if denom>1e-9 else 0.0
