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
    h, w = crop.shape[:2]
    x1, x2 = int(w * .10), max(int(w * .90), 1)
    y1, y2 = int(h * .12), max(int(h * .86), 1)
    roi = crop[y1:y2, x1:x2]
    roi_mask = mask[y1:y2, x1:x2] if mask is not None and mask.shape[:2] == crop.shape[:2] else None
    return roi, roi_mask


def colour_profile(crop: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Estimate broad vehicle paint colour while suppressing background and lighting noise."""
    unknown = {
        "colour": "unknown",
        "secondary_colour": "unknown",
        "colour_confidence": 0.0,
        "colour_detail": "Insufficient segmented vehicle pixels",
    }
    if crop is None or crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
        return unknown

    roi, roi_mask = _body_roi(crop, mask)
    if roi.size == 0:
        return unknown

    # Erode the instance mask slightly so pixels around the vehicle silhouette
    # (often road, grass, or neighbouring vehicles) do not dominate the paint estimate.
    if roi_mask is not None:
        binary = (roi_mask > 0).astype(np.uint8)
        eroded = cv2.erode(binary, np.ones((3, 3), np.uint8), iterations=1)
        if int(eroded.sum()) >= 35:
            roi_mask = eroded

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    hue, saturation, value = cv2.split(hsv)

    # Ignore near-black sensor noise and clipped highlights; use only pixels
    # inside the instance mask when segmentation is available.
    valid = (value >= 20) & (value <= 250)
    if roi_mask is not None:
        valid &= roi_mask > 0
    pixel_count = int(valid.sum())
    if pixel_count < 35:
        return unknown

    chromatic = valid & (saturation >= 45)
    chromatic_count = int(chromatic.sum())
    chromatic_ratio = chromatic_count / max(1, pixel_count)
    median_value = float(np.median(value[valid]))
    median_lightness = float(np.median(lab[:, :, 0][valid]))

    # Neutral paint classes are separated by robust medians, not single bright
    # or dark pixels. Metallic silver and grey remain one deliberately broad class.
    if chromatic_ratio < 0.20:
        lightness = lab[:, :, 0][valid].astype(np.float32)
        spread = float(np.percentile(lightness, 85) - np.percentile(lightness, 15))
        if median_value < 68 and median_lightness < 95:
            name = "black"
        elif median_value > 188 and median_lightness > 178:
            name = "white"
        else:
            name = "silver / gray"
        consistency = max(0.0, 1.0 - min(1.0, spread / 110.0))
        confidence = min(0.91, 0.58 + 0.20 * consistency + 0.10 * min(1.0, pixel_count / 500.0))
        return {
            "colour": name,
            "secondary_colour": "unknown",
            "colour_confidence": round(confidence, 3),
            "colour_detail": (
                f"Segmentation-filtered neutral paint; {pixel_count} body pixels; "
                f"median brightness {median_value:.0f}/255"
            ),
        }

    # Aggregate hue into full colour families. This is more stable than choosing
    # the single most populated hue bin, which can flip labels under reflections.
    h = hue[chromatic]
    s = saturation[chromatic].astype(np.float32)
    families = {
        "red": ((h < 10) | (h >= 170)),
        "orange": ((h >= 10) & (h < 22)),
        "yellow": ((h >= 22) & (h < 35)),
        "green": ((h >= 35) & (h < 85)),
        "blue": ((h >= 85) & (h < 130)),
        "purple": ((h >= 130) & (h < 170)),
    }
    # Saturation weighting reduces the influence of weakly coloured reflections.
    family_weights = {
        name: float(s[mask_for_family].sum())
        for name, mask_for_family in families.items()
    }
    total_weight = sum(family_weights.values())
    if total_weight <= 1e-6:
        return unknown

    ranked = sorted(family_weights.items(), key=lambda item: item[1], reverse=True)
    primary, primary_weight = ranked[0]
    primary_share = primary_weight / total_weight
    secondary, secondary_weight = ranked[1]
    secondary_share = secondary_weight / total_weight
    if secondary_share < 0.20 or secondary_weight < primary_weight * 0.30:
        secondary = "unknown"

    # Confidence rewards agreement across a whole hue family and adequate sample
    # size, while penalising mixed-colour/ambiguous crops.
    separation = max(0.0, primary_share - (secondary_weight / total_weight))
    sample_quality = min(1.0, chromatic_count / 250.0)
    confidence = 0.48 + 0.34 * primary_share + 0.12 * separation + 0.05 * sample_quality
    confidence = float(np.clip(confidence, 0.48, 0.93))

    return {
        "colour": primary,
        "secondary_colour": secondary,
        "colour_confidence": round(confidence, 3),
        "colour_detail": (
            f"Segmentation-filtered multi-family hue estimate; {pixel_count} body pixels; "
            f"{primary} share {primary_share:.0%}; chromatic pixels {chromatic_count}"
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
        gray=cv2.cvtColor(resized,cv2.COLOR_BGR2GRAY)
        hog=cv2.HOGDescriptor((96,64),(16,16),(8,8),(8,8),9).compute(gray).flatten().astype(np.float32)
        hog/=np.linalg.norm(hog)+1e-8
        vec=np.concatenate([hist*.65,hog*.75]).astype(np.float32)
        return vec/(np.linalg.norm(vec)+1e-8)


def cosine_similarity(a: bytes | np.ndarray, b: bytes | np.ndarray) -> float:
    va=np.frombuffer(a,dtype=np.float32) if isinstance(a,(bytes,bytearray)) else np.asarray(a,dtype=np.float32)
    vb=np.frombuffer(b,dtype=np.float32) if isinstance(b,(bytes,bytearray)) else np.asarray(b,dtype=np.float32)
    if va.size==0 or va.size!=vb.size:return 0.0
    denom=float(np.linalg.norm(va)*np.linalg.norm(vb))
    return float(np.clip(np.dot(va,vb)/denom,0,1)) if denom>1e-9 else 0.0
