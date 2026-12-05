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
    unknown = {"colour":"unknown", "secondary_colour":"unknown", "colour_confidence":0.0, "colour_detail":"Insufficient segmented vehicle pixels"}
    if crop is None or crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
        return unknown
    roi, roi_mask = _body_roi(crop, mask)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    H, S, V = cv2.split(hsv)
    valid = (V >= 25) & (V <= 250)
    if roi_mask is not None:
        valid &= roi_mask > 0
    if int(valid.sum()) < 35:
        return unknown
    chromatic = valid & (S >= 38)
    chrom_ratio = float(chromatic.sum() / max(1, valid.sum()))
    val_med = float(np.median(V[valid]))
    def hue_name(h):
        if h < 9 or h >= 171: return 'red'
        if h < 20: return 'orange'
        if h < 34: return 'yellow'
        if h < 86: return 'green'
        if h < 132: return 'blue'
        return 'purple'
    if chrom_ratio < .22:
        lvals = lab[:,:,0][valid].astype(np.float32)
        spread = float(np.percentile(lvals,85)-np.percentile(lvals,15))
        name = 'black' if val_med < 72 else ('white' if val_med > 185 else 'silver / gray')
        conf = min(.88, .57 + (.08 if spread < 65 else 0) + min(.15, abs(chrom_ratio-.1)))
        return {"colour":name,"secondary_colour":"unknown","colour_confidence":round(conf,3),"colour_detail":f"Segmentation-filtered neutral paint; {int(valid.sum())} body pixels; median brightness {val_med:.0f}/255"}
    hue = H[chromatic].astype(np.uint8)
    hist = cv2.calcHist([hue],[0],None,[180],[0,180]).ravel()
    smooth = cv2.GaussianBlur(hist.reshape(1,-1),(1,9),0).ravel()
    idx = int(np.argmax(smooth)); primary = hue_name(idx)
    total = float(smooth.sum()) or 1.0
    primary_share = float(smooth[idx]/total)
    suppressed = smooth.copy()
    for off in range(-13,14): suppressed[(idx+off)%180]=0
    second = int(np.argmax(suppressed)); second_share=float(suppressed[second]/total)
    secondary = hue_name(second) if second_share >= .20 else 'unknown'
    confidence = min(.90, .50 + .30*primary_share + .10*min(1,chrom_ratio))
    return {"colour":primary,"secondary_colour":secondary,"colour_confidence":round(confidence,3),"colour_detail":f"Segmentation-filtered paint estimate; {int(valid.sum())} body pixels; dominant hue bin {idx}; dominant share {primary_share:.0%}"}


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
