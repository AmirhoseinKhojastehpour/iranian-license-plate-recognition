#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# Plate type (structure + color) + post-processing helpers
# ============================================================

@dataclass
class PlateTypeResult:
    plate_type: str                 # normal | diplomat | police | gov | temporary | unknown | army
    confidence: float               # 0..1
    force_mid: str | None = None    # e.g. "D", "پ", "الف"
    debug: Dict[str, Any] | None = None


DIGITS = set("0123456789۰۱۲۳۴۵۶۷۸۹")
DIGIT_TO_ASCII = {
    "۰":"0","۱":"1","۲":"2","۳":"3","۴":"4","۵":"5","۶":"6","۷":"7","۸":"8","۹":"9",
}
def normalize_digits(s: str) -> str:
    return "".join(DIGIT_TO_ASCII.get(ch, ch) for ch in str(s))


# --- Display / canonical mapping (Persian -> Latin)
FA_TOKEN_TO_LAT: Dict[str, str] = {
    # Persian letters (per your finglish list)
    "الف": "a",
    "آ": "a",
    "ا": "a",
    "ب": "b",
    "پ": "p",
    "ت": "t",
    "ث": "se",
    "ج": "j",
    "چ": "ch",
    "ح": "he",
    "خ": "kh",
    "د": "d",
    "ذ": "zal",
    "ر": "r",
    "ز": "ze",
    "ژ": "zhe",
    "س": "sin",
    "ش": "shin",
    "ص": "sad",
    "ض": "zad",
    "ط": "ta",
    "ظ": "za",
    "ع": "ein",
    "غ": "ghein",
    "ف": "f",
    "ق": "ghaf",
    "ک": "kaf",
    "گ": "gaf",
    "ل": "lam",
    "م": "m",
    "ن": "n",
    "و": "v",
    "ه": "h",
    "ی": "ye",
    # Latin letters that may be forced/inserted
    "D": "D",
    "S": "S",
    # combined / debug tokens
    "پ/ث": "p",
}

# Normalize Arabic variants (ك/ي) to Persian (ک/ی) if they appear in model labels
TOKEN_NORMALIZE: Dict[str, str] = {
    "ك": "ک",
    "ي": "ی",
    "ة": "ه",
}

def token_to_latin(t: str) -> str:
    if not t:
        return ""
    if t == "|":
        return "|"
    if is_digit_token(t):
        return normalize_digits(t)
    t2 = TOKEN_NORMALIZE.get(t, t)
    return FA_TOKEN_TO_LAT.get(t2, t2)

def tokens_to_latin(tokens: List[str]) -> str:
    return "".join(token_to_latin(t) for t in tokens)

def parse_alias_list(items: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for it in items:
        if "=" not in it:
            continue
        k, v = it.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k:
            out[k] = v
    return out

def apply_token_aliases(dets: List[Dict[str, Any]], alias_map: Dict[str, str]) -> List[Dict[str, Any]]:
    if not alias_map:
        # still normalize Arabic variants
        for d in dets:
            d["name"] = TOKEN_NORMALIZE.get(d["name"], d["name"])
        return dets
    for d in dets:
        name = TOKEN_NORMALIZE.get(d["name"], d["name"])
        d["name"] = alias_map.get(name, name)
    return dets


def is_digit_token(t: str) -> bool:
    return (t in DIGITS) or (len(t) == 1 and t.isdigit())


def is_persian_letter_token(t: str) -> bool:
    """
    Detect Arabic/Persian script letters. Your char model outputs single tokens.
    This is used to avoid forcing 'D' on normal plates that already have a Persian middle letter (ل، د، ...).
    """
    if not t:
        return False
    # common special tokens we DON'T want to treat as Persian letter
    if t in DIGITS:
        return False
    # Latin D
    if t.upper() == "D":
        return False
    # Check Unicode range for Arabic script
    ch = t[0]
    o = ord(ch)
    return (0x0600 <= o <= 0x06FF) or (0x0750 <= o <= 0x077F) or (0x08A0 <= o <= 0x08FF)


def _crop_inset(bgr: np.ndarray, inset: float = 0.04) -> np.ndarray:
    """Remove border pixels so bbox padding / car paint bleed hurts less."""
    h, w = bgr.shape[:2]
    dx = int(w * inset)
    dy = int(h * inset)
    if w - 2 * dx <= 10 or h - 2 * dy <= 10:
        return bgr
    return bgr[dy:h - dy, dx:w - dx]


def has_right_horizontal_separator(bgr: np.ndarray) -> bool:
    h, w = bgr.shape[:2]
    if w < 80 or h < 35:
        return False

    x0 = int(w * 0.78)
    roi = bgr[:, x0:w]
    rh, rw = roi.shape[:2]
    if rw < 25:
        return False

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 60, 150)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=40,
        minLineLength=max(12, int(rw * 0.60)),
        maxLineGap=6,
    )
    if lines is None:
        return False

    for (x1, y1, x2, y2) in lines[:, 0]:
        if abs(y1 - y2) <= 2:
            y = (y1 + y2) / 2.0
            if rh * 0.25 < y < rh * 0.85:
                return True
    return False


def classify_by_color_hsv(bgr: np.ndarray) -> PlateTypeResult:
    """
    Color-based plate-type classifier with a 'true color' gate (LAB chroma).
    Rules (per your request):
      - BLUE => diplomat/service => force_mid="D"
      - GREEN => police/army-like => force_mid="پ"   (you want all greens => پ)
      - RED => gov => force_mid="الف"
      - else => normal/unknown

    Important fix:
      - Prevent normal white plates under blue-ish lighting from being classified as "blue"
        by requiring enough truly-colored pixels (LAB chroma gate).
    """
    bgr = _crop_inset(bgr, inset=0.04)

    h, w = bgr.shape[:2]
    if w < 40 or h < 20:
        return PlateTypeResult("unknown", 0.2, None, {"note": "tiny_crop"})

    # Ignore left flag strip + right province strip for color decision (reduces false positives)
    xL = int(w * 0.18)
    xR = int(w * 0.93)
    if xR - xL > 20:
        roi = bgr[:, xL:xR]
    else:
        roi = bgr

    # Downscale for stability
    rh, rw = roi.shape[:2]
    if rw > 420:
        scale = 420 / rw
        roi = cv2.resize(roi, (420, int(rh * scale)), interpolation=cv2.INTER_AREA)

    # ---- LAB chroma gate (true color vs color-cast)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    A = lab[:, :, 1].astype(np.float32)
    B = lab[:, :, 2].astype(np.float32)
    chroma = np.sqrt((A - 128.0) ** 2 + (B - 128.0) ** 2)

    # Slightly less strict than v4 (so blue plates don't get missed)
    CHROMA_THR = 30.0
    COLORFUL_FRAC_THR = 0.06

    colorful = chroma > CHROMA_THR
    colorful_frac = float(np.count_nonzero(colorful)) / float(colorful.size + 1e-6)

    # If not enough truly-colored pixels, do NOT trust hue -> default normal
    if colorful_frac < COLORFUL_FRAC_THR:
        base_conf = 0.60
        return PlateTypeResult("normal", base_conf, None, {"colorful_frac": colorful_frac, "note": "low_colorful_frac->normal"})

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Ignore dark pixels (letters/shadows)
    base_valid = (V > 55)
    valid = base_valid & colorful

    denom = float(np.count_nonzero(valid)) + 1e-6

    # OpenCV Hue 0..179
    blue = (H >= 90) & (H <= 130) & (S > 55) & base_valid
    green = (H >= 35) & (H <= 85) & (S > 55) & base_valid
    yellow = (H >= 15) & (H <= 40) & (S > 65) & (V > 70)
    red1 = (H >= 0) & (H <= 10) & (S > 55) & base_valid
    red2 = (H >= 170) & (H <= 179) & (S > 55) & base_valid
    red = red1 | red2

    # khaki / light-brown (army plates often look like beige/khaki)
    brown = (H >= 5) & (H <= 25) & (S > 25) & (S < 160) & (V > 40) & (V < 210)

    ratios = {
        "blue": float(np.count_nonzero(blue & valid)) / denom,
        "green": float(np.count_nonzero(green & valid)) / denom,
        "red": float(np.count_nonzero(red & valid)) / denom,
        "yellow": float(np.count_nonzero(yellow & valid)) / denom,
        "brown": float(np.count_nonzero(brown & valid)) / denom,
        "colorful_frac": colorful_frac,
    }

    scores = {k: ratios[k] for k in ["blue", "green", "red", "yellow", "brown"]}
    top = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    (c1, r1) = top[0]
    (c2, r2) = top[1] if len(top) > 1 else ("", 0.0)

    # Dominance confidence
    conf = float(np.clip((r1 - r2) / (r1 + 1e-6), 0.0, 1.0))
    conf *= float(np.clip(colorful_frac / 0.16, 0.0, 1.0))

    # if no strong hue mass -> maybe "brown/khaki" army (some plates are low-sat)
    if r1 < 0.22:
        if ratios.get("brown", 0.0) > 0.18 and ratios.get("brown", 0.0) >= ratios.get("yellow", 0.0):
            return PlateTypeResult("army", max(conf, 0.55), force_mid="ش", debug={"ratios": ratios, "top": top, "note": "brown_fallback"})
        return PlateTypeResult("unknown", max(conf, 0.35), None, {"ratios": ratios, "top": top})

    if c1 == "blue":
        return PlateTypeResult("diplomat", max(conf, 0.70), force_mid="D", debug={"ratios": ratios, "top": top})

    if c1 == "green":
        return PlateTypeResult("police", max(conf, 0.65), force_mid="پ", debug={"ratios": ratios, "top": top})

    if c1 == "yellow":
        return PlateTypeResult("taxi", max(conf, 0.60), force_mid=None, debug={"ratios": ratios, "top": top})

    if c1 == "red":
        return PlateTypeResult("gov", max(conf, 0.65), force_mid="الف", debug={"ratios": ratios, "top": top})

    if c1 == "brown":
        return PlateTypeResult("army", max(conf, 0.65), force_mid="ش", debug={"ratios": ratios, "top": top})

    return PlateTypeResult("unknown", max(conf, 0.35), None, {"ratios": ratios, "top": top})


def classify_plate_type_from_crop_rgb(plate_rgb: np.ndarray) -> PlateTypeResult:
    bgr = cv2.cvtColor(plate_rgb, cv2.COLOR_RGB2BGR)
    if has_right_horizontal_separator(bgr):
        return PlateTypeResult("temporary", 0.90, None, {"reason": "right_separator"})
    return classify_by_color_hsv(bgr)


# ============================================================
# Existing utils (plate detection + char detection)
# ============================================================

def ensure_yolov5_repo(repo_dir: Path, ref: str | None = None) -> None:
    """Clone Ultralytics YOLOv5 repo if repo_dir doesn't exist."""
    if (repo_dir / "hubconf.py").is_file():
        return

    if repo_dir.exists():
        subprocess.run(["rm", "-rf", str(repo_dir)], check=False)

    cmd = ["git", "clone", "--depth", "1", "https://github.com/ultralytics/yolov5.git", str(repo_dir)]
    subprocess.run(cmd, check=True)

    if ref:
        subprocess.run(["git", "checkout", ref], cwd=str(repo_dir), check=True)

    if not (repo_dir / "hubconf.py").is_file():
        raise FileNotFoundError(f"hubconf.py not found in {repo_dir}. Clone failed?")


def read_image_rgb(path: Path) -> np.ndarray:
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def show_rgb(rgb: np.ndarray, title: str | None = None) -> None:
    plt.figure(figsize=(10, 6))
    plt.imshow(rgb)
    if title:
        plt.title(title)
    plt.axis("off")
    plt.show()


def extract_plate_crop_from_ultralytics(
    img_rgb: np.ndarray,
    ul_result,  # ultralytics.engine.results.Results
    pad_ratio: float = 0.08,
    pick_idx: int = 0,
    min_conf: float = 0.25,
) -> Tuple[np.ndarray, Tuple[int, int, int, int], float]:
    boxes = getattr(ul_result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        raise RuntimeError("No plate detected (ultralytics returned 0 boxes).")

    xyxy = boxes.xyxy.detach().cpu().numpy()  # (N,4)
    confs = boxes.conf.detach().cpu().numpy()  # (N,)

    keep = confs >= float(min_conf)
    xyxy = xyxy[keep]
    confs = confs[keep]
    if len(confs) == 0:
        raise RuntimeError(f"No plate box passed min_conf={min_conf}.")

    order = np.argsort(-confs)
    xyxy = xyxy[order]
    confs = confs[order]

    if pick_idx < 0 or pick_idx >= len(confs):
        raise RuntimeError(f"--plate-idx={pick_idx} is out of range. Found {len(confs)} boxes.")

    x1, y1, x2, y2 = xyxy[pick_idx]
    conf = float(confs[pick_idx])

    h, w = img_rgb.shape[:2]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    padx = pad_ratio * bw
    pady = pad_ratio * bh

    x1p = int(max(0, np.floor(x1 - padx)))
    y1p = int(max(0, np.floor(y1 - pady)))
    x2p = int(min(w - 1, np.ceil(x2 + padx)))
    y2p = int(min(h - 1, np.ceil(y2 + pady)))

    if x2p <= x1p or y2p <= y1p:
        raise RuntimeError("Invalid crop coordinates computed from bbox.")

    crop = img_rgb[y1p:y2p, x1p:x2p].copy()
    return crop, (x1p, y1p, x2p, y2p), conf


def yolov5_results_to_sorted_char_dets(results, conf_thres: float) -> List[Dict[str, Any]]:
    """
    Extract detections sorted by xmin (left-to-right).
    Return list of dicts with name/conf/xyxy/center.
    """
    det = results.xyxy[0]
    if det is None or len(det) == 0:
        return []

    det = det.detach().cpu().numpy()  # x1,y1,x2,y2,conf,cls
    names = getattr(results, "names", None)

    def cls_to_name(cls_id: int) -> str:
        if names is None:
            return str(cls_id)
        if isinstance(names, dict):
            return str(names.get(cls_id, cls_id))
        if isinstance(names, (list, tuple)):
            return str(names[cls_id]) if 0 <= cls_id < len(names) else str(cls_id)
        return str(cls_id)

    det = det[det[:, 4] >= float(conf_thres)]
    if len(det) == 0:
        return []

    det = det[det[:, 0].argsort()]  # sort by xmin

    out: List[Dict[str, Any]] = []
    for x1, y1, x2, y2, conf, cls_id in det:
        name = cls_to_name(int(cls_id))
        out.append({
            "name": name,
            "conf": float(conf),
            "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
            "xc": float((x1 + x2) / 2.0),
            "yc": float((y1 + y2) / 2.0),
        })
    return out


# ============================================================
# Post-processing logic (fix D / پ / الف + include right code)
# ============================================================

def type_split_ratio(plate_type: str) -> float:
    """
    Per-type horizontal split between MAIN area and the right strip.

    Why it matters:
      - Some gov (red/الف) plates have an extra digit close to the province strip.
        Using a larger MAIN region prevents that digit from being dropped into the right strip.
    """
    if plate_type == "gov":
        return 0.86
    return 0.78


def split_main_right_dets(
    dets: List[Dict[str, Any]],
    w: int,
    plate_type: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split detections into:
      - main area (left ~78% .. 86% based on type)
      - right strip (province code area; usually 2 digits)
    """
    x_split = w * type_split_ratio(plate_type)
    main = [d for d in dets if d["xc"] <= x_split]
    right = [d for d in dets if d["xc"] > x_split]
    main = sorted(main, key=lambda d: d["xc"])
    right = sorted(right, key=lambda d: d["xc"])
    return main, right


def extract_right_code(right_dets: List[Dict[str, Any]]) -> str:
    """
    Province code is typically 2 digits on the right strip.
    We keep only digit tokens. If >2 digits, keep the last 2 (most common).
    """
    digits = [d["name"] for d in right_dets if is_digit_token(d["name"])]
    if len(digits) >= 2:
        return "".join(digits[-2:])
    if len(digits) == 1:
        return digits[0]
    return ""


def merge_dets_by_x(
    dets: List[Dict[str, Any]],
    extra: List[Dict[str, Any]],
    min_dx: float = 7.0,
) -> List[Dict[str, Any]]:
    """
    Merge extra detections into dets based on x-center proximity.
    If an extra det lands very close to an existing det, keep the higher confidence one.
    """
    out = list(dets)
    for e in extra:
        best_i = None
        best_dx = 1e9
        for i, d in enumerate(out):
            dx = abs(float(d["xc"]) - float(e["xc"]))
            if dx < best_dx:
                best_dx = dx
                best_i = i
        if best_i is not None and best_dx <= min_dx:
            if float(e["conf"]) > float(out[best_i]["conf"]):
                out[best_i] = e
        else:
            out.append(e)
    return sorted(out, key=lambda d: d["xc"])


def add_missing_gov_digit(
    model_char,
    plate_rgb: np.ndarray,
    dets: List[Dict[str, Any]],
    base_conf_thres: float,
) -> List[Dict[str, Any]]:
    """
    Gov (red/الف) plates: a digit immediately to the right of 'الف' is often missed.
    We run a focused second-pass detection on a narrow ROI right of the letter slot and merge digits back.

    This is a heuristic; it only tries when the main-area digit count looks too low.
    """
    if plate_rgb is None or len(dets) == 0:
        return dets

    h, w = plate_rgb.shape[:2]
    dets_sorted = sorted(dets, key=lambda d: d["xc"])

    main, right = split_main_right_dets(dets_sorted, w, "gov")
    main_names = [d["name"] for d in main]
    digit_cnt = sum(1 for t in main_names if is_digit_token(t))

    # private-like Iranian pattern has typically >=5 digits in main area (2 + 3)
    if digit_cnt >= 5:
        return dets

    # find a letter box near the center (prefer non-digit)
    letter_boxes = [d for d in main if not is_digit_token(d["name"])]
    if letter_boxes:
        lb = min(letter_boxes, key=lambda d: abs(float(d["xc"]) - (w * 0.45)))
        x_letter_right = float(lb["x2"])
    else:
        # fallback: assume letter area around 40-50% width
        x_letter_right = w * 0.50

    # ROI: right after letter up to near the province strip boundary
    x0 = int(max(0, x_letter_right + 0.01 * w))
    x1 = int(min(w, x_letter_right + 0.30 * w))
    # keep within the MAIN region for gov split, so we don't mess with the province code
    x1 = int(min(x1, w * type_split_ratio("gov")))

    if x1 - x0 < 22:
        return dets

    roi = plate_rgb[:, x0:x1].copy()

    # second pass with a slightly larger size and lower threshold
    conf2 = max(0.18, float(base_conf_thres) * 0.60)
    try:
        y5_roi = model_char(roi, size=640)
        roi_dets = yolov5_results_to_sorted_char_dets(y5_roi, conf_thres=conf2)
    except Exception:
        return dets

    # keep only digits from ROI and shift coords back
    extra: List[Dict[str, Any]] = []
    for d in roi_dets:
        if not is_digit_token(d["name"]):
            continue
        dd = dict(d)
        dd["x1"] = float(dd["x1"]) + x0
        dd["x2"] = float(dd["x2"]) + x0
        dd["xc"] = float(dd["xc"]) + x0
        extra.append(dd)

    if not extra:
        return dets

    merged = merge_dets_by_x(dets_sorted, extra, min_dx=7.0)
    return merged


def guess_type_from_chars(
    base_type: PlateTypeResult,
    main_dets: List[Dict[str, Any]],
    right_code: str,
) -> PlateTypeResult:
    if not main_dets:
        return base_type

    names = [d["name"] for d in main_dets]
    has_persian = any(is_persian_letter_token(t) for t in names)

    # If we already have a Persian letter, don't allow diplomat forcing D
    if has_persian and base_type.plate_type == "diplomat":
        return PlateTypeResult("normal", 0.75, None, {"override": "has_persian_letter->normal"})

    # Digits-only heuristic (for diplomat recall)
    digits_only = all(is_digit_token(t) for t in names)

    if digits_only and base_type.plate_type in {"normal", "unknown"}:
        # Normal Iranian plates SHOULD have a Persian letter.
        # But to reduce false positives, require: right_code is NOT a clean 2-digit province code.
        if len(names) >= 6 and len(right_code) != 2:
            return PlateTypeResult("diplomat", 0.72, "D", {"override": "digits_only_no_2digit_rightcode->diplomat"})

    return base_type


def postprocess_text(
    dets: List[Dict[str, Any]],
    plate_rgb: np.ndarray,
    plate_type: PlateTypeResult,
) -> Tuple[str, Dict[str, Any]]:
    """
    Outputs a FINAL string for GUI, including right code if present.

    Fix special letters that your OCR model doesn't read correctly:
      - diplomat => force mid 'D' (only if confident OR digits-only override)
      - police   => force mid 'پ'
      - gov      => force mid 'الف'

    Temporary layout:
      - if plate_type == temporary => read 2 chars from left + 3 chars from right (within MAIN area)
    """
    h, w = plate_rgb.shape[:2]
    dets_sorted = sorted(dets, key=lambda d: d["xc"])

    # 1) initial split using base plate_type
    main, right = split_main_right_dets(dets_sorted, w, plate_type.plate_type)
    right_code = extract_right_code(right)

    raw_main = "".join([d["name"] for d in main])
    raw_all = "".join([d["name"] for d in dets_sorted])

    # 2) type override based on chars pattern (improves diplomat recall and reduces false D)
    plate_type2 = guess_type_from_chars(plate_type, main, right_code)

    # 3) re-split if type changed OR for gov (its split differs)
    if plate_type2.plate_type != plate_type.plate_type or plate_type2.plate_type == "gov":
        main, right = split_main_right_dets(dets_sorted, w, plate_type2.plate_type)
        right_code = extract_right_code(right)
        raw_main = "".join([d["name"] for d in main])

    dbg: Dict[str, Any] = {
        "raw_all": raw_all,
        "raw_main": raw_main,
        "right_code": right_code,
        "type": plate_type2.plate_type,
        "type_conf": plate_type2.confidence,
    }
    if plate_type2.debug:
        dbg["type_debug"] = plate_type2.debug

    if plate_type2.plate_type == "temporary":
        # 2 left + 3 right INSIDE MAIN area (ignore right strip)
        split_x = (w * type_split_ratio(plate_type2.plate_type)) * 0.45
        left = [d for d in main if d["xc"] < split_x]
        rightm = [d for d in main if d["xc"] >= split_x]
        left = sorted(left, key=lambda d: d["xc"])
        rightm = sorted(rightm, key=lambda d: d["xc"])

        left2 = [d["name"] for d in left[:2]]
        right3 = [d["name"] for d in rightm[:3]]

        final_main = "".join(left2 + right3) if (len(left2) + len(right3) >= 4) else raw_main
        final = f"{final_main}|{right_code}" if right_code else final_main
        dbg.update({"tmp_left2": left2, "tmp_right3": right3, "final_main": final_main, "final": final})
        final_tokens = left2 + right3
        final_tokens_with_sep = final_tokens + (["|"] + list(right_code) if right_code else [])
        dbg["final_tokens"] = final_tokens_with_sep
        dbg["final_lat"] = tokens_to_latin(final_tokens_with_sep)
        dbg["final_compact_lat"] = dbg["final_lat"].replace("|", "")

        return final, dbg

    # Non-temporary: fix middle letter if needed
    if not main:
        dbg.update({"final_main": "", "final": ""})
        return "", dbg

    names = [d["name"] for d in main]

    # letter slot: first non-digit, else index 2
    letter_idx = None
    for i, t in enumerate(names):
        if not is_digit_token(t):
            letter_idx = i
            break
    if letter_idx is None:
        letter_idx = 2 if len(names) >= 3 else max(0, len(names) // 2)

    # Apply forcing with per-type thresholds
    # - police/gov: you want "always", but still keep a small guard
    # - diplomat: apply if confident OR override rule already set it
    if plate_type2.plate_type in {"police", "gov", "army"}:
        if plate_type2.force_mid and plate_type2.confidence >= 0.55:
            names[letter_idx] = plate_type2.force_mid
            if plate_type2.plate_type == "army":
                # common confusion in your model: ش (army) -> ص
                # we force "ش" for army anyway; this just documents the intent.
                pass

    elif plate_type2.plate_type == "diplomat":
        # If we have a Persian letter, don't force D (safety)
        if any(is_persian_letter_token(t) for t in names):
            pass
        else:
            # If letters are missing (digits-only), ensure we INSERT D at index 2 instead of "replace"
            if all(is_digit_token(t) for t in names):
                insert_at = 2 if len(names) >= 2 else 1
                names = names[:insert_at] + ["D"] + names[insert_at:]
                dbg["diplomat_insert"] = True
            else:
                if plate_type2.force_mid and plate_type2.confidence >= 0.65:
                    names[letter_idx] = plate_type2.force_mid
            if plate_type2.plate_type == "army":
                # common confusion in your model: ش (army) -> ص
                # we force "ش" for army anyway; this just documents the intent.
                pass

    # normal/unknown: don't force

    final_main = "".join(names)
    final = f"{final_main}|{right_code}" if right_code else final_main

    dbg.update({"letter_idx": letter_idx, "final_main": final_main, "final": final})
    final_tokens = names
    final_tokens_with_sep = final_tokens + (["|"] + list(right_code) if right_code else [])
    dbg["final_tokens"] = final_tokens_with_sep
    dbg["final_lat"] = tokens_to_latin(final_tokens_with_sep)
    dbg["final_compact_lat"] = dbg["final_lat"].replace("|", "")

    return final, dbg



# ============================================================
# Programmatic API for GUI (cached models + per-image run_dir)
# ============================================================

from functools import lru_cache
from datetime import datetime


class PlatePipeline:
    """
    Reusable pipeline instance that loads models ONCE.
    Use for GUI/batch processing to avoid repeated heavy initialization.
    """
    def __init__(self, best_path: Path, chars_path: Path, yolov5_dir: Path, device: str = "cpu"):
        self.best_path = Path(best_path).resolve()
        self.chars_path = Path(chars_path).resolve()
        self.yolov5_dir = Path(yolov5_dir).resolve()
        self.device = str(device)

        if not self.best_path.is_file():
            raise FileNotFoundError(f"Missing plate detector weights: {self.best_path}")
        if not self.chars_path.is_file():
            raise FileNotFoundError(f"Missing char detector weights: {self.chars_path}")

        # Load once
        self.model_plate = YOLO(str(self.best_path))
        ensure_yolov5_repo(self.yolov5_dir)
        self.model_char = torch.hub.load(
            str(self.yolov5_dir),
            "custom",
            path=str(self.chars_path),
            source="local",
            force_reload=False,
        ).eval()

    def process(
        self,
        image_path: Path,
        char_conf: float = 0.35,
        save: bool = True,
        runs_dir: Path = Path("runs_local"),
        plate_pad: float = 0.08,
        plate_idx: int = 0,
        plate_min_conf: float = 0.25,
        no_show: bool = True,
        alias: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Process a single image and return a dict suitable for GUI usage.
        Saves annotated outputs into a unique run_dir when save=True.
        """
        image_path = Path(image_path).resolve()
        runs_dir = Path(runs_dir).resolve()
        runs_dir.mkdir(parents=True, exist_ok=True)

        img_rgb = read_image_rgb(image_path)

        ul_results = self.model_plate.predict(source=img_rgb, verbose=False, device=self.device)
        ul0 = ul_results[0]

        plotted_bgr = ul0.plot()
        plotted_rgb = cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)

        plate_rgb, (x1, y1, x2, y2), plate_conf = extract_plate_crop_from_ultralytics(
            img_rgb,
            ul0,
            pad_ratio=float(plate_pad),
            pick_idx=int(plate_idx),
            min_conf=float(plate_min_conf),
        )

        plate_type0 = classify_plate_type_from_crop_rgb(plate_rgb)

        # Char detection
        y5_results = self.model_char(plate_rgb, size=960)
        dets = yolov5_results_to_sorted_char_dets(y5_results, conf_thres=float(char_conf))

        # Apply user-defined token aliases (optional)
        if alias:
            for d in dets:
                d["name"] = alias.get(d["name"], d["name"])

        final_fa, pp = postprocess_text(dets, plate_rgb, plate_type0)

        plate_type = str(pp.get("type", plate_type0.plate_type))
        type_conf = float(pp.get("type_conf", plate_type0.confidence))

        final_lat = str(pp.get("final_lat", tokens_to_latin(pp.get("final_tokens", []))))
        final_compact_lat = str(pp.get("final_compact_lat", final_lat.replace("|", "")))

        # Prepare run dir
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        run_dir = runs_dir / f"{image_path.stem}_{ts}"
        if save:
            run_dir.mkdir(parents=True, exist_ok=True)

        # Save annotated outputs
        plate_detection_path = None
        plate_crop_path = None
        char_detection_path = None

        if save:
            plate_detection_path = str((run_dir / "plate_detection.jpg").resolve())
            plate_crop_path = str((run_dir / "plate_crop.jpg").resolve())
            char_detection_path = str((run_dir / "char_detection.jpg").resolve())

            save_rgb(Path(plate_detection_path), plotted_rgb)
            save_rgb(Path(plate_crop_path), plate_rgb)

            annotated_bgr = y5_results.render()[0]
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            save_rgb(Path(char_detection_path), annotated_rgb)

            result_payload = {
                "image_path": str(image_path),
                "plate_type": plate_type,
                "type_conf": type_conf,
                "final_lat": final_lat,
                "final_compact_lat": final_compact_lat,
                "final_fa": final_fa,
                "plate_bbox": [int(x1), int(y1), int(x2), int(y2)],
                "plate_conf": float(plate_conf),
            }
            (run_dir / "result.json").write_text(json.dumps(result_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "image_path": str(image_path),
            "run_dir": str(run_dir),
            "plate_type": plate_type,
            "type_conf": type_conf,
            "final_lat": final_lat,
            "final_compact_lat": final_compact_lat,
            "plate_detection_path": plate_detection_path,
            "plate_crop_path": plate_crop_path,
            "char_detection_path": char_detection_path,
        }


@lru_cache(maxsize=4)
def get_pipeline(best_path: str, chars_path: str, yolov5_dir: str, device: str = "cpu") -> PlatePipeline:
    return PlatePipeline(Path(best_path), Path(chars_path), Path(yolov5_dir), device=device)


def process_image(
    image_path: Path,
    best_path: Path,
    chars_path: Path,
    yolov5_dir: Path,
    device: str = "cpu",
    char_conf: float = 0.35,
    save: bool = True,
    runs_dir: Path = Path("runs_local"),
    plate_pad: float = 0.08,
    plate_idx: int = 0,
    plate_min_conf: float = 0.25,
    no_show: bool = True,
    alias: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    GUI-friendly wrapper with cached models.
    Signature kept compatible with the GUI.
    """
    pipe = get_pipeline(str(Path(best_path).resolve()), str(Path(chars_path).resolve()), str(Path(yolov5_dir).resolve()), device=device)
    return pipe.process(
        image_path=image_path,
        char_conf=char_conf,
        save=save,
        runs_dir=runs_dir,
        plate_pad=plate_pad,
        plate_idx=plate_idx,
        plate_min_conf=plate_min_conf,
        no_show=no_show,
        alias=alias,
    )


# ============================================================
# Main
# ============================================================

def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--best", type=str, default="best.pt", help="Plate detector (Ultralytics YOLO) path.")
    ap.add_argument("--image", type=str, default="car2.jpg", help="Full car image path.")
    ap.add_argument("--chars", type=str, default="CharsYolo.pt", help="YOLOv5 char model path.")
    ap.add_argument("--yolov5-dir", type=str, default="yolov5", help="Local yolov5 repo folder.")
    ap.add_argument("--device", type=str, default="cpu", help="cpu | mps | cuda (if available).")
    ap.add_argument("--conf", type=float, default=0.35, help="Char detection confidence threshold (YOLOv5).")
    ap.add_argument("--save", action="store_true", help="Save outputs into ./runs_local/")
    ap.add_argument("--no-show", action="store_true", help="Don't open matplotlib windows.")

    # NEW: output helpers for GUI/debug
    ap.add_argument("--display", type=str, default="compact", choices=["compact", "lat", "fa", "both"],
                    help="Output text mode: compact=latin without separators (default), lat=latin with separators, fa=persian, both=fa+latin.")
    ap.add_argument("--verbose", action="store_true", help="Print debug details (detections, type, raw strings).")
    ap.add_argument("--json", action="store_true",
                    help="Print a single-line JSON payload (good for GUI integration).")
    ap.add_argument("--alias", action="append", default=[],
                    help="Token alias for fixing persistent mislabels. Example: --alias ص=د  (repeatable).")

    ap.add_argument("--plate-image", type=str, default=None, help="Optional manual plate crop. If not provided => auto crop.")
    ap.add_argument("--plate-pad", type=float, default=0.08, help="Padding ratio for plate crop bbox.")
    ap.add_argument("--plate-idx", type=int, default=0, help="Which plate box to pick (sorted by confidence desc).")
    ap.add_argument("--plate-min-conf", type=float, default=0.25, help="Min confidence for plate box selection.")

    args = ap.parse_args()

    project_dir = Path.cwd()
    best_path = (project_dir / args.best).resolve()
    image_path = (project_dir / args.image).resolve()
    chars_path = (project_dir / args.chars).resolve()
    yolov5_dir = (project_dir / args.yolov5_dir).resolve()

    for p in [best_path, image_path, chars_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")

    # 1) Plate detection (Ultralytics)
    model_yolo = YOLO(str(best_path))
    img_rgb = read_image_rgb(image_path)

    results = model_yolo.predict(source=img_rgb, verbose=True, device=args.device)
    ul0 = results[0]

    plotted = ul0.plot()  # BGR
    plotted_rgb = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)

    out_dir = project_dir / "runs_local"
    if args.save:
        save_rgb(out_dir / "plate_detection.jpg", plotted_rgb)

    if not args.no_show:
        show_rgb(plotted_rgb, title="Plate detection (Ultralytics)")

    # 2) Get plate crop
    if args.plate_image:
        plate_image_path = (project_dir / args.plate_image).resolve()
        if not plate_image_path.is_file():
            raise FileNotFoundError(f"--plate-image not found: {plate_image_path}")
        plate_rgb = read_image_rgb(plate_image_path)
        plate_conf = None
        crop_info = None
    else:
        plate_rgb, (x1, y1, x2, y2), plate_conf = extract_plate_crop_from_ultralytics(
            img_rgb,
            ul0,
            pad_ratio=float(args.plate_pad),
            pick_idx=int(args.plate_idx),
            min_conf=float(args.plate_min_conf),
        )
        crop_info = (x1, y1, x2, y2, plate_conf)

        if args.save:
            save_rgb(out_dir / "plate_crop.jpg", plate_rgb)

        if not args.no_show:
            title = f"Plate crop (auto) conf={plate_conf:.2f} bbox=({x1},{y1})-({x2},{y2})"
            show_rgb(plate_rgb, title=title)

    # 3) Plate type classification (structure + color)
    plate_type = classify_plate_type_from_crop_rgb(plate_rgb)
    if args.verbose:
        print(f"\nPlate type: {plate_type.plate_type}  (conf={plate_type.confidence:.2f})")
        if plate_type.debug:
            print("Type debug:", plate_type.debug)

    # 4) Char detection (YOLOv5 via torch.hub local)
    ensure_yolov5_repo(yolov5_dir)

    model_char = torch.hub.load(
        str(yolov5_dir),
        "custom",
        path=str(chars_path),
        source="local",
        force_reload=False,
    ).eval()

    y5_results = model_char(plate_rgb, size=640)

    dets = yolov5_results_to_sorted_char_dets(y5_results, conf_thres=float(args.conf))
    alias_map = parse_alias_list(list(args.alias))
    dets = apply_token_aliases(dets, alias_map)

    # Gov plates (red/الف): try to recover the digit right of 'الف' with a focused second pass
    if plate_type.plate_type == "gov":
        dets = add_missing_gov_digit(model_char, plate_rgb, dets, float(args.conf))

    fixed_text, pp_debug = postprocess_text(dets, plate_rgb, plate_type)

    final_fa = fixed_text
    final_lat = pp_debug.get("final_lat", "")
    final_compact = pp_debug.get("final_compact_lat", "")
    if args.verbose:
        print("\nChars (left->right) [ALL detections]:")
        for d in sorted(dets, key=lambda d: d["xc"]):
            print(f"{d['name']} ({d['conf']:.2f}) x=({d['x1']:.0f}-{d['x2']:.0f})")
        print("\nRaw text (main area):", pp_debug.get("raw_main", ""))
        if pp_debug.get("right_code"):
            print("Right code:", pp_debug.get("right_code"))

    # Non-JSON output: keep it minimal by default (best for GUI)
    if not args.json:
        if args.display == "fa":
            print(final_fa)
        elif args.display == "lat":
            print(final_lat)
        elif args.display == "both":
            print(final_fa)
            print(final_lat)
        else:
            # compact (default): latin without separators
            print(final_compact)

    if args.json:
        payload = {
            "plate_type": pp_debug.get("type"),
            "type_conf": pp_debug.get("type_conf"),
            "final_fa": final_fa,
            "final_lat": final_lat,
            "final_compact_lat": pp_debug.get("final_compact_lat", ""),
            "right_code": pp_debug.get("right_code", ""),
            "raw_main": pp_debug.get("raw_main", ""),
            "raw_all": pp_debug.get("raw_all", ""),
            "final_tokens": pp_debug.get("final_tokens", []),
            "alias_map": alias_map,
        }
        print(json.dumps(payload, ensure_ascii=False))
        return

    if args.verbose:
        print("Post-process debug:", {"final_lat": final_lat, "final_compact_lat": final_compact})

    # Render YOLOv5 annotations
    annotated_bgr = y5_results.render()[0]
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    if args.save:
        save_rgb(out_dir / "char_detection.jpg", annotated_rgb)

    if not args.no_show:
        show_rgb(annotated_rgb, title=f"Char detection (YOLOv5) — {fixed_text}")


if __name__ == "__main__":
    main()
