import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

FAKE_LABELS = {
    "FF-DF", "FF-FS", "FF-F2F", "FF-NT",
    "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"
}

REGION_ORDER = [
    "left_eye",
    "right_eye",
    "nose",
    "upper_lip",
    "lower_lip",
    "left_eyelash",
    "face_outline",
    "right_eyelash",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate eight-region binary GT masks by comparing fake and real frames."
    )
    parser.add_argument(
        "--json_path",
        type=str,
        default="/data/zbp04/LSC_data/Final/ForensicsAdapter/dataset_json/FaceForensics++.json",
        help="Path to dataset JSON that lists fake/real frame pairs.",
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="/data/zbp04/LSC_data/Final/ForensicsAdapter/dataset",
        help="Dataset root directory (contains FaceForensics++ folder).",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/data/zbp04/LSC_data/Final/ForensicsAdapter/dataset/region_masks_gt",
        help="Output directory where binary GT masks will be stored.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=20.0,
        help="Pixel-wise L2 threshold (0-255 space) for deciding if a pixel differs.",
    )
    parser.add_argument(
        "--nu",
        type=float,
        default=0.15,
        help="Region-level ratio threshold; if diff proportion >= nu the region is marked forged.",
    )
    parser.add_argument(
        "--align",
        action="store_true",
        help="Align real to fake frame using affine transform (eyes + nose landmarks) when available.",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=-1,
        help="Limit number of processed fake frames (for quick tests).",
    )
    return parser.parse_args()


def _normalize_rel_path(rel_path: str) -> str:
    return rel_path.replace("\\", "/")


def _iter_video_entries(obj):
    if isinstance(obj, dict):
        if "label" in obj and "frames" in obj and isinstance(obj["frames"], list):
            yield obj
        else:
            for v in obj.values():
                yield from _iter_video_entries(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_video_entries(item)


def _extract_fake_info(frame_rel: str) -> Optional[Tuple[str, str, str, str]]:
    p = _normalize_rel_path(frame_rel)
    parts = p.split("/")
    if len(parts) < 7:
        return None
    if parts[0] != "FaceForensics++" or parts[1] != "manipulated_sequences" or parts[4] != "frames":
        return None
    compression = parts[3]
    id_pair = parts[5]
    filename = parts[6]
    if "_" not in id_pair:
        return None
    src_id = id_pair.split("_")[0]
    return compression, src_id, filename, p


def _nearest_frame(real_dir: str, filename: str) -> Optional[str]:
    if not os.path.isdir(real_dir):
        return None
    exact = os.path.join(real_dir, filename)
    if os.path.isfile(exact):
        return exact
    name_noext = os.path.splitext(filename)[0]
    try:
        target_idx = int(name_noext)
    except Exception:
        target_idx = None
    files = [f for f in os.listdir(real_dir) if f.lower().endswith('.png')]
    if not files:
        return None
    if target_idx is None:
        return os.path.join(real_dir, sorted(files)[0])
    best = None
    best_diff = None
    for f in files:
        try:
            idx = int(os.path.splitext(f)[0])
        except Exception:
            continue
        diff = abs(idx - target_idx)
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best = f
    return os.path.join(real_dir, best) if best is not None else None


def _landmark_path_from_image_path(img_path: str) -> str:
    return img_path.replace("/frames/", "/landmarks/").rsplit(".", 1)[0] + ".npy"


def _load_landmarks(img_path: str) -> Optional[np.ndarray]:
    lmk_path = _landmark_path_from_image_path(img_path)
    if os.path.exists(lmk_path):
        try:
            lm = np.load(lmk_path)
            if lm is not None and lm.ndim == 2 and lm.shape[1] >= 2:
                return lm.astype(np.float32)
        except Exception:
            return None
    return None


def _safe_indices(total: int, indices: List[int]) -> List[int]:
    return [i for i in indices if 0 <= i < total]


def _poly_mask(h: int, w: int, pts: np.ndarray) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if pts.shape[0] >= 3:
        pts_i = pts.reshape(-1, 1, 2).astype(np.int32)
        cv2.fillPoly(mask, [pts_i], 255)
    return mask


def _ellipse_mask(h: int, w: int, center: Tuple[float, float], axes: Tuple[float, float]) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    c = (int(round(center[0])), int(round(center[1])))
    a = (max(1, int(round(axes[0]))), max(1, int(round(axes[1]))))
    cv2.ellipse(mask, c, a, 0, 0, 360, 255, -1)
    return mask


def _build_region_masks(lm: np.ndarray, shape: Tuple[int, int, int]) -> Dict[str, np.ndarray]:
    h, w = shape[:2]
    total = lm.shape[0]
    idx = {
        "left_eye": _safe_indices(total, list(range(42, 48))),
        "right_eye": _safe_indices(total, list(range(36, 42))),
        "nose": _safe_indices(total, list(range(27, 36))),
        "upper_lip": _safe_indices(total, list(range(48, 55))),
        "lower_lip": _safe_indices(total, list(range(54, 60)) + [48, 60, 61, 62, 63, 64, 65, 66, 67]),
        "left_eyelash": _safe_indices(total, list(range(17, 22))),
        "face_outline": _safe_indices(total, list(range(0, 17))),
        "right_eyelash": _safe_indices(total, list(range(22, 27))),
    }

    masks: Dict[str, np.ndarray] = {}

    def eye_mask(indices: List[int]) -> np.ndarray:
        pts = lm[indices] if indices else np.zeros((0, 2))
        if pts.shape[0] == 0:
            return np.zeros((h, w), dtype=np.uint8)
        center = pts.mean(axis=0)
        std = pts.std(axis=0)
        axes = (max(6.0, 1.8 * std[0]), max(4.0, 1.8 * std[1]))
        return _ellipse_mask(h, w, (center[0], center[1]), axes)

    masks["left_eye"] = eye_mask(idx["left_eye"])
    masks["right_eye"] = eye_mask(idx["right_eye"])

    nose_pts = lm[idx["nose"]] if idx["nose"] else np.zeros((0, 2))
    if nose_pts.shape[0] >= 5:
        masks["nose"] = _poly_mask(h, w, nose_pts)
    else:
        if nose_pts.shape[0] == 0:
            masks["nose"] = np.zeros((h, w), dtype=np.uint8)
        else:
            c = nose_pts.mean(axis=0)
            std = nose_pts.std(axis=0) if nose_pts.shape[0] > 1 else np.array([8.0, 10.0])
            masks["nose"] = _ellipse_mask(h, w, (c[0], c[1]), (max(8.0, 2.0 * std[0]), max(10.0, 2.0 * std[1])))

    upper_pts = lm[idx["upper_lip"]] if idx["upper_lip"] else np.zeros((0, 2))
    if upper_pts.shape[0] >= 3:
        masks["upper_lip"] = _poly_mask(h, w, upper_pts)
    else:
        masks["upper_lip"] = np.zeros((h, w), dtype=np.uint8)

    lower_pts = lm[idx["lower_lip"]] if idx["lower_lip"] else np.zeros((0, 2))
    if lower_pts.shape[0] >= 4:
        masks["lower_lip"] = _poly_mask(h, w, lower_pts)
    else:
        masks["lower_lip"] = np.zeros((h, w), dtype=np.uint8)

    for key in ["left_eyelash", "right_eyelash"]:
        brow = lm[idx[key]] if idx[key] else np.zeros((0, 2))
        masks[key] = _poly_mask(h, w, brow) if brow.shape[0] >= 3 else np.zeros((h, w), dtype=np.uint8)

    face_pts = lm[idx["face_outline"]] if idx["face_outline"] else np.zeros((0, 2))
    face_mask = np.zeros((h, w), dtype=np.uint8)
    if face_pts.shape[0] >= 2:
        pts_i = face_pts.reshape(-1, 1, 2).astype(np.int32)
        thickness = max(1, int(round(min(h, w) * 0.02)))
        cv2.polylines(face_mask, [pts_i], isClosed=False, color=255, thickness=thickness, lineType=cv2.LINE_AA)
    masks["face_outline"] = face_mask

    return masks


def _prepare_landmarks(img_path: str, shape: Tuple[int, int, int]) -> Optional[np.ndarray]:
    lm = _load_landmarks(img_path)
    if lm is None:
        return None
    lm = lm.astype(np.float32)
    h, w = shape[:2]
    if lm.max() <= 1.5:
        lm[:, 0] *= w
        lm[:, 1] *= h
    return lm


def _estimate_affine(src_pts: np.ndarray, dst_pts: np.ndarray) -> Optional[np.ndarray]:
    if src_pts.shape[0] < 3 or dst_pts.shape[0] < 3:
        return None
    M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
    return M


def _region_score(fake: np.ndarray, real: np.ndarray, region_mask: np.ndarray, beta: float) -> float:
    if region_mask.sum() == 0:
        return 0.0
    region = region_mask > 0
    fake_b = cv2.GaussianBlur(fake, (3, 3), 0)
    real_b = cv2.GaussianBlur(real, (3, 3), 0)
    diff = fake_b.astype(np.float32) - real_b.astype(np.float32)
    l2 = np.sqrt(np.sum(diff ** 2, axis=2))
    indicator = (l2 >= beta).astype(np.float32)
    return float(indicator[region].mean())


def _composite_mask(region_masks: Dict[str, np.ndarray], forged: Dict[str, bool]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for name, mask in region_masks.items():
        out[name] = mask if forged.get(name, False) else np.zeros_like(mask)
    return out


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.json_path, "r") as f:
        data = json.load(f)

    fake_rel_list: List[str] = []
    for entry in _iter_video_entries(data):
        label = entry.get("label")
        frames = entry.get("frames", [])
        if label in FAKE_LABELS:
            for fr in frames:
                fake_rel_list.append(_normalize_rel_path(fr))

    if args.max_frames and args.max_frames > 0:
        fake_rel_list = fake_rel_list[: args.max_frames]

    summary = []

    for rel in tqdm(fake_rel_list, desc="Generating GT masks"):
        info = _extract_fake_info(rel)
        if info is None:
            continue
        compression, src_id, filename, rel_path = info
        abs_fake = os.path.abspath(os.path.join(args.dataset_root, rel_path))
        real_dir_rel = f"FaceForensics++/original_sequences/youtube/{compression}/frames/{src_id}"
        abs_real_dir = os.path.abspath(os.path.join(args.dataset_root, real_dir_rel))
        abs_real = _nearest_frame(abs_real_dir, filename)
        if abs_real is None:
            continue

        fake_img = cv2.imread(abs_fake)
        real_img = cv2.imread(abs_real)
        if fake_img is None or real_img is None:
            continue
        if fake_img.shape != real_img.shape:
            real_img = cv2.resize(real_img, (fake_img.shape[1], fake_img.shape[0]), interpolation=cv2.INTER_CUBIC)

        lm_fake = _prepare_landmarks(abs_fake, fake_img.shape)
        lm_real = _prepare_landmarks(abs_real, real_img.shape)
        lm = lm_fake if lm_fake is not None else lm_real
        if lm is None:
            continue

        if args.align and lm_fake is not None and lm_real is not None:
            def centers(lmk: np.ndarray) -> np.ndarray:
                masks = _build_region_masks(lmk, fake_img.shape)
                re = masks["right_eye"].astype(np.float32)
                le = masks["left_eye"].astype(np.float32)
                nose_mask = masks["nose"].astype(np.float32)
                re_c = np.argwhere(re > 0).mean(axis=0)[::-1] if re.sum() > 0 else np.array([fake_img.shape[1] * 0.35, fake_img.shape[0] * 0.4])
                le_c = np.argwhere(le > 0).mean(axis=0)[::-1] if le.sum() > 0 else np.array([fake_img.shape[1] * 0.65, fake_img.shape[0] * 0.4])
                nose_c = np.argwhere(nose_mask > 0).mean(axis=0)[::-1] if nose_mask.sum() > 0 else np.array([fake_img.shape[1] * 0.5, fake_img.shape[0] * 0.6])
                return np.stack([re_c, le_c, nose_c], axis=0).astype(np.float32)

            src_pts = centers(lm_real)
            dst_pts = centers(lm_fake)
            M = _estimate_affine(src_pts, dst_pts)
            if M is not None:
                real_img = cv2.warpAffine(real_img, M, (fake_img.shape[1], fake_img.shape[0]), flags=cv2.INTER_CUBIC)
                lm = lm_fake
            else:
                lm = lm
        else:
            lm = lm

        region_masks = _build_region_masks(lm, fake_img.shape)
        forged_flags: Dict[str, bool] = {}

        for name, mask in region_masks.items():
            score = _region_score(fake_img, real_img, mask, args.beta)
            forged_flags[name] = score >= args.nu

        gt_masks = _composite_mask(region_masks, forged_flags)

        combined_mask = np.zeros(fake_img.shape[:2], dtype=np.uint8)
        for region_name, mask in gt_masks.items():
            if forged_flags.get(region_name, False):
                combined_mask = np.maximum(combined_mask, mask)

        # binarize to 0 / 255
        combined_mask = (combined_mask > 0).astype(np.uint8) * 255

        rel_path_norm = _normalize_rel_path(rel_path)
        base_dir, file_name = os.path.split(rel_path_norm)
        name_noext, _ = os.path.splitext(file_name)
        out_base_dir = os.path.join(args.out_dir, base_dir)
        os.makedirs(out_base_dir, exist_ok=True)

        combined_path = os.path.join(out_base_dir, f"{name_noext}_combined.png")
        cv2.imwrite(combined_path, combined_mask)

        summary.append({
            "fake": abs_fake,
            "real": abs_real,
            "forged_regions": {k: bool(v) for k, v in forged_flags.items()},
            "combined_mask": combined_path,
        })

    summary_path = os.path.join(args.out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as wf:
        json.dump(summary, wf, indent=2, ensure_ascii=False)
    print(f"Done. Wrote {len(summary)} mask entries to {args.out_dir}")


if __name__ == "__main__":
    main()
