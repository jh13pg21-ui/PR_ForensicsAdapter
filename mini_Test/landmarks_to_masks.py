#!/usr/bin/env python3
"""
Convert face landmarks (.npy, dlib 68 format by default) to semantic masks
(eyes, nose, mouth, forehead, cheeks) and a soft blending boundary map.

Outputs binary masks (PNG), a semantic label map (NPY), and visualization.
Combined mask includes only eyes (both), nose, and mouth.

Example:
  python landmarks_to_masks.py \
    --image /path/to/image.png \
    --landmarks /path/to/landmarks.npy \
    --out_dir /path/to/out

Dependencies: numpy, opencv-python, matplotlib
"""

import argparse
import os
from typing import Dict, Tuple

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Landmarks to semantic masks and boundary map")
    parser.add_argument("--image", required=True, help="Path to face image")
    parser.add_argument("--landmarks", required=True, help="Path to landmarks .npy (shape ~ (68,2))")
    parser.add_argument("--out_dir", required=True, help="Output directory for masks and visualizations")
    parser.add_argument("--assume_normalized", action="store_true", help="Assume landmarks are normalized [0,1], scale by image size")
    parser.add_argument("--forehead_ratio", type=float, default=0.45, help="Forehead height as fraction of face height (0.3~0.6)")
    parser.add_argument("--no_show", action="store_true", help="Do not show matplotlib window (server mode)")
    return parser.parse_args()


def load_inputs(image_path: str, landmarks_path: str, assume_normalized: bool) -> Tuple[np.ndarray, np.ndarray]:
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image {image_path}")
    h, w = img.shape[:2]
    landmarks = np.load(landmarks_path)
    if not isinstance(landmarks, np.ndarray):
        raise ValueError("landmarks file must contain a numpy array")
    if landmarks.ndim != 2 or landmarks.shape[1] < 2:
        raise ValueError(f"unexpected landmarks shape: {landmarks.shape}")
    landmarks = landmarks.astype(np.float32)
    if assume_normalized or landmarks.max() <= 1.01:
        landmarks[:, 0] *= w
        landmarks[:, 1] *= h
    return img, landmarks


def polygon_from_indices(pts: np.ndarray, idx_list: np.ndarray) -> np.ndarray:
    poly = np.array([pts[i] for i in idx_list], dtype=np.int32)
    return poly


def build_semantic_polygons(pts: np.ndarray, image_hw: Tuple[int, int], forehead_ratio: float) -> Dict[str, np.ndarray]:
    h, w = image_hw
    # dlib 68-point index reference:
    # jaw: 0-16, right brow: 17-21, left brow: 22-26,
    # nose bridge: 27-30, lower nose: 31-35,
    # right eye: 36-41, left eye: 42-47,
    # mouth outer: 48-59, mouth inner: 60-67

    right_eye_poly = polygon_from_indices(pts, np.arange(36, 42))
    left_eye_poly = polygon_from_indices(pts, np.arange(42, 48))
    nose_poly = polygon_from_indices(pts, np.arange(27, 36))
    mouth_poly = polygon_from_indices(pts, np.arange(48, 60))

    eyebrow_pts = np.array([pts[i] for i in range(17, 27)])
    face_top = eyebrow_pts[:, 1].min()
    face_bottom = max(pts[:, 1].max(), h - 1)
    face_height = max(1.0, face_bottom - face_top)
    forehead_shift = int(face_height * forehead_ratio)
    left_fore_x = int(eyebrow_pts[0, 0] - face_height * 0.1)
    right_fore_x = int(eyebrow_pts[-1, 0] + face_height * 0.1)
    top_y = int(max(0, face_top - forehead_shift))
    forehead_poly = np.array(
        [[left_fore_x, top_y]] +
        [[int(x), int(y)] for x, y in eyebrow_pts] +
        [[right_fore_x, top_y]],
        dtype=np.int32,
    )

    jaw = np.array([pts[i] for i in range(0, 17)])
    left_cheek = np.array([
        jaw[2].tolist(),
        jaw[3].tolist(),
        jaw[4].tolist(),
        jaw[5].tolist(),
        pts[48].tolist(),  # mouth left corner
        pts[31].tolist(),  # nose left
        pts[36].tolist(),  # right-eye outer (heuristic anchor)
    ], dtype=np.int32)

    right_cheek = np.array([
        jaw[-3].tolist(),
        jaw[-4].tolist(),
        jaw[-5].tolist(),
        jaw[-6].tolist(),
        pts[54].tolist(),  # mouth right corner
        pts[35].tolist(),  # nose right
        pts[45].tolist(),
    ], dtype=np.int32)

    return {
        "right_eye": right_eye_poly,
        "left_eye": left_eye_poly,
        "nose": nose_poly,
        "mouth": mouth_poly,
        "forehead": forehead_poly,
        "left_cheek": left_cheek,
        "right_cheek": right_cheek,
    }


def fill_masks(polygons: Dict[str, np.ndarray], hw: Tuple[int, int]) -> Dict[str, np.ndarray]:
    h, w = hw
    masks: Dict[str, np.ndarray] = {}
    for name, poly in polygons.items():
        m = np.zeros((h, w), dtype=np.uint8)
        if poly.size > 0:
            cv2.fillPoly(m, [poly], 1)
        masks[name] = m
    return masks


def build_semantic_label_map(masks: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict[str, int]]:
    label_map = {
        "background": 0,
        "right_eye": 1,
        "left_eye": 2,
        "nose": 3,
        "mouth": 4,
        "forehead": 5,
        "left_cheek": 6,
        "right_cheek": 7,
    }
    any_mask = next(iter(masks.values()))
    h, w = any_mask.shape
    semantic = np.zeros((h, w), dtype=np.uint8)
    for k, v in label_map.items():
        if k == "background":
            continue
        mk = masks.get(k)
        if mk is not None:
            semantic[mk == 1] = v
    return semantic, label_map


def build_boundary_map(combined_mask: np.ndarray, image_hw: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image_hw
    combined = combined_mask.astype(np.float32)
    ksize = int(max(3, round(min(h, w) * 0.01)))
    if ksize % 2 == 0:
        ksize += 1
    blur = cv2.GaussianBlur(combined, (ksize, ksize), 0)
    m_bb = 4.0 * blur * (1.0 - blur)
    m_bb = np.clip(m_bb, 0.0, 1.0)
    boundary_bin = (m_bb > m_bb.mean() * 0.5).astype(np.uint8)
    return m_bb, boundary_bin


def save_outputs(out_dir: str, masks: Dict[str, np.ndarray], semantic: np.ndarray, boundary_map: np.ndarray, boundary_bin: np.ndarray, combined_mask: np.ndarray = None) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name, m in masks.items():
        cv2.imwrite(os.path.join(out_dir, f"{name}_mask.png"), (m * 255).astype(np.uint8))
    np.save(os.path.join(out_dir, "semantic_mask.npy"), semantic)
    if combined_mask is None:
        # Fallback: combine all masks if not provided
        combined_mask = np.maximum.reduce([m.astype(np.uint8) for m in masks.values()])
    cv2.imwrite(os.path.join(out_dir, "combined_mask.png"), (combined_mask.astype(np.uint8) * 255))
    cv2.imwrite(os.path.join(out_dir, "boundary_map.png"), (boundary_map * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(out_dir, "boundary_bin.png"), (boundary_bin * 255).astype(np.uint8))


def visualize_overlay(img_bgr: np.ndarray, semantic: np.ndarray, boundary_map: np.ndarray, no_show: bool) -> None:
    import matplotlib
    if no_show or os.environ.get("DISPLAY", "") == "":
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = semantic.shape
    colors = {
        1: (1.0, 0.0, 0.0, 0.5),   # right eye - red
        2: (0.0, 1.0, 0.0, 0.5),   # left eye - green
        3: (0.0, 0.0, 1.0, 0.5),   # nose - blue
        4: (1.0, 1.0, 0.0, 0.5),   # mouth - yellow
        5: (1.0, 0.0, 1.0, 0.4),   # forehead - magenta
        6: (0.0, 1.0, 1.0, 0.35),  # left cheek - cyan
        7: (0.7, 0.4, 0.0, 0.35),  # right cheek - brownish
    }
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111)
    ax.imshow(img_rgb)
    for val, col in colors.items():
        mask = (semantic == val)
        if mask.sum() == 0:
            continue
        colored = np.zeros((h, w, 4))
        colored[:, :, 0] = col[0]
        colored[:, :, 1] = col[1]
        colored[:, :, 2] = col[2]
        colored[:, :, 3] = mask.astype(float) * col[3]
        ax.imshow(colored)
    cs = ax.contour(boundary_map, levels=[0.05, 0.1, 0.2], colors="white", linewidths=1.0, alpha=0.8)
    ax.set_axis_off()
    ax.set_title("Semantic masks (overlay) + blending boundary contours")
    # Save alongside figure for headless use
    out_path = os.path.join(os.getcwd(), "overlay_preview.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    if not no_show:
        plt.show()
    else:
        plt.close(fig)
    print(f"Saved overlay preview to: {out_path}")


def main() -> None:
    args = parse_args()
    image_path = os.path.abspath(args.image)
    landmarks_path = os.path.abspath(args.landmarks)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    img, landmarks = load_inputs(image_path, landmarks_path, args.assume_normalized)
    h, w = img.shape[:2]
    polys = build_semantic_polygons(landmarks, (h, w), args.forehead_ratio)
    masks = fill_masks(polys, (h, w))

    semantic, label_map = build_semantic_label_map(masks)
    # Only keep eyes, nose, mouth in the combined mask
    selected_keys = ["right_eye", "left_eye", "nose", "mouth"]
    combined = np.zeros((h, w), dtype=np.uint8)
    for name in selected_keys:
        if name in masks:
            combined = np.maximum(combined, masks[name])
    boundary_map, boundary_bin = build_boundary_map(combined, (h, w))

    save_outputs(out_dir, masks, semantic, boundary_map, boundary_bin, combined_mask=combined)
    visualize_overlay(img, semantic, boundary_map, args.no_show)
    print(f"Saved masks to: {out_dir}")


if __name__ == "__main__":
    main()


