#!/usr/bin/env python3
"""
Utility to load and visualize .npy files.

Usage:
  python Read_npy.py --path /path/to/file.npy [--save out.png] [--show]

Notes:
- Automatically detects common landmark shapes (N x 2) and plots scatter.
- For 2D arrays, shows as grayscale heatmap.
- For 3D arrays with 1 or 3 channels, shows as image.
- For higher-D arrays, shows summary and first slice.
"""

import argparse
import os
from typing import Optional, Tuple

import numpy as np


def _is_image_shape(shape: Tuple[int, ...]) -> bool:
    if len(shape) == 2:
        return True
    if len(shape) == 3:
        h, w, c = shape
        return c in (1, 3, 4)
    return False


def _detect_landmarks(arr: np.ndarray) -> bool:
    if arr.ndim == 2 and arr.shape[1] in (2, 3) and arr.shape[0] >= 3:
        return True
    return False


def _safe_min_max(arr: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    try:
        return float(np.nanmin(arr)), float(np.nanmax(arr))
    except Exception:
        return None, None


def _summarize(name: str, arr: np.ndarray) -> str:
    dtype = arr.dtype
    shape = arr.shape
    min_v, max_v = _safe_min_max(arr) if np.issubdtype(dtype, np.number) else (None, None)
    lines = [
        f"{name}",
        f"  dtype: {dtype}",
        f"  shape: {shape}",
    ]
    if min_v is not None and max_v is not None:
        lines.append(f"  value range: [{min_v:.6g}, {max_v:.6g}]")
        finite_ratio = np.isfinite(arr).mean() if arr.size > 0 else 1.0
        lines.append(f"  finite ratio: {finite_ratio:.2%}")
    if arr.ndim >= 1 and arr.size > 0 and np.issubdtype(dtype, np.number):
        lines.append(f"  mean/std: {float(np.nanmean(arr)):.6g} / {float(np.nanstd(arr)):.6g}")
    return "\n".join(lines)


def visualize(arr: np.ndarray, save_path: Optional[str], show: bool, overlay_image: Optional[str] = None) -> None:
    import matplotlib
    # Use non-interactive backend for headless environments
    if not show and (save_path is not None or os.environ.get("DISPLAY", "") == ""):
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    print(_summarize("Loaded array", arr))

    fig = plt.figure(figsize=(6, 6))
    title = None

    if _detect_landmarks(arr):
        ax = fig.add_subplot(111)
        x = arr[:, 0]
        y = arr[:, 1]
        if overlay_image:
            try:
                import cv2
                img = cv2.imread(overlay_image, cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError("Failed to read overlay image")
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(img)
                # For typical image coordinates (origin top-left), y increases downward; don't invert
                ax.scatter(x, y, s=10, c="red")
                ax.set_title("Landmarks overlaid on image")
                ax.axis("off")
            except Exception as e:
                print(f"Overlay failed ({e}), falling back to scatter only.")
                ax.scatter(x, y, s=10, c="tab:blue")
                ax.set_aspect("equal")
                ax.invert_yaxis()
                ax.set_title("Scatter (landmarks N x 2)")
                ax.grid(True, alpha=0.3)
        else:
            ax.scatter(x, y, s=10, c="tab:blue")
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.set_title("Scatter (landmarks N x 2)")
            ax.grid(True, alpha=0.3)
        title = "landmarks"
    elif _is_image_shape(arr.shape):
        ax = fig.add_subplot(111)
        if arr.ndim == 2:
            ax.imshow(arr, cmap="gray")
        elif arr.ndim == 3:
            if arr.shape[2] == 1:
                ax.imshow(arr[:, :, 0], cmap="gray")
            else:
                # Normalize if outside 0-1 or 0-255
                if np.issubdtype(arr.dtype, np.integer):
                    vmax = np.iinfo(arr.dtype).max
                    arr_disp = arr.astype(np.float32) / max(vmax, 1)
                else:
                    amin, amax = _safe_min_max(arr)
                    if amin is not None and amax is not None and (amax - amin) > 0:
                        arr_disp = (arr - amin) / (amax - amin)
                    else:
                        arr_disp = arr
                ax.imshow(np.clip(arr_disp, 0.0, 1.0))
        ax.set_title("Image view")
        ax.axis("off")
        title = "image"
    elif arr.ndim == 1:
        ax = fig.add_subplot(111)
        ax.plot(np.arange(arr.shape[0]), arr)
        ax.set_title("1D series")
        ax.grid(True, alpha=0.3)
        title = "series"
    elif arr.ndim == 2:
        ax = fig.add_subplot(111)
        im = ax.imshow(arr, cmap="viridis")
        ax.set_title("2D heatmap")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        title = "heatmap"
    else:
        # For ND arrays, plot the first slice we can reasonably show
        ax = fig.add_subplot(111)
        if arr.ndim >= 3:
            slice_2d = arr
            while slice_2d.ndim > 2:
                slice_2d = slice_2d[0]
            im = ax.imshow(slice_2d, cmap="viridis")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(f"Slice view of ND array (took first indices)")
            title = "nd-slice"
        else:
            ax.text(0.5, 0.5, "Unsupported array shape", ha="center", va="center")
            ax.set_axis_off()

    if save_path:
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=200)
        print(f"Saved visualization to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Load and visualize a .npy file")
    parser.add_argument("--path", required=True, help="Path to .npy file")
    parser.add_argument("--save", default=None, help="Path to save visualization (e.g., out.png)")
    parser.add_argument("--show", action="store_true", help="Show window (if available)")
    parser.add_argument("--overlay_image", default=None, help="Path to image to overlay landmarks (when array is N x 2)")
    args = parser.parse_args()

    npy_path = os.path.abspath(args.path)
    if not os.path.isfile(npy_path):
        raise FileNotFoundError(f"File not found: {npy_path}")
    if not npy_path.lower().endswith(".npy"):
        raise ValueError("Input must be a .npy file")

    arr = np.load(npy_path, allow_pickle=False)
    overlay = None
    if args.overlay_image is not None:
        overlay = os.path.abspath(args.overlay_image)
        if not os.path.isfile(overlay):
            raise FileNotFoundError(f"Overlay image not found: {overlay}")
    visualize(arr, save_path=args.save, show=args.show, overlay_image=overlay)


if __name__ == "__main__":
    main()


