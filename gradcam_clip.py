#!/usr/bin/env python3
"""Grad-CAM visualization on ForensicsAdapter's CLIP backbone (second-to-last ViT block).

Usage:
    python gradcam_clip.py \
        --config config/test.yaml \
        --ckpt /path/to/ckpt_best.pth \
        --image /path/to/image.png \
        --method gradcam \
        --device cuda:0 \
        --target 1 \
        --output cam_out.png

Notes:
- Hooks the *main CLIP* visual transformer (not the Adapter) at the second-to-last block LN.
- Uses reshape_transform to map ViT tokens to (B,C,H,W) for CAM (official guidance).
- Requires `pip install grad-cam`.
"""
import argparse
import os
from typing import Optional, List

import cv2
import numpy as np
import torch
import yaml
from torch import nn

from pytorch_grad_cam import (
    GradCAM,
    ScoreCAM,
    GradCAMPlusPlus,
    AblationCAM,
    XGradCAM,
    EigenCAM,
    EigenGradCAM,
    LayerCAM,
    FullGrad,
)
from pytorch_grad_cam.ablation_layer import AblationLayerVit
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from model.ds import DS


METHODS = {
    "gradcam": GradCAM,
    "scorecam": ScoreCAM,
    "gradcam++": GradCAMPlusPlus,
    "ablationcam": AblationCAM,
    "xgradcam": XGradCAM,
    "eigencam": EigenCAM,
    "eigengradcam": EigenGradCAM,
    "layercam": LayerCAM,
    "fullgrad": FullGrad,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Grad-CAM on CLIP backbone (ForensicsAdapter)")
    parser.add_argument("--config", type=str, default="config/test.yaml", help="Path to yaml config")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to model checkpoint (.pth)")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--method", type=str, default="gradcam", choices=list(METHODS.keys()), help="CAM method")
    parser.add_argument("--device", type=str, default="cuda:0", help="Torch device")
    parser.add_argument("--target", type=int, default=None, help="Target class index; None = top predicted")
    parser.add_argument("--output", type=str, default="cam_output.png", help="Output image path")
    parser.add_argument("--eigen_smooth", action="store_true", help="Use eigen_smooth")
    parser.add_argument("--aug_smooth", action="store_true", help="Use aug_smooth")
    return parser.parse_args()


def load_config(cfg_path: str):
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f)


def build_model(cfg: dict, device: torch.device):
    model = DS(
        clip_name=cfg["clip_model_name"],
        adapter_vit_name=cfg["vit_name"],
        num_quires=cfg["num_quires"],
        fusion_map=cfg["fusion_map"],
        mlp_dim=cfg["mlp_dim"],
        mlp_out_dim=cfg["mlp_out_dim"],
        head_num=cfg["head_num"],
        device=device,
        diversity_loss_weight=cfg.get("diversity_loss_weight", 6.0),
        cls_loss_weight=cfg.get("cls_loss_weight", 10.0),
        l2_loss_weight=cfg.get("l2_loss_weight", 8.0),
        l3_loss_weight=cfg.get("l3_loss_weight", 6.0),
        attn_loss_weight=cfg.get("attn_loss_weight", 0.0),
        attn_bce_pos_weight=cfg.get("attn_bce_pos_weight", 1.0),
        attn_pos_penalty=cfg.get("attn_pos_penalty", 0.0),
        attn_neg_penalty=cfg.get("attn_neg_penalty", 0.0),
        loss_ablation_mode=cfg.get("loss_ablation_mode", 5),
        gba_scope=cfg.get("gba_scope", "all"),
        attn_bias_scope=cfg.get("attn_bias_scope", "all"),
    )
    model.to(device)
    model.eval()
    return model


def load_checkpoint(model: nn.Module, ckpt_path: Optional[str]):
    if ckpt_path is None:
        return
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[warn] Missing keys: {missing}")
    if unexpected:
        print(f"[warn] Unexpected keys: {unexpected}")
    print(f"Loaded checkpoint: {ckpt_path}")


def preprocess_image_for_ds(img_path: str, mean: List[float], std: List[float], resolution: int, device):
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (resolution, resolution), interpolation=cv2.INTER_CUBIC)
    img_f32 = img.astype(np.float32) / 255.0
    rgb_img = img_f32.copy()  # for visualization
    tensor = torch.from_numpy(img_f32).permute(2, 0, 1)
    mean_t = torch.tensor(mean)[:, None, None]
    std_t = torch.tensor(std)[:, None, None]
    tensor = (tensor - mean_t) / std_t
    tensor = tensor.unsqueeze(0).to(device)
    return rgb_img, tensor


def build_reshape_transform():
    def _reshape_transform(tensor):
        # tensor shape could be (L, B, C) from CLIP ViT or (B, L, C)
        if tensor.dim() != 3:
            raise ValueError(f"Expected 3D tensor (seq, batch, dim) or (batch, seq, dim), got {tensor.shape}")
        if tensor.shape[1] < tensor.shape[0]:
            # assume (L, B, C)
            tensor = tensor.permute(1, 0, 2)
        batch, seq_len, channels = tensor.shape
        spatial = int((seq_len - 1) ** 0.5)
        assert spatial * spatial == (seq_len - 1), "Seq length minus cls must be a square (patch tokens)."
        patch_tokens = tensor[:, 1:, :]
        patch_tokens = patch_tokens.reshape(batch, spatial, spatial, channels)
        patch_tokens = patch_tokens.permute(0, 3, 1, 2)  # B,C,H,W
        return patch_tokens

    return _reshape_transform


class DSImageWrapper(nn.Module):
    """Wrap DS to accept only image tensor; outputs logits for CAM."""

    def __init__(self, ds_model: DS, device: torch.device):
        super().__init__()
        self.ds_model = ds_model
        self.device = device

    def forward(self, x: torch.Tensor):
        b = x.shape[0]
        data_dict = {
            "image": x,
            "label": torch.zeros(b, dtype=torch.long, device=self.device),
            "region_mask": None,
            "combined_mask": None,
            "clip_patch_label": None,
            "patch_label": None,
            "if_boundary": None,
        }
        preds = self.ds_model(data_dict, inference=False)
        return preds["cls"]


def main():
    args = parse_args()
    device = torch.device(args.device)

    cfg = load_config(args.config)
    model = build_model(cfg, device)
    load_checkpoint(model, args.ckpt)

    # Target layer: CLIP visual transformer second-to-last block LN (not Adapter)
    target_layer = model.clip_model.visual.transformer.resblocks[-2].ln_1

    reshape_transform = build_reshape_transform()

    if args.method == "ablationcam":
        cam_algo = METHODS[args.method](
            model=DSImageWrapper(model, device),
            target_layers=[target_layer],
            reshape_transform=reshape_transform,
            ablation_layer=AblationLayerVit(),
        )
    else:
        cam_algo = METHODS[args.method](
            model=DSImageWrapper(model, device),
            target_layers=[target_layer],
            reshape_transform=reshape_transform,
        )

    rgb_img, input_tensor = preprocess_image_for_ds(
        args.image, cfg["mean"], cfg["std"], cfg["resolution"], device
    )

    targets = None if args.target is None else [ClassifierOutputTarget(args.target)]

    cam_algo.batch_size = 32
    grayscale_cam = cam_algo(
        input_tensor=input_tensor,
        targets=targets,
        eigen_smooth=args.eigen_smooth,
        aug_smooth=args.aug_smooth,
    )
    grayscale_cam = grayscale_cam[0]

    cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    cv2.imwrite(args.output, cv2.cvtColor(cam_image, cv2.COLOR_RGB2BGR))
    print(f"Saved CAM to {args.output}")


if __name__ == "__main__":
    main()
