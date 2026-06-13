"""
eval pretained model.
"""
import numpy as np
import random
import yaml
import os
import datetime
from pathlib import Path
from tqdm import tqdm
from trainer.metrics.utils import get_test_metrics
try:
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
    _HAS_CAM = True
except Exception:
    _HAS_CAM = False
import torch
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.utils.data
import torch.nn.functional as F
from PIL import Image
import cv2

from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from model.ds import DS
from logger import create_logger

import argparse

parser = argparse.ArgumentParser(description='Process some paths.')
parser.add_argument('--detector_path', type=str, 
                    default='/data/cuixinjie/FA/config/test.yaml',
                    help='path to detector YAML file')
parser.add_argument("--test_dataset", nargs="+")
parser.add_argument('--weights_path', type=str,
                    #  ds_ _2024-12-20-21-48-57ds_ _2024-12-30-18-07-52
                    #ds_ _2024-12-22-15-55-57 FFIW 83 71  WDF auc: 0.8351 video_auc: 0.8747 DF10  video_auc: 0.98225  auc: 0.961988821
                    #ds_ _2024-12-26-16-47-41  WDF 85 86   DF10 0.95505  video_auc: 0.97841
                    default='/data/cuixinjie/DsClip_L_V2/logs/ds_ _2024-09-25-14-26-04/test/avg/ckpt_best.pth')  #
# CAM options
parser.add_argument('--enable_cam', action='store_true', help='Save Grad-CAM for test samples')
parser.add_argument('--cam_method', type=str, default='gradcam',
                    choices=['gradcam', 'scorecam', 'gradcam++', 'ablationcam', 'xgradcam', 'eigencam', 'eigengradcam', 'layercam', 'fullgrad'],
                    help='CAM method name')
parser.add_argument('--cam_output_dir', type=str, default='auto', help='Directory to save CAM images; auto=logs/test/cam_<timestamp>')
parser.add_argument('--cam_target', type=int, default=None, help='0 real / 1 fake; None=use predicted')
#parser.add_argument("--lmdb", action='store_true', default=False)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
test_gate_vis_saved = 0
test_gate_vis_limit = 0
test_gate_output_dir = None
test_image_mean = None
test_image_std = None
test_enable_gate_vis = True
test_enable_head_vis = True
REGION_DISPLAY_INFO = [
    ("Left Eye", (0, 0, 255)),
    ("Right Eye", (0, 165, 255)),
    ("Nose", (0, 255, 255)),
    ("Upper Lip", (0, 255, 0)),
    ("Lower Lip", (0, 255, 200)),
    ("Left Eyelash", (255, 105, 180)),
    ("Face Outline", (255, 0, 255)),
    ("Right Eyelash", (147, 20, 255)),
]

def init_seed(config):
    if config['manualSeed'] is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    torch.manual_seed(config['manualSeed'])
    if config['cuda']:
        torch.cuda.manual_seed_all(config['manualSeed'])


def prepare_testing_data(config):
    def get_test_data_loader(config, test_name):
        # update the config dictionary with the specific testing dataset
        config = config.copy()  # create a copy of config to avoid altering the original one
        config['test_dataset'] = test_name  # specify the current test dataset
        test_set = DeepfakeAbstractBaseDataset(
                config=config,
                mode='test', 
            )
        test_data_loader = \
            torch.utils.data.DataLoader(
                dataset=test_set, 
                batch_size=config['test_batchSize'],
                shuffle=False, 
                num_workers=int(config['workers']),
                collate_fn=test_set.collate_fn,
                drop_last=False
            )
        return test_data_loader

    test_data_loaders = {}
    for one_test_name in config['test_dataset']:
        test_data_loaders[one_test_name] = get_test_data_loader(config, one_test_name)
    return test_data_loaders


def choose_metric(config):
    metric_scoring = config['metric_scoring']
    if metric_scoring not in ['eer', 'auc', 'acc', 'ap']:
        raise NotImplementedError('metric {} is not implemented'.format(metric_scoring))
    return metric_scoring


_reshape_log_once = False
_cam_spatial = None


def _reshape_transform_vit(tensor):
    if tensor.dim() != 3:
        raise ValueError(f"Expected 3D tensor, got {tensor.shape}")
    # Ensure (B, L, C)
    if tensor.shape[1] < tensor.shape[0]:
        tensor = tensor.permute(1, 0, 2)
    b, seq_len, c = tensor.shape

    global _cam_spatial
    spatial = _cam_spatial
    if spatial is None:
        # Fallback: search for square tail
        offset = None
        for off in range(seq_len):
            remain = seq_len - off
            s = int(round(remain ** 0.5))
            if s * s == remain and remain > 0:
                offset = off
                spatial = s
                break
        if offset is None:
            raise AssertionError(f"Cannot reshape tokens to square map, seq_len={seq_len}")
    else:
        offset = seq_len - spatial * spatial
        if offset < 0:
            raise AssertionError(f"seq_len {seq_len} smaller than spatial^2 {spatial*spatial}")

    patch_tokens = tensor[:, offset:, :]  # keep last spatial^2 tokens
    x = patch_tokens.reshape(b, spatial, spatial, c)
    global _reshape_log_once
    if not _reshape_log_once:
        print(f"[CAM reshape] seq_len={seq_len}, offset={offset}, spatial={spatial}x{spatial}, kept={patch_tokens.shape[1]}")
        _reshape_log_once = True
    return x.permute(0, 3, 1, 2)


def _select_clip_layer(ds_model):
    return ds_model.clip_model.visual.transformer.resblocks[-2].ln_1


def _build_cam(args, ds_model, device):
    if not _HAS_CAM or not args.enable_cam:
        return None
    cam_map = {
        'gradcam': GradCAM,
        'scorecam': ScoreCAM,
        'gradcam++': GradCAMPlusPlus,
        'ablationcam': AblationCAM,
        'xgradcam': XGradCAM,
        'eigencam': EigenCAM,
        'eigengradcam': EigenGradCAM,
        'layercam': LayerCAM,
        'fullgrad': FullGrad,
    }
    target_layer = _select_clip_layer(ds_model)
    global _cam_spatial
    try:
        pos_len = ds_model.clip_model.visual.positional_embedding.shape[0]
        _cam_spatial = int(round((pos_len - 1) ** 0.5))
    except Exception:
        _cam_spatial = None

    class DSWrapper(torch.nn.Module):
        def __init__(self, ds):
            super().__init__()
            self.ds = ds

        def forward(self, x):
            b = x.shape[0]
            data_dict = {
                'image': x,
                'label': torch.zeros(b, dtype=torch.long, device=device),
                'region_mask': None,
                'combined_mask': None,
                'clip_patch_label': None,
                'patch_label': None,
                'if_boundary': None,
            }
            out = self.ds(data_dict, inference=False)
            return out['cls']

    WrapperCls = cam_map[args.cam_method]
    if args.cam_method == 'ablationcam':
        cam = WrapperCls(
            model=DSWrapper(ds_model),
            target_layers=[target_layer],
            reshape_transform=_reshape_transform_vit,
            ablation_layer=AblationLayerVit(),
        )
    else:
        cam = WrapperCls(
            model=DSWrapper(ds_model),
            target_layers=[target_layer],
            reshape_transform=_reshape_transform_vit,
        )
    cam.batch_size = 32
    return cam


def _extract_sample_path(data_dict):
    # Try common keys carrying image path info
    for k in ('image_path', 'image_paths', 'img_path', 'img_paths', 'image_name', 'image_names'):
        p = data_dict.get(k)
        if p is None:
            continue
        if isinstance(p, (list, tuple)) and len(p) > 0:
            return str(p[0])
        try:
            return str(p)
        except Exception:
            continue
    return None


def save_cam_image(cam_obj, data_dict, predictions, dataset_key, out_dir, idx, target_mode, mean, std):
    base_dir = os.path.join(out_dir, f"cam_{dataset_key}")
    os.makedirs(base_dir, exist_ok=True)
    img = data_dict['image'][0].detach().cpu()
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    rgb = (img * std_t + mean_t).clamp(0, 1).numpy()
    rgb_img = np.transpose(rgb, (1, 2, 0)).astype(np.float32)

    sample_path = _extract_sample_path(data_dict)
    if sample_path:
        parts = str(sample_path).replace("\\", "/").split('/')
        if len(parts) >= 2:
            rel_sub = os.path.join(parts[-2], parts[-1])
        else:
            rel_sub = parts[-1]
    else:
        rel_sub = f"{dataset_key}_{idx:04d}.png"

    if target_mode is None:
        targets = None
    elif target_mode in [0, 1]:
        targets = [ClassifierOutputTarget(int(target_mode))]
    elif target_mode == 'pred':
        pred_cls = int(predictions['prob'].detach().cpu().numpy().argmax()) if predictions['prob'].ndim > 0 else 1
        targets = [ClassifierOutputTarget(pred_cls)]
    else:
        targets = None

    cam_map = cam_obj(
        input_tensor=data_dict['image'],
        targets=targets,
    )
    cam_map = cam_map[0]
    cam_vis = show_cam_on_image(rgb_img, cam_map, use_rgb=True)
    save_path = os.path.join(base_dir, rel_sub)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if not save_path.lower().endswith('.png'):
        save_path = save_path + '.png'
    cv2.imwrite(save_path, cv2.cvtColor(cam_vis, cv2.COLOR_RGB2BGR))


def test_one_dataset(model, data_loader, dataset_key):
    prediction_lists = []
    #feature_lists = []
    label_lists = []
    image_paths_list = []
    cam_saver = getattr(model, '_cam_helper', None)
    saved_cam = 0
    for i, data_dict in tqdm(enumerate(data_loader), total=len(data_loader)):
        # get data
        data, label, mask, landmark = \
        data_dict['image'], data_dict['label'], data_dict['mask'], data_dict['landmark']
        label = torch.where(data_dict['label'] != 0, 1, 0)
        # move data to GPU
        data_dict['image'], data_dict['label'] = data.to(device), label.to(device)
        if mask is not None:
            data_dict['mask'] = mask.to(device)
        if landmark is not None:
            data_dict['landmark'] = landmark.to(device)

        # model forward without considering gradient computation
        predictions = inference(model, data_dict)
        maybe_visualize_gate_map(predictions, data_dict, dataset_key)
        if cam_saver is not None:
            try:
                save_cam_image(
                    cam_saver['cam'],
                    data_dict,
                    predictions,
                    dataset_key,
                    cam_saver['output_dir'],
                    saved_cam,
                    cam_saver['target_mode'],
                    cam_saver['mean'],
                    cam_saver['std'],
                )
                saved_cam += 1
            except Exception as e:
                if cam_saver.get('warned', False) is False:
                    print(f"[CAM warn] {e}")
                    cam_saver['warned'] = True
        label_lists += list(data_dict['label'].cpu().detach().numpy())
        prediction_lists += list(predictions['prob'].cpu().detach().numpy())
        # collect image paths if provided by dataset
        batch_paths = data_dict.get('image_paths', None)
        if batch_paths is None:
            # try fallback to data_dict['image'] names if present
            batch_paths = data_dict.get('image', None)
        if batch_paths is not None:
            # ensure they are strings
            image_paths_list += [str(p) for p in batch_paths]
        #feature_lists += list(predictions['feat'].cpu().detach().numpy())
    
    return np.array(prediction_lists), np.array(label_lists), image_paths_list
    
def test_epoch(model, test_data_loaders, logger=None, save_mis_json=False):
    # set model to eval mode
    model.eval()

    # define test recorder
    metrics_all_datasets = {}

    # testing for all test data
    keys = test_data_loaders.keys()
    logger.info(f"开始测试，共 {len(keys)} 个数据集: {list(keys)}")
    
    for i, key in enumerate(keys):
        logger.info(f"正在测试数据集 {i+1}/{len(keys)}: {key}")
        data_dict = test_data_loaders[key].dataset.data_dict
        # compute loss for each dataset
        predictions_nps, label_nps, image_paths = test_one_dataset(model, test_data_loaders[key], key)
        logger.info(f'数据集 {key} 包含 {len(predictions_nps)} 个样本')
        # compute metric for each dataset
        # use collected image paths for video-level metrics / analysis
        metric_one_dataset = get_test_metrics(y_pred=predictions_nps, y_true=label_nps,
                              img_names=image_paths)
        metrics_all_datasets[key] = metric_one_dataset
        
        # info for each dataset
        logger.info(f"数据集 {key} 测试结果:")
        for k, v in metric_one_dataset.items():
            logger.info(f"  {k}: {v}")
            tqdm.write(f"dataset: {key}")
            tqdm.write(f"{k}: {v}")

        # --- 分析误判样本分布 ---
        try:
            pred_classes = (predictions_nps > 0.5).astype(int)
            mismask = pred_classes != label_nps
            total = len(label_nps)
            num_mis = int(mismask.sum())
            logger.info(f"数据集 {key} 误判样本: {num_mis}/{total} ({(num_mis/total*100) if total>0 else 0:.2f}%)")

            # 统计误判样本所在子文件夹（尽量取 dataset_key 后的两级目录作为标签）
            from collections import Counter
            mis_paths = [image_paths[i] for i, m in enumerate(mismask) if m]
            folder_counter = Counter()
            for p in mis_paths:
                try:
                    pp = Path(p)
                    parts = list(pp.parts)
                    # 尝试在路径中找到 dataset key 的位置
                    folder_key = None
                    if key in parts:
                        idx = parts.index(key)
                        subparts = parts[idx+1:idx+3]
                        if len(subparts) > 0:
                            folder_key = '/'.join(subparts)
                    if folder_key is None:
                        # fallback 使用倒数两级目录
                        if len(parts) >= 3:
                            folder_key = '/'.join(parts[-3:-1])
                        else:
                            folder_key = '/'.join(parts[:-1])
                    folder_counter[folder_key] += 1
                except Exception:
                    folder_counter['<unknown>'] += 1

            # 打印 top 20 最常见的误判子文件夹
            logger.info(f"数据集 {key} 误判子文件夹统计(前20):")
            for folder, cnt in folder_counter.most_common(20):
                pct = cnt / num_mis * 100 if num_mis > 0 else 0.0
                logger.info(f"  {folder}: {cnt} ({pct:.2f}%)")

            # 仅在显式启用时才输出误判 JSON 文件
            mis_json_path = None
            if save_mis_json:
                try:
                    mis_json_path = os.path.join(logger.handlers[0].baseFilename + f".{key}.mis.json") if logger else None
                except Exception:
                    mis_json_path = None
            if save_mis_json and mis_json_path:
                import json
                out = {'dataset': key, 'total': total, 'misclassified': num_mis, 'items': []}
                # 包含每个误判样本的路径、模型预测概率与真实标签，便于后续分析
                for idx, m in enumerate(mismask):
                    if not m:
                        continue
                    p = image_paths[idx]
                    try:
                        pred_val = float(predictions_nps[idx])
                    except Exception:
                        pred_val = None
                    try:
                        true_lbl = int(label_nps[idx])
                    except Exception:
                        true_lbl = None
                    out['items'].append({'path': p, 'pred': pred_val, 'label': true_lbl})
                try:
                    with open(mis_json_path, 'w', encoding='utf-8') as f:
                        json.dump(out, f, ensure_ascii=False, indent=2)
                    logger.info(f"误判列表已保存: {mis_json_path}")
                except Exception as e:
                    logger.warning(f"保存误判列表失败: {e}")
        except Exception as e:
            logger.warning(f"误判分析失败: {e}")

    return metrics_all_datasets

@torch.no_grad()
def inference(model, data_dict):
    predictions = model(data_dict, inference=True)
    return predictions


def maybe_visualize_gate_map(predictions, data_dict, dataset_key):
    global test_gate_vis_saved
    if (not test_enable_gate_vis) or test_gate_vis_limit <= 0 or test_gate_vis_saved >= test_gate_vis_limit:
        return
    gate_map = predictions.get('gate_map')
    if gate_map is None:
        return

    gate = gate_map.detach().cpu()
    images = data_dict['image'].detach().cpu()
    region_logits = predictions.get('region_logits')
    region_weights = predictions.get('region_weights')
    image_paths = data_dict.get('image_paths', [])

    save_dir = os.path.join(test_gate_output_dir, dataset_key)
    os.makedirs(save_dir, exist_ok=True)

    alpha = 0.5
    batch_size = gate.shape[0]
    for idx in range(batch_size):
        if test_gate_vis_saved >= test_gate_vis_limit:
            break

        heat = gate[idx]
        if heat.dim() >= 3:
            heat = heat.max(dim=0)[0]

        heat_tensor = heat.unsqueeze(0).unsqueeze(0)
        heat_up = F.interpolate(
            heat_tensor,
            size=images[idx].shape[1:],
            mode='bilinear',
            align_corners=False
        ).squeeze(0).squeeze(0)
        heat_up = (heat_up - heat_up.min()) / (heat_up.max() - heat_up.min() + 1e-6)

        img = images[idx]
        mean = test_image_mean.to(img.dtype)
        std = test_image_std.to(img.dtype)
        img_denorm = (img * std + mean).clamp(0, 1)

        overlay = img_denorm.clone()
        overlay[0] = torch.clamp(overlay[0] + alpha * heat_up, 0, 1)

        region_overlay = build_region_overlay(
            img_denorm,
            region_logits,
            region_weights,
            save_dir,
            dataset_key,
            idx,
        )

        panels = [img_denorm, overlay]
        if test_enable_head_vis:
            panels.append(region_overlay)
        concat = torch.cat(panels, dim=2)
        concat_np = (concat.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

        file_base = image_paths[idx] if image_paths else f'sample_{test_gate_vis_saved}.png'
        file_base = os.path.basename(file_base)
        if not file_base.lower().endswith('.png'):
            file_base = f"{file_base}.png"
        save_path = os.path.join(save_dir, f"{test_gate_vis_saved:03d}_{file_base}")
        Image.fromarray(concat_np).save(save_path)
        test_gate_vis_saved += 1


def overlay_coloured_mask(base_bgr: np.ndarray, mask: np.ndarray, colour, alpha: float = 0.45):
    if mask.max() > 0:
        norm_mask = np.clip(mask / mask.max(), 0.0, 1.0)
    else:
        norm_mask = mask
    colour_layer = np.zeros_like(base_bgr, dtype=np.float32)
    colour_layer[:, :] = np.array(colour, dtype=np.float32)
    overlay = (norm_mask[..., None] * colour_layer).astype(np.uint8)
    return cv2.addWeighted(base_bgr, 1 - alpha, overlay, alpha, 0)


def add_label(image: np.ndarray, text: str) -> np.ndarray:
    labelled = image.copy()
    cv2.putText(labelled, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return labelled


def tile_images(images, rows: int, cols: int, filler: np.ndarray) -> np.ndarray:
    h, w, c = filler.shape
    canvas = np.zeros((rows * h, cols * w, c), dtype=np.uint8)
    for idx in range(rows * cols):
        r = idx // cols
        c_idx = idx % cols
        y0, y1 = r * h, (r + 1) * h
        x0, x1 = c_idx * w, (c_idx + 1) * w
        canvas[y0:y1, x0:x1] = images[idx] if idx < len(images) else filler
    return canvas


def build_region_overlay(
    img_denorm: torch.Tensor,
    region_logits_tensor: torch.Tensor,
    region_weights_tensor: torch.Tensor,
    save_dir: str,
    dataset_key: str,
    sample_idx: int,
) -> torch.Tensor:
    if region_logits_tensor is None:
        return img_denorm

    region_map = region_logits_tensor[sample_idx].detach().unsqueeze(0)
    region_up = F.interpolate(
        region_map,
        size=img_denorm.shape[1:],
        mode='bilinear',
        align_corners=False,
    ).squeeze(0).cpu().numpy()

    region_weights = None
    if region_weights_tensor is not None:
        region_weights = region_weights_tensor[sample_idx].detach().cpu().numpy()

    base_bgr = (img_denorm.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    per_region_images = []
    combined = np.zeros_like(region_up[0])

    for region_idx, (name, colour) in enumerate(REGION_DISPLAY_INFO):
        if region_idx >= region_up.shape[0]:
            break
        mask = region_up[region_idx]
        mask_min, mask_max = mask.min(), mask.max()
        if mask_max - mask_min < 1e-6:
            mask_norm = np.zeros_like(mask)
        else:
            mask_norm = (mask - mask_min) / (mask_max - mask_min)
        combined += mask_norm
        label = name
        if region_weights is not None and region_idx < len(region_weights):
            label = f"{label} ({region_weights[region_idx]:.2f})"
        coloured = overlay_coloured_mask(base_bgr, mask_norm, colour, alpha=0.45)
        labelled = add_label(coloured, label)
        per_region_images.append(labelled)

    combined = combined / (combined.max() + 1e-6)
    combined_overlay = add_label(
        overlay_coloured_mask(base_bgr, combined, (0, 255, 0), alpha=0.35),
        "Predicted (weighted)",
    )

    filler = np.zeros_like(base_bgr, dtype=np.uint8)
    tiled = tile_images([combined_overlay] + per_region_images, 3, 3, filler)

    region_dir = os.path.join(save_dir, 'region_details')
    os.makedirs(region_dir, exist_ok=True)
    file_base = f"{dataset_key}_{test_gate_vis_saved:03d}.png"
    cv2.imwrite(os.path.join(region_dir, file_base), cv2.cvtColor(tiled, cv2.COLOR_BGR2RGB))

    tensor = torch.from_numpy(tiled.astype(np.float32) / 255.0).permute(2, 0, 1)
    tensor = F.interpolate(
        tensor.unsqueeze(0),
        size=img_denorm.shape[1:],
        mode='bilinear',
        align_corners=False,
    ).squeeze(0)
    return tensor.to(img_denorm.dtype)


def main():
    # parse options and load config
    with open(args.detector_path, 'r') as f:
        config = yaml.safe_load(f)

    # 日志初始化
    log_dir = config.get('log_dir', './logs/test')
    os.makedirs(log_dir, exist_ok=True)
    now = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    log_file = os.path.join(log_dir, f'test_{now}.log')
    logger = create_logger(log_file)
    logger.info(f"Test log will be saved to {log_file}")
    
    # 打印配置信息
    logger.info("=" * 60)
    logger.info("测试配置信息:")
    logger.info(f"模型权重路径: {args.weights_path}")
    logger.info(f"测试数据集: {config.get('test_dataset', 'Not specified')}")
    logger.info(f"评估指标: {config.get('metric_scoring', 'auc')}")
    logger.info("=" * 60)

    weights_path = None
    global test_gate_vis_limit, test_gate_output_dir, test_image_mean, test_image_std
    global test_enable_gate_vis, test_enable_head_vis
    test_gate_vis_limit = config.get('gate_vis_limit', 0)
    test_gate_output_dir = os.path.join(log_dir, 'mask_gate')
    os.makedirs(test_gate_output_dir, exist_ok=True)
    test_image_mean = torch.tensor(config['mean'], dtype=torch.float32).view(3, 1, 1)
    test_image_std = torch.tensor(config['std'], dtype=torch.float32).view(3, 1, 1)
    test_enable_gate_vis = config.get('enable_gate_vis', True)
    test_enable_head_vis = config.get('enable_head_vis', True)
    # If arguments are provided, they will overwrite the yaml settings
    if args.test_dataset:
        config['test_dataset'] = args.test_dataset
    if args.weights_path:
        config['weights_path'] = args.weights_path
        weights_path = args.weights_path
    
    # init seed
    init_seed(config)

    # set cudnn benchmark if needed
    if config['cudnn']:
        cudnn.benchmark = True

    # prepare the testing data loader
    test_data_loaders = prepare_testing_data(config)

    # prepare the model (detector)

    model = DS(clip_name=config['clip_model_name'],
               adapter_vit_name=config['vit_name'],
               num_quires=config['num_quires'],
               fusion_map=config['fusion_map'],
               mlp_dim=config['mlp_dim'],
               mlp_out_dim=config['mlp_out_dim'],
               head_num=config['head_num'],
               device=config['device'],
               diversity_loss_weight=config.get('diversity_loss_weight', 6.0),
               cls_loss_weight=config.get('cls_loss_weight', 10.0),
               l2_loss_weight=config.get('l2_loss_weight', 8.0),
               l3_loss_weight=config.get('l3_loss_weight', 6.0),
               attn_loss_weight=config.get('attn_loss_weight', 0.0),
               attn_bce_pos_weight=config.get('attn_bce_pos_weight', 1.0),
               attn_pos_penalty=config.get('attn_pos_penalty', 0.0),
               attn_neg_penalty=config.get('attn_neg_penalty', 0.0),
               loss_ablation_mode=config.get('loss_ablation_mode', 5),
               gba_scope=config.get('gba_scope', 'all'),
               attn_bias_scope=config.get('attn_bias_scope', 'all'))

    cam_obj = _build_cam(args, model, device)
    if cam_obj is not None:
        cam_dir = args.cam_output_dir
        if cam_dir == 'auto' or cam_dir is None:
            cam_dir = os.path.join(log_dir, f"cam_{now}")
        os.makedirs(cam_dir, exist_ok=True)
        model._cam_helper = {
            'cam': cam_obj,
            'output_dir': cam_dir,
            'target_mode': (None if args.cam_target is None else int(args.cam_target)),
            'mean': config['mean'],
            'std': config['std'],
        }
        logger.info(f"CAM outputs will be saved to {cam_dir}")
    else:
        model._cam_helper = None
    epoch = 0
    #weights_paths = [
    #                 '/data/cuixinjie/DsClip_L_V2/logs/ds_ _2024-09-25-14-26-04/test/avg/ckpt_best.pth',
    #                ]

    # 尝试从权重文件名中解析 epoch（更鲁棒地寻找数字段），然后加载 checkpoint
    epoch = 0
    if weights_path:
        try:
            basename = os.path.basename(weights_path)
            name_no_ext = os.path.splitext(basename)[0]
            parts = name_no_ext.split('_')
            # 从后向前查找第一个纯数字段作为 epoch
            for p in parts[::-1]:
                if p.isdigit():
                    epoch = int(p)
                    break
        except Exception:
            epoch = 0

    # 加载 checkpoint（支持多种 checkpoint dict 结构）
    if weights_path:
        try:
            ckpt = torch.load(weights_path, map_location=device)
            # 若 ckpt 是 dict，尝试寻找常见的键
            if isinstance(ckpt, dict):
                state = None
                for k in ('state_dict', 'model', 'net', 'model_state_dict'):
                    if k in ckpt:
                        state = ckpt[k]
                        break
                if state is None:
                    state = ckpt
                try:
                    model.load_state_dict(state, strict=False)
                except Exception:
                    # 最后尝试直接载入整个 ckpt（可能已经是 state_dict 格式）
                    model.load_state_dict(ckpt, strict=False)
            else:
                model.load_state_dict(ckpt, strict=False)
            model.to(device)
            logger.info(f'===> Load {weights_path} done!')
        except Exception as e:
            logger.error(f'Failed to load weights {weights_path}: {e}')
            raise

    # start testing
    save_mis_json = config.get('save_mis_json', False)
    best_metric = test_epoch(model, test_data_loaders, logger, save_mis_json=save_mis_json)

    # 记录最终测试结果汇总
    logger.info("=" * 60)
    logger.info("最终测试结果汇总:")
    for dataset_name, metrics in best_metric.items():
        logger.info(f"数据集 {dataset_name}:")
        for metric_name, metric_value in metrics.items():
            logger.info(f"  {metric_name}: {metric_value}")
    logger.info("=" * 60)

    logger.info('===> Test Done!')
    print('===> Test Done!')

if __name__ == '__main__':
    main()
