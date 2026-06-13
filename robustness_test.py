"""
Robustness evaluation entry point.

Runs the trained detector against the five DeeperForensics-style perturbations
(GaussianBlur, BlockWise, JPEGCompression, ChangeContrast, ChangeSaturation),
each at five intensity levels (0..4 where 0 == clean), and reports per-dataset
AUC plus the average. Output:
    * Detailed per-(dataset, perturbation, level) AUC log
    * CSV files under <log_dir>/robustness_<timestamp>/
        - <dataset>.csv : rows = perturbation type, cols = level 0..4
        - avg.csv       : average AUC across all evaluated datasets

Run example::

    python robustness_test.py \
        --detector_path ./config/test.yaml \
        --weights_path ./logs/.../ckpt_best.pth \
        --test_dataset Celeb-DF-v2 DFDCP

The script reuses the exact data loading / inference path of ``test.py`` so the
clean-image (level 0) AUC reproduces the standard test result.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import os
import random
import yaml

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.utils.data
from tqdm import tqdm

from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from dataset.perturbations import PERTURBATION_TYPES, PERTURBATION_LEVELS
from logger import create_logger
from model.ds import DS
from trainer.metrics.utils import get_test_metrics


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description='Robustness evaluation (5 perturbations x 5 levels).')
    parser.add_argument('--detector_path', type=str,
                        default='/data/cuixinjie/FA/config/test.yaml',
                        help='Path to the detector YAML config.')
    parser.add_argument('--weights_path', type=str,
                        default='/data/cuixinjie/DsClip_L_V2/logs/ds_ _2024-09-25-14-26-04/test/avg/ckpt_best.pth',
                        help='Trained checkpoint to evaluate.')
    parser.add_argument('--test_dataset', nargs='+', default=None,
                        help='Override list of test datasets (defaults to YAML setting).')
    parser.add_argument('--perturbation_types', nargs='+', default=None,
                        choices=PERTURBATION_TYPES,
                        help='Subset of perturbations to evaluate (default: all five).')
    parser.add_argument('--levels', nargs='+', type=int, default=None,
                        help='Subset of levels in [0,4] to evaluate (default: 0..4).')
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers (largely mirrors test.py to keep behaviour identical)
# ---------------------------------------------------------------------------
def init_seed(config):
    if config.get('manualSeed') is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    np.random.seed(config['manualSeed'])
    torch.manual_seed(config['manualSeed'])
    if config.get('cuda'):
        torch.cuda.manual_seed_all(config['manualSeed'])


def build_test_loader(config, dataset_name):
    sub_cfg = config.copy()
    sub_cfg['test_dataset'] = dataset_name
    test_set = DeepfakeAbstractBaseDataset(config=sub_cfg, mode='test')
    return torch.utils.data.DataLoader(
        dataset=test_set,
        batch_size=sub_cfg['test_batchSize'],
        shuffle=False,
        num_workers=int(sub_cfg['workers']),
        collate_fn=test_set.collate_fn,
        drop_last=False,
    )


@torch.no_grad()
def inference(model, data_dict):
    return model(data_dict, inference=True)


def evaluate_loader(model, loader, device, desc):
    pred_list, label_list, path_list = [], [], []
    for data_dict in tqdm(loader, total=len(loader), desc=desc, leave=False):
        label = torch.where(data_dict['label'] != 0, 1, 0)
        data_dict['image'] = data_dict['image'].to(device)
        data_dict['label'] = label.to(device)
        if data_dict.get('mask') is not None:
            data_dict['mask'] = data_dict['mask'].to(device)
        if data_dict.get('landmark') is not None:
            data_dict['landmark'] = data_dict['landmark'].to(device)
        predictions = inference(model, data_dict)
        pred_list += list(predictions['prob'].cpu().detach().numpy())
        label_list += list(data_dict['label'].cpu().detach().numpy())
        batch_paths = data_dict.get('image_paths') or []
        path_list += [str(p) for p in batch_paths]
    return np.array(pred_list), np.array(label_list), path_list


def build_model(config, device, weights_path, logger):
    model = DS(
        clip_name=config['clip_model_name'],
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
        attn_bias_scope=config.get('attn_bias_scope', 'all'),
    )
    if weights_path:
        ckpt = torch.load(weights_path, map_location=device)
        if isinstance(ckpt, dict):
            state = None
            for key in ('state_dict', 'model', 'net', 'model_state_dict'):
                if key in ckpt:
                    state = ckpt[key]
                    break
            if state is None:
                state = ckpt
        else:
            state = ckpt
        model.load_state_dict(state, strict=False)
        logger.info(f'===> Loaded weights from {weights_path}')
    model.to(device)
    model.eval()
    return model


def write_csv(path, header_levels, rows):
    """rows: list of (perturbation_name, [auc_lvl0, auc_lvl1, ...])."""
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Perturbation'] + [f'level_{lvl}' for lvl in header_levels])
        for name, values in rows:
            writer.writerow([name] + [f'{v:.4f}' if v is not None and not np.isnan(v) else 'nan'
                                       for v in values])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    with open(args.detector_path, 'r') as f:
        config = yaml.safe_load(f)

    if args.test_dataset:
        config['test_dataset'] = args.test_dataset
    if args.weights_path:
        config['weights_path'] = args.weights_path

    perturbation_types = args.perturbation_types or PERTURBATION_TYPES
    levels = sorted(set(args.levels)) if args.levels else PERTURBATION_LEVELS
    for lvl in levels:
        if lvl not in PERTURBATION_LEVELS:
            raise ValueError(f'level {lvl} out of range, must be one of {PERTURBATION_LEVELS}')

    # Logger / output dir
    log_root = config.get('log_dir', './logs/test')
    now = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    out_dir = os.path.join(log_root, f'robustness_{now}')
    os.makedirs(out_dir, exist_ok=True)
    log_file = os.path.join(out_dir, 'robustness.log')
    logger = create_logger(log_file)
    logger.info('=' * 70)
    logger.info('Robustness evaluation')
    logger.info(f'  weights         : {args.weights_path}')
    logger.info(f'  test datasets   : {config["test_dataset"]}')
    logger.info(f'  perturbations   : {perturbation_types}')
    logger.info(f'  levels          : {levels}')
    logger.info(f'  output dir      : {out_dir}')
    logger.info('=' * 70)

    # Disable any heavy visualisations from the regular test pipeline.
    config['enable_gate_vis'] = False
    config['enable_head_vis'] = False
    config['enable_region_vis'] = False
    config['gate_vis_limit'] = 0
    config['region_vis_limit'] = 0
    config['save_mis_json'] = False

    init_seed(config)
    if config.get('cudnn'):
        cudnn.benchmark = True

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(config, device, args.weights_path, logger)

    # results[dataset][ptype][level] = auc
    results = {ds: {pt: {lvl: float('nan') for lvl in levels}
                    for pt in perturbation_types}
               for ds in config['test_dataset']}

    for dataset_name in config['test_dataset']:
        logger.info(f'>>> dataset: {dataset_name}')
        for ptype in perturbation_types:
            for lvl in levels:
                run_cfg = config.copy()
                run_cfg['perturbation'] = {'type': ptype, 'level': lvl}
                loader = build_test_loader(run_cfg, dataset_name)
                desc = f'{dataset_name} | {ptype} | lvl={lvl}'
                preds, labels, paths = evaluate_loader(model, loader, device, desc)
                metrics = get_test_metrics(y_pred=preds, y_true=labels, img_names=paths)
                auc = float(metrics.get('auc', float('nan')))
                results[dataset_name][ptype][lvl] = auc
                logger.info(f'  {ptype:<18s} level={lvl}  AUC={auc:.4f}'
                            f'  video_AUC={metrics.get("video_auc", float("nan")):.4f}')

    # ------------------------------------------------------------------
    # Persist results: per-dataset CSV + average CSV
    # ------------------------------------------------------------------
    for dataset_name in config['test_dataset']:
        rows = [(pt, [results[dataset_name][pt][lvl] for lvl in levels])
                for pt in perturbation_types]
        # Append an "Avg." row (mean across perturbations at each level).
        avg_per_level = []
        for col_idx, _ in enumerate(levels):
            col_vals = [r[1][col_idx] for r in rows
                        if not np.isnan(r[1][col_idx])]
            avg_per_level.append(float(np.mean(col_vals)) if col_vals else float('nan'))
        rows.append(('Avg.', avg_per_level))
        csv_path = os.path.join(out_dir, f'{dataset_name}.csv')
        write_csv(csv_path, levels, rows)
        logger.info(f'Saved per-dataset robustness table -> {csv_path}')

    # Average over datasets (matches the "Avg." subplot in the figure).
    avg_rows = []
    for ptype in perturbation_types:
        per_level = []
        for lvl in levels:
            vals = [results[ds][ptype][lvl] for ds in config['test_dataset']
                    if not np.isnan(results[ds][ptype][lvl])]
            per_level.append(float(np.mean(vals)) if vals else float('nan'))
        avg_rows.append((ptype, per_level))
    grand_avg = []
    for col_idx, _ in enumerate(levels):
        col_vals = [row[1][col_idx] for row in avg_rows
                    if not np.isnan(row[1][col_idx])]
        grand_avg.append(float(np.mean(col_vals)) if col_vals else float('nan'))
    avg_rows.append(('Avg.', grand_avg))
    avg_path = os.path.join(out_dir, 'avg.csv')
    write_csv(avg_path, levels, avg_rows)
    logger.info(f'Saved cross-dataset average robustness table -> {avg_path}')

    # Pretty summary print
    logger.info('=' * 70)
    logger.info('Cross-dataset average AUC (rows: perturbation, cols: level)')
    header = '  {:<18s}'.format('') + ''.join(f'  lvl{lvl}'.ljust(10) for lvl in levels)
    logger.info(header)
    for name, vals in avg_rows:
        line = '  {:<18s}'.format(name) + ''.join(
            f'  {v:.4f}'.ljust(10) if not np.isnan(v) else '   nan    '
            for v in vals
        )
        logger.info(line)
    logger.info('=' * 70)
    logger.info('===> Robustness evaluation done.')


if __name__ == '__main__':
    main()
