import os
import sys
current_file_path = os.path.abspath(__file__)
parent_dir = os.path.dirname(os.path.dirname(current_file_path))
project_root_dir = os.path.dirname(parent_dir)
sys.path.append(parent_dir)
sys.path.append(project_root_dir)

import pickle
import datetime
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from metrics.base_metrics_class import Recorder
from torch.optim.swa_utils import AveragedModel
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from trainer.metrics.utils import get_test_metrics
from torch.nn import DataParallel
from PIL import Image
from typing import Optional, Tuple, List
import cv2
import math
FFpp_pool = ['FaceForensics++', ]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


def overlay_coloured_mask(base_bgr: np.ndarray, mask: np.ndarray, colour: Tuple[int, int, int], alpha: float = 0.45):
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


def tile_images(images: List[np.ndarray], rows: int, cols: int, filler: np.ndarray) -> np.ndarray:
    h, w, c = filler.shape
    canvas = np.zeros((rows * h, cols * w, c), dtype=np.uint8)
    for idx in range(rows * cols):
        r = idx // cols
        c_idx = idx % cols
        y0, y1 = r * h, (r + 1) * h
        x0, x1 = c_idx * w, (c_idx + 1) * w
        canvas[y0:y1, x0:x1] = images[idx] if idx < len(images) else filler
    return canvas


class Trainer(object):
    def __init__(
            self,
            config,
            model,
            optimizer,
            scheduler,
            logger,
            metric_scoring='auc',
            time_now=datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S'),
            swa_model=None
    ):
        # check if all the necessary components are implemented
        if config is None or model is None or optimizer is None or logger is None:
            raise ValueError("config, model, optimizier, logger, and tensorboard writer must be implemented")

        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.swa_model = swa_model
        self.writers = {}  # dict to maintain different tensorboard writers for each dataset and metric
        self.logger = logger
        self.metric_scoring = metric_scoring
        # maintain the best metric of all epochs
        self.best_metrics_all_time = defaultdict(
            lambda: defaultdict(lambda: float('-inf')
            if self.metric_scoring != 'eer' else float('inf'))
        )
        self.saved_region_vis = 0
        self.region_vis_limit = self.config.get('region_vis_limit', 0)
        self.image_mean = torch.tensor(self.config['mean'], dtype=torch.float32).view(3, 1, 1)
        self.image_std = torch.tensor(self.config['std'], dtype=torch.float32).view(3, 1, 1)
        self.enable_region_vis = self.config.get('enable_region_vis', True)
        self.visualize_region_mask_flag = self.enable_region_vis and self.region_vis_limit > 0
        self.saved_gate_vis = defaultdict(lambda: defaultdict(int))
        self.processed_gate_samples = defaultdict(lambda: defaultdict(int))
        self.enable_gate_vis = self.config.get('enable_gate_vis', True)
        self.gate_vis_limit = self.config.get('gate_vis_limit', 0)
        self.saved_head_vis = 0
        self.head_vis_limit = self.config.get('head_vis_limit', 0)
        self.head_vis_dir = self.config.get('head_vis_dir')
        self.enable_head_vis = self.config.get('enable_head_vis', True)
        self.enable_train_iter_vis = self.config.get('enable_train_iter_vis', False)
        self.train_iter_vis_limit = self.config.get('train_iter_vis_limit', 0)
        self.train_iter_vis_dir = self.config.get('train_iter_vis_dir')
        self.saved_train_iter_vis = defaultdict(int)
        self.train_gate_skip_ratio = self.config.get('train_gate_skip_ratio', 0.04)
        self.train_dataset_total = None
        
        # early stopping configuration
        self.early_stop_enabled = config.get('early_stop', {}).get('enabled', False)
        self.early_stop_patience = config.get('early_stop', {}).get('patience', 5)
        self.early_stop_min_delta = config.get('early_stop', {}).get('min_delta', 0.001)
        self.early_stop_counter = 0
        self.early_stop_best_metric = float('-inf') if self.metric_scoring != 'eer' else float('inf')
        self.early_stop = False
        self.speed_up()  # move model to GPU

        # get current time
        self.timenow = time_now
        # create directory path
        if 'task_target' not in config:
            self.log_dir = os.path.join(
                self.config['log_dir'],
                self.config['model_name'] + '_' + self.timenow
            )
        else:
            task_str = f"_{config['task_target']}" if config['task_target'] is not None else ""
            self.log_dir = os.path.join(
                self.config['log_dir'],
                self.config['model_name'] + task_str + '_' + self.timenow
            )
        os.makedirs(self.log_dir, exist_ok=True)

    def get_writer(self, phase, dataset_key, metric_key):
        writer_key = f"{phase}-{dataset_key}-{metric_key}"
        if writer_key not in self.writers:
            # update directory path
            writer_path = os.path.join(
                self.log_dir,
                phase,
                dataset_key,
                metric_key,
                "metric_board"
            )
            os.makedirs(writer_path, exist_ok=True)
            # update writers dictionary
            self.writers[writer_key] = SummaryWriter(writer_path)
        return self.writers[writer_key]

    def speed_up(self):
        self.model.to(device)
        self.model.device = device
        #self.model = DataParallel(self.model,device_ids=[0,1])

        if self.config['ddp'] == True:
            num_gpus = torch.cuda.device_count()
            print(f'avai gpus: {num_gpus}')
            # local_rank=[i for i in range(0,num_gpus)]
            self.model = DDP(self.model, device_ids=[self.config['local_rank']], find_unused_parameters=True,
                             output_device=self.config['local_rank'])
            # self.optimizer =  nn.DataParallel(self.optimizer, device_ids=[int(os.environ['LOCAL_RANK'])])


    def DP_speed_up(self):
        self.model.device = device
        self.model.to(device)
        self.model = DataParallel(self.model,device_ids=[0,1])


    def setTrain(self):
        self.model.train()
        self.train = True

    def setEval(self):
        self.model.eval()
        self.train = False

    def load_ckpt(self, model_path):
        if os.path.isfile(model_path):
            saved = torch.load(model_path, map_location='cpu')
            suffix = model_path.split('.')[-1]
            if suffix == 'p':
                self.model.load_state_dict(saved.state_dict())
            else:
                self.model.load_state_dict(saved)
            self.logger.info('Model found in {}'.format(model_path))
        else:
            raise NotImplementedError(
                "=> no model found at '{}'".format(model_path))

    def save_ckpt(self, phase, dataset_key, ckpt_info=None):
        save_dir = os.path.join(self.log_dir, phase, dataset_key)
        os.makedirs(save_dir, exist_ok=True)
        ckpt_name = f"ckpt_best.pth"
        save_path = os.path.join(save_dir, ckpt_name)
        if self.config['ddp'] == True:
            torch.save(self.model.state_dict(), save_path)
        else:
            if 'svdd' in self.config['model_name']:
                torch.save({'R': self.model.R,
                            'c': self.model.c,
                            'state_dict': self.model.state_dict(), }, save_path)
            else:
                torch.save(self.model.state_dict(), save_path)
        self.logger.info(f"Checkpoint saved to {save_path}, current ckpt is {ckpt_info}")

    def save_swa_ckpt(self):
        save_dir = self.log_dir
        os.makedirs(save_dir, exist_ok=True)
        ckpt_name = f"swa.pth"
        save_path = os.path.join(save_dir, ckpt_name)
        torch.save(self.swa_model.state_dict(), save_path)
        self.logger.info(f"SWA Checkpoint saved to {save_path}")

    def save_feat(self, phase, fea, dataset_key):
        save_dir = os.path.join(self.log_dir, phase, dataset_key)
        os.makedirs(save_dir, exist_ok=True)
        features = fea
        feat_name = f"feat_best.npy"
        save_path = os.path.join(save_dir, feat_name)
        np.save(save_path, features)
        self.logger.info(f"Feature saved to {save_path}")

    def save_data_dict(self, phase, data_dict, dataset_key):
        save_dir = os.path.join(self.log_dir, phase, dataset_key)
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, f'data_dict_{phase}.pickle')
        with open(file_path, 'wb') as file:
            pickle.dump(data_dict, file)
        self.logger.info(f"data_dict saved to {file_path}")

    def save_metrics(self, phase, metric_one_dataset, dataset_key):
        save_dir = os.path.join(self.log_dir, phase, dataset_key)
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, 'metric_dict_best.pickle')
        with open(file_path, 'wb') as file:
            pickle.dump(metric_one_dataset, file)
        self.logger.info(f"Metrics saved to {file_path}")

    def train_step(self, data_dict):
        if self.config['optimizer']['type'] == 'sam':
            for i in range(2):
                predictions = self.model(data_dict)
                losses = self.model.get_losses(data_dict, predictions)
                if i == 0:
                    pred_first = predictions
                    losses_first = losses
                self.optimizer.zero_grad()
                losses['overall'].backward()
                if i == 0:
                    self.optimizer.first_step(zero_grad=True)
                else:
                    self.optimizer.second_step(zero_grad=True)
            return losses_first, pred_first
        else:
            self.optimizer.zero_grad()
            predictions = self.model(data_dict)
            if type(self.model) is DDP:
                losses = self.model.module.get_losses(data_dict, predictions)
            else:
                losses = self.model.get_losses(data_dict, predictions)
            #self.optimizer.zero_grad()
            losses['overall'].backward()
            self.optimizer.step()

            return losses, predictions

    def _visualize_heads(
        self,
        img_denorm: torch.Tensor,
        region_masks_tensor: Optional[torch.Tensor],
        mask_weights: torch.Tensor,
        sample_idx: int,
        phase: str,
        dataset_key: str,
        image_paths: List[str],
    ) -> torch.Tensor:
        if (
            region_masks_tensor is None
            or self.head_vis_limit <= 0
            or self.saved_head_vis >= self.head_vis_limit
            or not self.enable_head_vis
        ):
            return img_denorm

        target_dir = self.head_vis_dir or os.path.join(self.log_dir, phase, dataset_key, 'head_attn')
        os.makedirs(target_dir, exist_ok=True)

        region_masks = region_masks_tensor.detach().cpu()[sample_idx].float()
        resolution = img_denorm.shape[1:]
        upsampled = F.interpolate(
            region_masks.unsqueeze(0),
            size=resolution,
            mode='bilinear',
            align_corners=False,
        ).squeeze(0).numpy()  # [8,H,W]

        weights = mask_weights[sample_idx].detach().cpu().numpy()
        base_bgr = (img_denorm.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

        per_head_images = []
        combined = np.zeros_like(upsampled[0])
        for head_idx, (name, colour) in enumerate(REGION_DISPLAY_INFO):
            if head_idx >= upsampled.shape[0] or head_idx >= weights.shape[0]:
                break
            weight = weights[head_idx]
            mask = upsampled[head_idx]
            mask_norm = (mask - mask.min()) / (mask.max() - mask.min() + 1e-6)
            coloured = overlay_coloured_mask(base_bgr, mask_norm, colour, alpha=0.45)
            labelled = add_label(coloured, f"H{head_idx + 1}:{name} ({weight:.2f})")
            per_head_images.append(labelled)
            combined += weight * mask_norm

        combined = (combined - combined.min()) / (combined.max() - combined.min() + 1e-6)
        combined_overlay = add_label(
            overlay_coloured_mask(base_bgr, combined, (0, 255, 0), alpha=0.35),
            "Combined (weighted)",
        )

        filler = np.zeros_like(base_bgr, dtype=np.uint8)
        tiled = tile_images([combined_overlay] + per_head_images, 3, 4, filler)

        file_base = image_paths[sample_idx] if image_paths else f'sample_{self.saved_head_vis}.png'
        file_base = os.path.basename(file_base)
        if not file_base.lower().endswith('.png'):
            file_base = f"{file_base}.png"
        save_path = os.path.join(target_dir, f"{self.saved_head_vis:03d}_{file_base}")
        cv2.imwrite(save_path, cv2.cvtColor(tiled, cv2.COLOR_BGR2RGB))
        self.saved_head_vis += 1

        combined_tensor = torch.from_numpy(combined_overlay.astype(np.float32) / 255.0).permute(2, 0, 1)
        return combined_tensor.to(img_denorm.dtype)

    def _visualize_region_logits(
        self,
        img_denorm: torch.Tensor,
        region_logits_tensor: Optional[torch.Tensor],
        region_weights_tensor: Optional[torch.Tensor],
        save_dir: str,
        phase: str,
        dataset_key: str,
        vis_index: int,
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
                mask_norm = (mask - mask.min()) / (mask.max() - mask.min() + 1e-6)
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
        file_base = f"{phase}_{dataset_key}_{vis_index:03d}.png"
        cv2.imwrite(os.path.join(region_dir, file_base), cv2.cvtColor(tiled, cv2.COLOR_BGR2RGB))

        tensor = torch.from_numpy(tiled.astype(np.float32) / 255.0).permute(2, 0, 1)
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=img_denorm.shape[1:],
            mode='bilinear',
            align_corners=False,
        ).squeeze(0)
        return tensor.to(img_denorm.dtype)

    def train_epoch(
            self,
            epoch,
            train_data_loader,
            test_data_loaders=None,
    ):

        self.logger.info("===> Epoch[{}] start!".format(epoch))
        self.train_dataset_total = len(train_data_loader.dataset)
        self.processed_gate_samples['train'] = defaultdict(int)
        self.saved_gate_vis['train'] = defaultdict(int)

        if epoch >= 3:
            times_per_epoch = 1
        else:
            times_per_epoch = 100  # 前3轮每轮测试10次


        test_step = len(train_data_loader) // times_per_epoch
        step_cnt = epoch * len(train_data_loader)

        # define training recorder
        train_recorder_loss = defaultdict(Recorder)
        train_recorder_metric = defaultdict(Recorder)

        for iteration, data_dict in tqdm(enumerate(train_data_loader), total=len(train_data_loader)):

            self.setTrain()
            if self.visualize_region_mask_flag:
                self.maybe_visualize_region_mask(data_dict)
            for key in data_dict.keys():
                if data_dict[key] != None and key != 'name' and key != 'image_paths':
                    if hasattr(data_dict[key], 'to'):
                        data_dict[key] = data_dict[key].to(device)

            losses, predictions = self.train_step(data_dict)
            global_step = epoch * len(train_data_loader) + iteration
            self.maybe_visualize_train_iter(predictions, data_dict, global_step)
            if 'SWA' in self.config and self.config['SWA'] and epoch > self.config['swa_start']:
                self.swa_model.update_parameters(self.model)

            if self.enable_gate_vis:
                train_dataset_key = ','.join(self.config.get('train_dataset', ['train']))
                self.maybe_visualize_gate_map(predictions, data_dict, train_dataset_key, 'train')

            if type(self.model) is DDP:
                batch_metrics = self.model.module.get_train_metrics(data_dict, predictions)
            else:
                batch_metrics = self.model.get_train_metrics(data_dict, predictions)

            for name, value in batch_metrics.items():
                train_recorder_metric[name].update(value)
            ## store loss
            for name, value in losses.items():
                train_recorder_loss[name].update(value)

            # run tensorboard to visualize the training process
            if iteration % 300 == 0:
                if 'SWA' in self.config and self.config['SWA'] and (epoch > self.config['swa_start'] or self.config['dry_run']):
                    self.scheduler.step()
                # info for loss
                step_cnt_current = epoch * len(train_data_loader) + iteration
                loss_str = f"Iter: {step_cnt_current}    "
                for k, v in train_recorder_loss.items():
                    v_avg = v.average()
                    if v_avg == None:
                        loss_str += f"training-loss, {k}: not calculated"
                        continue
                    loss_str += f"training-loss, {k}: {v_avg}    "
                    # tensorboard-1. loss
                    writer = self.get_writer('train', ','.join(self.config['train_dataset']), k)
                    writer.add_scalar(f'train_loss/{k}', v_avg, global_step=step_cnt_current)
                self.logger.info(loss_str)
                # info for metric
                metric_str = f"Iter: {step_cnt_current}    "
                for k, v in train_recorder_metric.items():
                    v_avg = v.average()
                    if v_avg == None:
                        metric_str += f"training-metric, {k}: not calculated    "
                        continue
                    metric_str += f"training-metric, {k}: {v_avg}    "
                    # tensorboard-2. metric
                    writer = self.get_writer('train', ','.join(self.config['train_dataset']), k)
                    writer.add_scalar(f'train_metric/{k}', v_avg, global_step=step_cnt_current)
                self.logger.info(metric_str)

                # clear recorder.
                # Note we only consider the current 300 samples for computing batch-level loss/metric
                for name, recorder in train_recorder_loss.items():  # clear loss recorder
                    recorder.clear()
                for name, recorder in train_recorder_metric.items():  # clear metric recorder
                    recorder.clear()

            # run test
            if (step_cnt + 1) % test_step == 0:
                if test_data_loaders is not None :
                    self.logger.info("===> Test start!")
                    test_best_metric = self.test_epoch(
                        epoch,
                        iteration,
                        test_data_loaders,
                        step_cnt,
                    )

                    # total_end_time = time.time()
            # total_elapsed_time = total_end_time - total_start_time
            # print("总花费的时间: {:.2f} 秒".format(total_elapsed_time))
            step_cnt += 1
        return test_best_metric

    def maybe_visualize_region_mask(self, data_dict):
        if (not self.enable_region_vis
                or self.region_vis_limit <= 0
                or self.saved_region_vis >= self.region_vis_limit):
            return
        if 'region_mask' not in data_dict or data_dict['region_mask'] is None:
            return
        if self.config.get('ddp') and dist.is_available() and dist.is_initialized():
            if dist.get_rank() != 0:
                return

        images = data_dict.get('image')
        region_masks = data_dict.get('region_mask')
        image_paths = data_dict.get('image_paths', [])
        if images is None or region_masks is None:
            return

        img_dir = os.path.join(self.log_dir, 'img')
        os.makedirs(img_dir, exist_ok=True)
        batch_size = images.shape[0]
        for idx in range(batch_size):
            if self.saved_region_vis >= self.region_vis_limit:
                break
            img = images[idx].detach().cpu()
            mask = region_masks[idx].detach().cpu().float()

            mean = self.image_mean.to(img.dtype)
            std = self.image_std.to(img.dtype)
            img_denorm = (img * std + mean).clamp(0, 1)

            mask_tensor = mask.unsqueeze(0)
            mask_up = F.interpolate(
                mask_tensor,
                size=img_denorm.shape[1:],
                mode='bilinear',
                align_corners=False
            )
            mask_sum = mask_up.sum(dim=1, keepdim=True)
            max_val = mask_sum.max()
            if max_val > 0:
                mask_norm = mask_sum / max_val
            else:
                mask_norm = mask_sum

            heatmap = torch.zeros_like(img_denorm)
            heatmap[0] = mask_norm.squeeze(0)
            alpha = 0.5
            overlay = (1 - alpha) * img_denorm + alpha * heatmap

            image_np = (img_denorm.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            overlay_np = (overlay.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            concat = np.concatenate([image_np, overlay_np], axis=1)

            file_base = os.path.basename(image_paths[idx]) if image_paths else f'sample_{self.saved_region_vis}.png'
            if not file_base.lower().endswith('.png'):
                file_base = f"{file_base}.png"
            save_path = os.path.join(img_dir, f"{self.saved_region_vis:03d}_{file_base}")
            Image.fromarray(concat).save(save_path)

            self.saved_region_vis += 1

    def maybe_visualize_gate_map(self, predictions, data_dict, dataset_key, phase):
        if not self.enable_gate_vis:
            return
        if phase != 'train' and self.gate_vis_limit <= 0:
            return
        if 'gate_map' not in predictions or predictions['gate_map'] is None:
            return
        mask_weights_history = predictions.get('mask_weights', [])
        if not mask_weights_history:
            return
        final_mask_weights = mask_weights_history[-1].detach().cpu()
        if self.config.get('ddp') and dist.is_available() and dist.is_initialized():
            if dist.get_rank() != 0:
                return

        gate_map = predictions['gate_map'].detach().cpu()
        images = data_dict['image'].detach().cpu()
        region_logits = predictions.get('region_logits')
        region_weights = predictions.get('region_weights')
        combined_masks = data_dict.get('combined_mask')
        image_paths = data_dict.get('image_paths', [])

        effective_limit = float('inf')
        if phase != 'train' and self.gate_vis_limit > 0:
            effective_limit = self.gate_vis_limit
            current_saved = self.saved_gate_vis[phase][dataset_key]
            if current_saved >= effective_limit:
                return

        gate_dir = os.path.join(self.log_dir, phase, dataset_key, 'mask_gate')
        os.makedirs(gate_dir, exist_ok=True)

        alpha = 0.5
        batch_size = gate_map.shape[0]
        processed_before = self.processed_gate_samples[phase][dataset_key]
        total_count = self.train_dataset_total if phase == 'train' else None
        skip_threshold = 0
        if phase == 'train' and total_count is not None and self.train_gate_skip_ratio > 0:
            skip_threshold = math.ceil(total_count * self.train_gate_skip_ratio)
        for idx in range(batch_size):
            global_idx = processed_before + idx
            if phase == 'train' and global_idx < skip_threshold:
                continue
            current_saved = self.saved_gate_vis[phase][dataset_key]
            if current_saved >= effective_limit:
                break

            heat = gate_map[idx]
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
            mean = self.image_mean.to(img.dtype)
            std = self.image_std.to(img.dtype)
            img_denorm = (img * std + mean).clamp(0, 1)

            overlay = img_denorm.clone()
            overlay[0] = torch.clamp(overlay[0] + alpha * heat_up, 0, 1)

            head_overlay = self._visualize_heads(
                img_denorm,
                data_dict.get('region_mask'),
                final_mask_weights,
                idx,
                phase,
                dataset_key,
                image_paths,
            )

            region_overlay = self._visualize_region_logits(
                img_denorm,
                region_logits,
                region_weights,
                gate_dir,
                phase,
                dataset_key,
                current_saved,
                idx,
            )

            panels = [img_denorm, overlay, head_overlay, region_overlay]

            if combined_masks is not None:
                gt = combined_masks[idx].detach().cpu()
                if gt.dim() == 3:
                    gt = gt.squeeze(0)
                gt_tensor = gt.unsqueeze(0).unsqueeze(0).float()
                gt_up = F.interpolate(
                    gt_tensor,
                    size=img_denorm.shape[1:],
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0).squeeze(0)
                gt_overlay = img_denorm.clone()
                gt_overlay[1] = torch.clamp(gt_overlay[1] + alpha * gt_up, 0, 1)
                panels.append(gt_overlay)

            concat = torch.cat(panels, dim=2)
            concat_np = (concat.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

            file_base = image_paths[idx] if image_paths else f'sample_{current_saved}.png'
            file_base = os.path.basename(file_base)
            if not file_base.lower().endswith('.png'):
                file_base = f"{file_base}.png"
            save_path = os.path.join(gate_dir, f"{current_saved:03d}_{file_base}")
            Image.fromarray(concat_np).save(save_path)

            self.saved_gate_vis[phase][dataset_key] = current_saved + 1

        self.processed_gate_samples[phase][dataset_key] += batch_size

    def maybe_visualize_train_iter(self, predictions, data_dict, iteration):
        if (not self.enable_train_iter_vis) or self.train_iter_vis_limit <= 0:
            return
        saved = self.saved_train_iter_vis.get(iteration, 0)
        if saved >= self.train_iter_vis_limit:
            return

        gate_map = predictions.get('gate_map')
        final_mask_weights = predictions.get('final_mask_weights')
        combined_masks = data_dict.get('combined_mask')
        if gate_map is None or final_mask_weights is None or combined_masks is None:
            return

        images = data_dict['image'].detach().cpu()
        mean = self.image_mean
        std = self.image_std
        weights = final_mask_weights.detach().unsqueeze(-1).unsqueeze(-1)
        attn_logits = (gate_map.detach() * weights).sum(dim=1, keepdim=True)
        attn_prob = torch.sigmoid(attn_logits).cpu()

        base_dir = self.train_iter_vis_dir or os.path.join(self.log_dir, 'train', 'attn_gt_vis')
        iter_dir = os.path.join(base_dir, f"iter_{iteration:06d}")
        os.makedirs(iter_dir, exist_ok=True)

        batch_size = images.shape[0]
        for idx in range(batch_size):
            if saved >= self.train_iter_vis_limit:
                break

            img = images[idx]
            img_denorm = (img * std + mean).clamp(0, 1)

            attn_map = attn_prob[idx]
            attn_up = F.interpolate(
                attn_map.unsqueeze(0),
                size=img_denorm.shape[1:],
                mode='bilinear',
                align_corners=False,
            ).squeeze(0).squeeze(0)

            gt = combined_masks[idx]
            if gt.dim() == 3:
                gt = gt.squeeze(0)
            gt_tensor = gt.unsqueeze(0).unsqueeze(0).float().detach().cpu()
            gt_up = F.interpolate(
                gt_tensor,
                size=img_denorm.shape[1:],
                mode='nearest'
            ).squeeze(0).squeeze(0)

            attn_overlay = img_denorm.clone()
            attn_overlay[0] = torch.clamp(attn_overlay[0] + 0.5 * attn_up, 0, 1)

            gt_overlay = img_denorm.clone()
            gt_overlay[1] = torch.clamp(gt_overlay[1] + 0.5 * gt_up, 0, 1)

            concat = torch.cat([img_denorm, attn_overlay, gt_overlay], dim=2)
            concat_np = (concat.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

            image_paths = data_dict.get('image_paths', [])
            file_base = image_paths[idx] if image_paths else f'sample_{saved}.png'
            file_base = os.path.basename(file_base)
            if not file_base.lower().endswith('.png'):
                file_base = f"{file_base}.png"
            save_path = os.path.join(iter_dir, f"{saved:03d}_{file_base}")
            Image.fromarray(concat_np).save(save_path)

            saved += 1

        self.saved_train_iter_vis[iteration] = saved

    def get_respect_acc(self, prob, label):
        pred = np.where(prob > 0.5, 1, 0)
        judge = (pred == label)
        zero_num = len(label) - np.count_nonzero(label)
        acc_fake = np.count_nonzero(judge[zero_num:]) / len(judge[zero_num:])
        acc_real = np.count_nonzero(judge[:zero_num]) / len(judge[:zero_num])
        return acc_real, acc_fake

    def test_one_dataset(self, data_loader, dataset_key, phase='test', global_step=None):
        # define test recorder
        test_recorder_loss = defaultdict(Recorder)
        prediction_lists = []
        feature_lists = []
        label_lists = []
        mask_weights_accum = []
        for i, data_dict in tqdm(enumerate(data_loader), total=len(data_loader)):
            # get data
            if 'label_spe' in data_dict:
                data_dict.pop('label_spe')  # remove the specific label
            data_dict['label'] = torch.where(data_dict['label'] != 0, 1, 0)  # fix the label to 0 and 1 only
            # move data to GPU elegantly
            for key in data_dict.keys():
                if data_dict[key] != None and key != 'image_paths':
                    if hasattr(data_dict[key], 'cuda'):
                        data_dict[key] = data_dict[key].cuda()
            # model forward without considering gradient computation
            predictions = self.inference(data_dict)
            self.maybe_visualize_gate_map(predictions, data_dict, dataset_key, phase)
            if 'mask_weights' in predictions and predictions['mask_weights']:
                mask_weights_accum.append(predictions['mask_weights'][-1].detach().cpu())
            label_lists += list(data_dict['label'].cpu().detach().numpy())
            prediction_lists += list(predictions['prob'].cpu().detach().numpy())
            #feature_lists += list(predictions['feat'].cpu().detach().numpy())
            if type(self.model) is not AveragedModel:
                # compute all losses for each batch data
                if type(self.model) is DDP:
                    losses = self.model.module.get_losses(data_dict, predictions)
                else:
                    losses = self.model.get_losses(data_dict, predictions)

                # store data by recorder
                for name, value in losses.items():
                    test_recorder_loss[name].update(value)

        if mask_weights_accum:
            all_weights = torch.cat(mask_weights_accum, dim=0)
            mean_weights = all_weights.mean(dim=0)
            weight_info = ", ".join([f"H{i + 1}:{w:.3f}" for i, w in enumerate(mean_weights)])
            self.logger.info(f"[{phase}] {dataset_key} head weight mean -> {weight_info}")
            writer = self.get_writer(phase, dataset_key, 'head_weights')
            step = global_step if global_step is not None else 0
            for i, w in enumerate(mean_weights):
                writer.add_scalar(f'head_weights/head_{i + 1}', w.item(), global_step=step)

        #return test_recorder_loss, np.array(prediction_lists), np.array(label_lists), np.array(feature_lists)
        return test_recorder_loss, np.array(prediction_lists), np.array(label_lists)

    def save_best(self, epoch, iteration, step, losses_one_dataset_recorder, key, metric_one_dataset):
        best_metric = self.best_metrics_all_time[key].get(self.metric_scoring,
                                                          float('-inf') if self.metric_scoring != 'eer' else float(
                                                              'inf'))
        # Check if the current score is an improvement
        improved = (metric_one_dataset[self.metric_scoring] > best_metric) if self.metric_scoring != 'eer' else (
                metric_one_dataset[self.metric_scoring] < best_metric)
        if improved:
            # Update the best metric
            self.best_metrics_all_time[key][self.metric_scoring] = metric_one_dataset[self.metric_scoring]
            if key == 'avg':
                self.best_metrics_all_time[key]['dataset_dict'] = metric_one_dataset['dataset_dict']
            # Save checkpoint, feature, and metrics if specified in config
            if self.config['save_ckpt'] and key not in FFpp_pool:
                self.save_ckpt('test', key, f"{epoch}+{iteration}")
            self.save_metrics('test', metric_one_dataset, key)
        if losses_one_dataset_recorder is not None:
            # info for each dataset
            loss_str = f"dataset: {key}    step: {step}    "
            for k, v in losses_one_dataset_recorder.items():
                writer = self.get_writer('test', key, k)
                v_avg = v.average()
                if v_avg == None:
                    print(f'{k} is not calculated')
                    continue
                # tensorboard-1. loss
                writer.add_scalar(f'test_losses/{k}', v_avg, global_step=step)
                loss_str += f"testing-loss, {k}: {v_avg}    "
            self.logger.info(loss_str)
        # tqdm.write(loss_str)
        metric_str = f"dataset: {key}    step: {step}    "
        for k, v in metric_one_dataset.items():
            if k == 'pred' or k == 'label' or k == 'dataset_dict':
                continue
            metric_str += f"testing-metric, {k}: {v}    "
            # tensorboard-2. metric
            writer = self.get_writer('test', key, k)
            writer.add_scalar(f'test_metrics/{k}', v, global_step=step)
        if 'pred' in metric_one_dataset:
            acc_real, acc_fake = self.get_respect_acc(metric_one_dataset['pred'], metric_one_dataset['label'])
            metric_str += f'testing-metric, acc_real:{acc_real}; acc_fake:{acc_fake}'
            writer.add_scalar(f'test_metrics/acc_real', acc_real, global_step=step)
            writer.add_scalar(f'test_metrics/acc_fake', acc_fake, global_step=step)
        self.logger.info(metric_str)

    def test_epoch(self, epoch, iteration, test_data_loaders, step):
        # set model to eval mode
        self.setEval()

        # define test recorder
        losses_all_datasets = {}
        metrics_all_datasets = {}
        best_metrics_per_dataset = defaultdict(dict)  # best metric for each dataset, for each metric
        avg_metric = {'acc': 0, 'auc': 0, 'eer': 0, 'ap': 0, 'video_auc': 0, 'dataset_dict': {}}
        # testing for all test data
        keys = test_data_loaders.keys()
        for key in keys:
            # save the testing data_dict
            data_dict = test_data_loaders[key].dataset.data_dict
            self.save_data_dict('test', data_dict, key)

            # compute loss for each dataset
            #losses_one_dataset_recorder, predictions_nps, label_nps, feature_nps = self.test_one_dataset(
            #    test_data_loaders[key])
            losses_one_dataset_recorder, predictions_nps, label_nps = self.test_one_dataset(
                test_data_loaders[key], key, phase='test', global_step=step
            )
            # print(f'stack len:{predictions_nps.shape};{label_nps.shape};{len(data_dict["image"])}')
            losses_all_datasets[key] = losses_one_dataset_recorder
            metric_one_dataset = get_test_metrics(y_pred=predictions_nps, y_true=label_nps,
                                                  img_names=data_dict['image'])
            for metric_name, value in metric_one_dataset.items():
                if metric_name in avg_metric:
                    avg_metric[metric_name] += value
            avg_metric['dataset_dict'][key] = metric_one_dataset[self.metric_scoring]
            if type(self.model) is AveragedModel:
                metric_str = f"Iter Final for SWA:    "
                for k, v in metric_one_dataset.items():
                    metric_str += f"testing-metric, {k}: {v}    "
                self.logger.info(metric_str)
                continue
            self.save_best(epoch, iteration, step, losses_one_dataset_recorder, key, metric_one_dataset)

        if len(keys) > 0 and self.config.get('save_avg', False):
            # calculate avg value
            for key in avg_metric:
                if key != 'dataset_dict':
                    avg_metric[key] /= len(keys)
            self.save_best(epoch, iteration, step, None, 'avg', avg_metric)

        self.logger.info('===> Test Done!')
        
        # check early stopping
        if self.early_stop_enabled:
            self._check_early_stopping(avg_metric)
        
        return self.best_metrics_all_time  # return all types of mean metrics for determining the best ckpt

    def _check_early_stopping(self, avg_metric):
        """
        Check if early stopping should be triggered based on the current metric
        """
        if not self.early_stop_enabled:
            return
            
        current_metric = avg_metric.get(self.metric_scoring, 0)
        
        # For EER, lower is better; for others (AUC, ACC, AP), higher is better
        is_better = False
        if self.metric_scoring == 'eer':
            is_better = current_metric < (self.early_stop_best_metric - self.early_stop_min_delta)
        else:
            is_better = current_metric > (self.early_stop_best_metric + self.early_stop_min_delta)
        
        if is_better:
            self.early_stop_best_metric = current_metric
            self.early_stop_counter = 0
            self.logger.info(f"Early stopping: New best {self.metric_scoring} = {current_metric:.6f}")
        else:
            self.early_stop_counter += 1
            self.logger.info(f"Early stopping: No improvement for {self.early_stop_counter}/{self.early_stop_patience} epochs "
                           f"(current {self.metric_scoring} = {current_metric:.6f}, best = {self.early_stop_best_metric:.6f})")
        
        if self.early_stop_counter >= self.early_stop_patience:
            self.early_stop = True
            self.logger.info(f"Early stopping triggered! No improvement for {self.early_stop_patience} epochs.")

    @torch.no_grad()
    def inference(self, data_dict):
        predictions = self.model(data_dict, inference=True)
        return predictions
