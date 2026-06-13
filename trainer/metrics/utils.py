from sklearn import metrics
import numpy as np


def parse_metric_for_print(metric_dict):
    if metric_dict is None:
        return "\n"
    str = "\n"
    str += "================================ Each dataset best metric ================================ \n"
    for key, value in metric_dict.items():
        if key != 'avg':
            str= str+ f"| {key}: "
            for k,v in value.items():
                str = str + f" {k}={v} "
            str= str+ "| \n"
        else:
            str += "============================================================================================= \n"
            str += "================================== Average best metric ====================================== \n"
            avg_dict = value
            for avg_key, avg_value in avg_dict.items():
                if avg_key == 'dataset_dict':
                    for key,value in avg_value.items():
                        str = str + f"| {key}: {value} | \n"
                else:
                    str = str + f"| avg {avg_key}: {avg_value} | \n"
    str += "============================================================================================="
    return str


def get_test_metrics(y_pred, y_true, img_names):
    def get_video_metrics(image, pred, label):
        result_dict = {}
        new_label = []
        new_pred = []
        # print(image[0])
        # print(pred.shape)
        # print(label.shape)
        for item in np.transpose(np.stack((image, pred, label)), (1, 0)):

            s = item[0]
            if '\\' in s:
                parts = s.split('\\')
            else:
                parts = s.split('/')
            a = parts[-2]
            b = parts[-1]

            if a not in result_dict:
                result_dict[a] = []

            result_dict[a].append(item)
        image_arr = list(result_dict.values())

        for video in image_arr:
            pred_sum = 0
            label_sum = 0
            leng = 0
            for frame in video:
                pred_sum += float(frame[1])
                label_sum += int(frame[2])
                leng += 1
            new_pred.append(pred_sum / leng)
            new_label.append(int(label_sum / leng))
        # 如果视频级别标签全为同一类（没有正样本或没有负样本），sklearn 的 ROC 计算会失败
        try:
            unique_labels = set(new_label)
            if len(unique_labels) < 2:
                return float('nan'), float('nan')
            fpr, tpr, thresholds = metrics.roc_curve(new_label, new_pred)
            v_auc = metrics.auc(fpr, tpr)
            fnr = 1 - tpr
            # 计算 EER 时，确保 fpr/fnr 非空
            if fpr.size == 0:
                v_eer = float('nan')
            else:
                v_eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
            return v_auc, v_eer
        except Exception:
            return float('nan'), float('nan')


    y_pred = y_pred.squeeze()
    # 在计算指标前做鲁棒性检查：确保同时存在正/负样本
    try:
        unique_labels_all = set(np.asarray(y_true).astype(int).tolist())
    except Exception:
        unique_labels_all = set()

    if len(unique_labels_all) < 2:
        # 无法计算 AUC/EER/AP 等二分类指标，返回 NaN 并继续
        auc = float('nan')
        eer = float('nan')
        ap = float('nan')
    else:
        # auc
        fpr, tpr, thresholds = metrics.roc_curve(y_true, y_pred, pos_label=1)
        auc = metrics.auc(fpr, tpr)
        # eer
        fnr = 1 - tpr
        try:
            eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
        except Exception:
            eer = float('nan')
        # ap
        try:
            ap = metrics.average_precision_score(y_true, y_pred)
        except Exception:
            ap = float('nan')
    # acc
    prediction_class = (y_pred > 0.5).astype(int)
    try:
        correct = (prediction_class == np.clip(y_true, a_min=0, a_max=1)).sum().item()
        acc = correct / len(prediction_class)
    except Exception:
        acc = float('nan')
    if type(img_names[0]) is not list:
        # calculate video-level auc for the frame-level methods.
        v_auc, _ = get_video_metrics(img_names, y_pred, y_true)
    else:
        # video-level methods
        v_auc = auc

    return {'acc': acc, 'auc': auc, 'eer': eer, 'ap': ap, 'pred': y_pred, 'video_auc': v_auc, 'label': y_true}
