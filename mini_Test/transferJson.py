import json
import os

def process_string(s):
    s = s.replace('/', '\\')
    prefix = "deepfakes_detection_datasets\\"
    if s.startswith(prefix):
        s = s[len(prefix):]
    # 这里转成系统路径再规范化，然后再转回用反斜杠
    # 注意：Windows 下 os.path.sep 是 \，Linux 下是 /
    # 但你这里路径用 \，所以转换成标准路径再转回反斜杠
    norm_path = os.path.normpath(s.replace('\\', os.path.sep))
    return norm_path.replace(os.path.sep, '\\')

def replace_slash_and_remove_prefix(obj):
    if isinstance(obj, str):
        return process_string(obj)
    elif isinstance(obj, list):
        return [replace_slash_and_remove_prefix(i) for i in obj]
    elif isinstance(obj, dict):
        return {k: replace_slash_and_remove_prefix(v) for k, v in obj.items()}
    else:
        return obj

#就这一处要改
file_path = "/data/zbp04/LSC_data/Final/ForensicsAdapter/dataset_json/uniface_cdf.json"

with open(file_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

data = replace_slash_and_remove_prefix(data)

with open(file_path, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=4)
