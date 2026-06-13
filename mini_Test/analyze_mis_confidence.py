import json
import argparse
from collections import Counter
from pathlib import Path


def analyze_mis_json(json_path):
    p = Path(json_path)
    if not p.exists():
        raise FileNotFoundError(json_path)

    with open(p, 'r', encoding='utf-8') as f:
        data = json.load(f)

    items = data.get('items', [])
    total = len(items)
    ranges = {
        'uncertain_0.4_0.6': [],
        'confident_low_0_0.1': [],
        'confident_high_0.9_1': [],
        'other': []
    }

    for it in items:
        pred = it.get('pred', None)
        if pred is None:
            ranges['other'].append(it)
            continue
        try:
            pval = float(pred)
        except Exception:
            ranges['other'].append(it)
            continue

        if 0.4 <= pval <= 0.6:
            ranges['uncertain_0.4_0.6'].append(it)
        elif pval <= 0.1:
            ranges['confident_low_0_0.1'].append(it)
        elif pval >= 0.9:
            ranges['confident_high_0.9_1'].append(it)
        else:
            ranges['other'].append(it)

    # group by folder prefixes for each category
    def folder_counts(list_items):
        cnt = Counter()
        for it in list_items:
            path = it.get('path', '')
            # normalize separators
            path = path.replace('\\', '/')
            parts = path.split('/')
            # try to return first 3 parts as folder key (e.g., DF40/SiT/cdf)
            key = '/'.join(parts[0:3]) if len(parts) >= 3 else '/'.join(parts[:-1])
            cnt[key] += 1
        return cnt

    report = {
        'total_items': total,
        'counts': {k: len(v) for k, v in ranges.items()},
        'by_folder': {k: folder_counts(v) for k, v in ranges.items()}
    }

    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze misclassified JSON confidence distribution')
    parser.add_argument('json_path', type=str, help='Path to mis.json file')
    parser.add_argument('--top', type=int, default=20, help='Top folders to show')
    args = parser.parse_args()

    rpt = analyze_mis_json(args.json_path)
    print(f"Total mis items: {rpt['total_items']}")
    for k, v in rpt['counts'].items():
        print(f"{k}: {v} ({v / rpt['total_items'] * 100:.2f}%)")

    print('\nTop folders in each category:')
    for cat, cnts in rpt['by_folder'].items():
        print(f'\n== {cat} ==')
        for folder, cnt in cnts.most_common(args.top):
            denom = rpt['counts'].get(cat, 0)
            pct = (cnt / denom * 100) if denom > 0 else 0.0
            print(f"{folder}: {cnt} ({pct:.2f}%)")
