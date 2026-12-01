"""영상별 '치아 1개 면적 / 전체 영상 면적' 비율 분포를 pano/peri로 나눠 산출한다 (two-pass peri 판별 기준용).

GT 기준: train+valid 전체 (annotation mask 면적, GPU 불필요).
pred 기준(--pred_ckpt): valid에서 two-pass 1차와 같은 one-pass 추론(confidence 0.5) 결과 mask 면적.
영상당 통계: median / mean / max 치아 면적 비율.

Run:
  PYTHONPATH=. /opt/conda/bin/python rfdetr/scripts/tooth_area_ratio_stats.py
  CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. /opt/conda/bin/python rfdetr/scripts/tooth_area_ratio_stats.py \
      --pred_ckpt outputs/peri_data_fusion_1127_edge_ft/checkpoint_best_ema.pth
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from PIL import Image
from pycocotools.coco import COCO

from rfdetr.scripts.analyze_gt_overlap_by_source import DATA, source_of

OUT_DIR = 'outputs/tooth_area_ratio'


def kind_of(im):
    small = im['width'] <= 1000 and im['height'] <= 1000
    return 'peri' if small or 'peri' in os.path.basename(im['file_name'].replace('\\', '/')).lower() else 'pano'


def per_image_stats(areas, img_area):
    r = np.asarray(areas, dtype=np.float64) / img_area
    return dict(n=len(r), median=float(np.median(r)), mean=float(r.mean()), max=float(r.max()))


def describe(vals):
    v = np.asarray(vals)
    q = np.percentile(v, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    return dict(n=len(v), **{f'p{p}': float(x) for p, x in zip([0, 1, 5, 25, 50, 75, 95, 99, 100], q)})


def print_table(title, groups, stat):
    print(f'\n== {title} (영상별 치아 면적비율 {stat}, %)')
    print(f"{'group':22s} {'n':>5s} {'min':>6s} {'p1':>6s} {'p5':>6s} {'p25':>6s} {'p50':>6s} {'p75':>6s} "
          f"{'p95':>6s} {'p99':>6s} {'max':>6s}")
    for k, rows in sorted(groups.items()):
        d = describe([r[stat] for r in rows])
        print(f"{k:22s} {d['n']:5d} " + ' '.join(f"{d[f'p{p}'] * 100:6.2f}" for p in
                                                  [0, 1, 5, 25, 50, 75, 95, 99, 100]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred_ckpt', default=None)
    ap.add_argument('--stat', default='median', choices=['median', 'mean', 'max'])
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    splits = json.load(open(os.path.join(DATA, 'splits.json')))

    if args.pred_ckpt is None:
        groups, rows = defaultdict(list), []
        for split in ('train', 'valid'):
            coco = COCO(os.path.join(DATA, split, 'annotations.json'))
            for im in coco.dataset['images']:
                anns = coco.imgToAnns[im['id']]
                if not anns:
                    continue
                fname = im['file_name'].replace('\\', '/')
                src = source_of(splits['files'][split][int(os.path.basename(fname).split('_')[0])])
                kind = kind_of(im)
                areas = [coco.annToMask(a).sum() for a in anns]
                st = dict(per_image_stats(areas, im['width'] * im['height']), file=fname, split=split,
                          source=src, kind=kind)
                rows.append(st)
                groups[f'ALL|{kind}'].append(st)
                groups[f'{src}|{kind}'].append(st)
        for stat in ('median', 'mean', 'max'):
            print_table('GT train+valid', groups, stat)
        json.dump(rows, open(os.path.join(OUT_DIR, 'gt_per_image.json'), 'w'), indent=1)
        return

    from rfdetr.deploy import predict as P
    model = P.init_and_get_model(export=False, use_ema=True, pretrain_weights=args.pred_ckpt)
    conv = {'device': next(model.parameters()).device, 'dtype': next(model.parameters()).dtype}
    coco = COCO(os.path.join(DATA, 'valid', 'annotations.json'))
    groups, rows = defaultdict(list), []
    for im in coco.dataset['images']:
        if not coco.imgToAnns[im['id']]:
            continue
        fname = im['file_name'].replace('\\', '/')
        src = source_of(splits['files']['valid'][int(os.path.basename(fname).split('_')[0])])
        kind = kind_of(im)
        img = np.array(Image.open(os.path.join(DATA, 'valid', fname)).convert('L'))
        _, _, inst = P._predict_single_pass(img, model, conv, render=False, confidence_threshold=0.5)
        if not len(inst['masks']):
            continue
        st = dict(per_image_stats(np.asarray(inst['masks']).reshape(len(inst['masks']), -1).sum(1),
                                  img.shape[0] * img.shape[1]), file=fname, source=src, kind=kind)
        rows.append(st)
        groups[f'ALL|{kind}'].append(st)
        groups[f'{src}|{kind}'].append(st)
    tag = os.path.basename(os.path.dirname(args.pred_ckpt))
    for stat in ('median', 'mean', 'max'):
        print_table(f'pred valid ({tag})', groups, stat)
    json.dump(rows, open(os.path.join(OUT_DIR, f'pred_per_image_{tag}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
