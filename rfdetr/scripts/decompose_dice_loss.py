"""매칭된 치아의 dice 손실이 어디서 나는지 분해한다 (pano valid, two-pass 배포 경로).

치아별(class-agnostic IoU>=0.5 매칭)로 GT를 두 구간으로 나눠 픽셀 합계로 집계:
  recall_excl = pred ∩ GT고유영역 / GT고유영역        (다른 GT 치아와 안 겹치는 부분)
  recall_ov   = pred ∩ GT중첩영역 / GT중첩영역        (다른 GT 치아와 겹치는 부분)
  fp_frac     = pred \\ GT / pred                       (자기 GT 밖으로 나간 비율)
  ov_share    = GT중첩영역 / GT치아면적
Run:
  CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. /opt/conda/bin/python rfdetr/scripts/decompose_dice_loss.py
"""
import json
import os
from collections import defaultdict

import numpy as np
from PIL import Image
from pycocotools.coco import COCO

from rfdetr.scripts.analyze_gt_overlap_by_source import DATA, source_of

MODELS = [('base', 'outputs/peri_data_fusion_1106_ce/checkpoint_best_ema.pth', False),
          ('ft_best_pad', 'outputs/peri_data_fusion_1127_edge_ft/checkpoint_best_ema.pth', True)]
OUT = 'outputs/gt_audit/dice_decompose.json'


def main():
    from rfdetr.deploy import predict as P
    from rfdetr.datasets.xraypanoramic import label_to_fdi
    gt_area = {r['file']: r for r in json.load(open('outputs/tooth_area_ratio/gt_per_image.json'))
               if r['split'] == 'valid'}
    splits = json.load(open(os.path.join(DATA, 'splits.json')))
    coco = COCO(os.path.join(DATA, 'valid', 'annotations.json'))
    models = {}
    for name, ckpt, _ in MODELS:
        P.g_rfdetr_model = None
        models[name] = P.init_and_get_model(export=False, use_ema=True, pretrain_weights=ckpt)
    agg = {m[0]: defaultdict(lambda: defaultdict(float)) for m in MODELS}
    for im in coco.dataset['images']:
        anns = coco.imgToAnns[im['id']]
        fname = im['file_name'].replace('\\', '/')
        if not anns or gt_area[fname]['median'] >= 0.02:  # peri 제외
            continue
        src = source_of(splits['files']['valid'][int(os.path.basename(fname).split('_')[0])])
        img = np.array(Image.open(os.path.join(DATA, 'valid', fname)).convert('L'))
        gt = np.stack([coco.annToMask(a).astype(bool) for a in anns])
        cnt = gt.sum(0)
        g = gt.reshape(len(gt), -1).astype(np.float32)
        for name, _, pad in MODELS:
            _, _, inst = P.predict_wrapper(img, models[name], render=False, return_instance_results=True,
                                           two_pass=True, pad_square=pad)
            pred = np.asarray(inst['masks'], dtype=bool) if len(inst['masks']) else np.zeros((0,) + img.shape, bool)
            a = agg[name][src]
            a['n_gt'] += len(gt)
            if not len(pred):
                continue
            p = pred.reshape(len(pred), -1).astype(np.float32)
            inter = p @ g.T
            iou = inter / np.maximum(p.sum(1)[:, None] + g.sum(1)[None] - inter, 1)
            used_p, used_g = set(), set()
            for flat in np.argsort(-iou, axis=None):
                pi, gi = divmod(int(flat), iou.shape[1])
                if iou[pi, gi] < 0.5:
                    break
                if pi in used_p or gi in used_g:
                    continue
                used_p.add(pi)
                used_g.add(gi)
                gm, pm = gt[gi], pred[pi]
                ov = gm & (cnt >= 2)
                ex = gm & (cnt == 1)
                a['matched'] += 1
                a['gt_ex'] += ex.sum()
                a['gt_ov'] += ov.sum()
                a['hit_ex'] += (pm & ex).sum()
                a['hit_ov'] += (pm & ov).sum()
                a['pred'] += pm.sum()
                a['fp'] += (pm & ~gm).sum()
                a['dice_sum'] += 2 * (pm & gm).sum() / (pm.sum() + gm.sum())
    out = {}
    print(f"{'source':16s} {'model':12s} {'match':>5s} {'dice':>7s} {'recall_excl':>11s} {'recall_ov':>9s} {'fp_frac':>8s} "
          f"{'ov_share':>8s}")
    for src in sorted(agg['base']):
        for name, _, _ in MODELS:
            a = agg[name][src]
            r = dict(matched=int(a['matched']), dice=a['dice_sum'] / a['matched'], recall_excl=a['hit_ex'] / a['gt_ex'],
                     recall_ov=a['hit_ov'] / max(1, a['gt_ov']), fp_frac=a['fp'] / a['pred'],
                     ov_share=a['gt_ov'] / (a['gt_ov'] + a['gt_ex']))
            out[f'{src}|{name}'] = r
            print(f"{src:16s} {name:12s} {r['matched']:5d} {r['dice']:7.4f} {r['recall_excl'] * 100:10.2f}% "
                  f"{r['recall_ov'] * 100:8.2f}% {r['fp_frac'] * 100:7.2f}% {r['ov_share'] * 100:7.2f}%")
    json.dump(out, open(OUT, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
