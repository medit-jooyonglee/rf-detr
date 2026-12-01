"""GT 치아 중첩(overlap) 라벨 분포를 데이터 소스별로 집계한다.

cbct_ios_seoul_univ_public 통합 데이터셋은 소스(cbct_ios_dcm / seoul_univ(dataset) / public(TSD, DENTEX))마다
라벨링 규칙(이웃 치아와 겹치게 그렸는지)이 다를 수 있다. 소스 간 규칙이 다르면 같은 외형의 접촉부를
어떤 이미지에선 '겹침', 어떤 이미지에선 '경계'로 학습하게 되어 overlap 예측이 불안정해진다.

Run:
  PYTHONPATH=. /opt/conda/bin/python rfdetr/scripts/analyze_gt_overlap_by_source.py
"""
import json
import os
from collections import defaultdict

import numpy as np
from pycocotools.coco import COCO

DATA = '/data1/jooyonglee/reverse_tomo/xray_panoramic/cbct_ios_seoul_univ_public'
OUT = 'outputs/overlap_analysis/gt_overlap_by_source.json'


def source_of(split_path):
    p = split_path.replace('\\', '/')
    if '/public/' in p:
        return 'public/' + p.split('/public/')[1].split('/')[0]
    if '/cbct_ios_dcm/' in p:
        return 'cbct_ios_dcm'
    return 'seoul_univ'


def adjacent(a, b):
    qa, na = divmod(int(a), 10)
    qb, nb = divmod(int(b), 10)
    if qa == qb:
        return abs(na - nb) == 1
    return na == 1 and nb == 1 and {qa, qb} in ({1, 2}, {3, 4})


def main():
    splits = json.load(open(os.path.join(DATA, 'splits.json')))
    result = {}
    for split in ['train', 'valid']:
        coco = COCO(os.path.join(DATA, split, 'annotations.json'))
        # category_id == 모델 label index(1..32) -> FDI 로 바꿔야 인접 판정이 맞다.
        from rfdetr.datasets.xraypanoramic import label_to_fdi
        cat_name = {c['id']: int(label_to_fdi(np.array([c['id']]))[0]) for c in coco.dataset['categories']}
        stats = defaultdict(lambda: defaultdict(float))
        for im in coco.dataset['images']:
            index = int(os.path.basename(im['file_name'].replace('\\', '/')).split('_')[0])
            src = source_of(splits['files'][split][index])
            kind = 'peri' if im['width'] <= 1000 and im['height'] <= 1000 else 'pano'
            key = f'{src}|{kind}'
            anns = coco.imgToAnns[im['id']]
            s = stats[key]
            s['images'] += 1
            if not anns:
                continue
            masks = np.stack([coco.annToMask(a).astype(bool) for a in anns])
            count = masks.sum(0)
            tooth_px = int((count >= 1).sum())
            ov_px = int((count >= 2).sum())
            s['teeth'] += len(anns)
            s['tooth_union_px'] += tooth_px
            s['overlap_px'] += ov_px
            s['images_with_overlap'] += int(ov_px > 0)
            # 인접 치아쌍 중 실제로 겹치게 라벨된 비율 / 겹친 쌍의 교집합 / 작은 치아 면적
            areas = masks.reshape(len(masks), -1).sum(1)
            for i in range(len(anns)):
                for j in range(i):
                    fi, fj = cat_name[anns[i]['category_id']], cat_name[anns[j]['category_id']]
                    try:
                        if not adjacent(fi, fj):
                            continue
                    except ValueError:
                        continue
                    s['adjacent_pairs'] += 1
                    inter = int((masks[i] & masks[j]).sum())
                    if inter:
                        s['adjacent_pairs_overlapping'] += 1
                        s['adjacent_inter_over_min_sum'] += inter / max(1, min(areas[i], areas[j]))
        out = {}
        for key, s in sorted(stats.items()):
            out[key] = dict(
                images=int(s['images']),
                teeth=int(s['teeth']),
                overlap_px_ratio=s['overlap_px'] / max(1, s['tooth_union_px']),
                images_with_overlap_ratio=s['images_with_overlap'] / max(1, s['images']),
                adjacent_pairs=int(s['adjacent_pairs']),
                adjacent_overlapping_ratio=s['adjacent_pairs_overlapping'] / max(1, s['adjacent_pairs']),
                mean_inter_over_min_area=s['adjacent_inter_over_min_sum'] / max(1, s['adjacent_pairs_overlapping']),
            )
        result[split] = out
        print(f'== {split}')
        print(f"{'source|kind':28s} {'img':>5s} {'ov_px%':>7s} {'img_ov%':>7s} {'adjpair':>7s} {'adj_ov%':>7s} {'inter/min':>9s}")
        for key, v in out.items():
            print(f"{key:28s} {v['images']:5d} {v['overlap_px_ratio']*100:6.2f}% {v['images_with_overlap_ratio']*100:6.1f}% "
                  f"{v['adjacent_pairs']:7d} {v['adjacent_overlapping_ratio']*100:6.1f}% {v['mean_inter_over_min_area']*100:8.2f}%")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(result, open(OUT, 'w'), indent=2)
    print('saved', OUT)


if __name__ == '__main__':
    main()
