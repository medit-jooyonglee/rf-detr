"""GT 전수검사: 같은 악궁(상악끼리/하악끼리) 치아 쌍의 mask 중첩이 비정상적으로 큰 라벨을 찾는다.

'치아 1개 영역을 치아 2개로 라벨링'한 오류(예: valid 000199_train_245 의 24/25)를 잡는 것이 목적.
쌍별 지표:
  contain       = inter / min(area_a, area_b)            (작은 쪽 치아가 얼마나 덮였는지)
  crown_contain = crown끼리 inter / min(crown_a, crown_b) (crown = 교합면 쪽 40%: 상악은 아래쪽, 하악은 위쪽)
  iou
대상: cbct_ios_seoul_univ_public train+valid, kaggle(xray_coco_33_seg.json: d2 + kaggle_2222).

Run:
  PYTHONPATH=. /opt/conda/bin/python rfdetr/scripts/audit_gt_overlap_pairs.py            # 지표 산출
  PYTHONPATH=. /opt/conda/bin/python rfdetr/scripts/audit_gt_overlap_pairs.py --render   # 의심 쌍 이미지 저장
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from multiprocessing import Pool

import cv2
import numpy as np
from pycocotools.coco import COCO

from rfdetr.scripts.analyze_gt_overlap_by_source import DATA, source_of, adjacent

ROOT = '/data1/jooyonglee/reverse_tomo/xray_panoramic'
KAGGLE_ANN = os.path.join(ROOT, 'xray_coco_33_seg.json')
OUT_DIR = 'outputs/gt_audit'
CROWN_FRAC = 0.4
MIN_SAVE = 0.15  # contain / crown_contain 중 하나라도 이 값 이상인 쌍만 저장
SEVERE = dict(contain=0.5, crown=0.6)
SUSPECT = dict(contain=0.3, crown=0.4)

_COCO = {}


def severity(p):
    if p['contain'] >= SEVERE['contain'] or p['crown_contain'] >= SEVERE['crown']:
        return 'severe'
    if p['contain'] >= SUSPECT['contain'] or p['crown_contain'] >= SUSPECT['crown']:
        return 'suspect'
    return 'minor'


def load_sets():
    """[(set_name, coco, image_dir, fdi_of_cat, source_fn)]"""
    from rfdetr.datasets.xraypanoramic import label_to_fdi
    splits = json.load(open(os.path.join(DATA, 'splits.json')))
    sets = []
    for split in ('train', 'valid'):
        coco = COCO(os.path.join(DATA, split, 'annotations.json'))
        fdi = {c['id']: int(label_to_fdi(np.array([c['id']]))[0]) for c in coco.dataset['categories']}
        files = splits['files'][split]
        sets.append((split, coco, os.path.join(DATA, split), fdi,
                     lambda fn, files=files: source_of(files[int(os.path.basename(fn).split('_')[0])])))
    coco = COCO(KAGGLE_ANN)
    fdi = {c['id']: int(c['name']) for c in coco.dataset['categories'] if c['name'].isdigit() and int(c['name']) >= 11}
    sets.append(('kaggle', coco, ROOT, fdi,
                 lambda fn: 'kaggle_2222' if fn.startswith('kaggle_2222') else 'kaggle_d2'))
    return sets


def crown_of(mask, upper):
    ys = np.nonzero(mask.any(1))[0]
    if not len(ys):
        return mask
    y0, y1 = ys[0], ys[-1] + 1
    cut = int(round((y1 - y0) * CROWN_FRAC))
    out = np.zeros_like(mask)
    if upper:
        out[y1 - cut:y1] = mask[y1 - cut:y1]
    else:
        out[y0:y0 + cut] = mask[y0:y0 + cut]
    return out


def audit_image(args):
    set_name, img_id = args
    _, coco, _, fdi_of, src_fn = _COCO[set_name]
    im = coco.imgs[img_id]
    fname = im['file_name'].replace('\\', '/')
    teeth = []
    for a in coco.imgToAnns[img_id]:
        f = fdi_of.get(a['category_id'])
        if f is None or not a.get('segmentation'):
            continue
        m = coco.annToMask(a).astype(bool)
        ys, xs = np.nonzero(m)
        if not len(xs):
            continue
        teeth.append(dict(ann=a['id'], fdi=f, mask=m, area=int(m.sum()),
                          box=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)))
    pairs = []
    for i in range(len(teeth)):
        for j in range(i):
            a, b = teeth[i], teeth[j]
            ua, ub = a['fdi'] // 10 in (1, 2), b['fdi'] // 10 in (1, 2)
            x0, y0 = max(a['box'][0], b['box'][0]), max(a['box'][1], b['box'][1])
            x1, y1 = min(a['box'][2], b['box'][2]), min(a['box'][3], b['box'][3])
            if x1 <= x0 or y1 <= y0:
                continue
            inter = int((a['mask'][y0:y1, x0:x1] & b['mask'][y0:y1, x0:x1]).sum())
            if inter == 0:
                continue
            contain = inter / min(a['area'], b['area'])
            crown_contain = 0.0
            if ua == ub:
                ca, cb = crown_of(a['mask'], ua), crown_of(b['mask'], ub)
                crown_contain = int((ca & cb).sum()) / max(1, min(int(ca.sum()), int(cb.sum())))
            if max(contain, crown_contain) < MIN_SAVE:
                continue
            ux0, uy0 = min(a['box'][0], b['box'][0]), min(a['box'][1], b['box'][1])
            ux1, uy1 = max(a['box'][2], b['box'][2]), max(a['box'][3], b['box'][3])
            pairs.append(dict(fdi=[a['fdi'], b['fdi']], ann=[a['ann'], b['ann']], same_arch=bool(ua == ub),
                              adjacent=bool(adjacent(a['fdi'], b['fdi'])), same_fdi=bool(a['fdi'] == b['fdi']),
                              inter=inter, contain=contain, crown_contain=crown_contain,
                              iou=inter / (a['area'] + b['area'] - inter), box=[ux0, uy0, ux1, uy1]))
    dup = [f for f, n in Counter(t['fdi'] for t in teeth).items() if n > 1]
    return dict(set=set_name, image_id=img_id, file=fname, source=src_fn(fname), width=im['width'],
                height=im['height'], n_teeth=len(teeth), dup_fdi=dup, pairs=pairs)


def run_audit():
    os.makedirs(OUT_DIR, exist_ok=True)
    for s in load_sets():
        _COCO[s[0]] = s
    jobs = [(name, i) for name, (_, coco, *_rest) in _COCO.items() for i in coco.imgs if coco.imgToAnns[i]]
    with Pool(16) as pool:
        rows = pool.map(audit_image, jobs, chunksize=8)
    json.dump(rows, open(os.path.join(OUT_DIR, 'pairs.json'), 'w'), indent=1)
    report(rows)


def report(rows):
    by = defaultdict(lambda: dict(images=0, teeth=0, sev_img=0, sus_img=0, sev_pair=0, sus_pair=0, dup_img=0,
                                  cross_sev=0))
    for r in rows:
        key = f"{r['source']}|{r['set'] if r['set'] != 'kaggle' else 'train(kaggle)'}"
        for k in (key, f"{r['source']}|ALL"):
            b = by[k]
            b['images'] += 1
            b['teeth'] += r['n_teeth']
            sev = [p for p in r['pairs'] if p['same_arch'] and severity(p) == 'severe']
            sus = [p for p in r['pairs'] if p['same_arch'] and severity(p) == 'suspect']
            b['sev_pair'] += len(sev)
            b['sus_pair'] += len(sus)
            b['sev_img'] += bool(sev)
            b['sus_img'] += bool(sus) and not sev
            b['dup_img'] += bool(r['dup_fdi'])
            b['cross_sev'] += sum(1 for p in r['pairs'] if not p['same_arch'] and p['contain'] >= SEVERE['contain'])
    print(f"severe: contain>={SEVERE['contain']} or crown>={SEVERE['crown']} / "
          f"suspect: contain>={SUSPECT['contain']} or crown>={SUSPECT['crown']} (같은 악궁 쌍)")
    print(f"{'source|set':28s} {'img':>5s} {'teeth':>6s} {'severe img':>12s} {'suspect img':>12s} {'sev pair':>8s} "
          f"{'sus pair':>8s} {'dupFDI img':>10s} {'상하악 sev':>9s}")
    for k in sorted(by):
        b = by[k]
        print(f"{k:28s} {b['images']:5d} {b['teeth']:6d} {b['sev_img']:5d} ({b['sev_img'] / b['images'] * 100:4.1f}%) "
              f"{b['sus_img']:5d} ({b['sus_img'] / b['images'] * 100:4.1f}%) {b['sev_pair']:8d} {b['sus_pair']:8d} "
              f"{b['dup_img']:10d} {b['cross_sev']:9d}")


def tooth_color(fdi):
    hsv = np.uint8([[[int(fdi * 137.5) % 180, 190, 230]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def render(levels, tile_h=420):
    rows = json.load(open(os.path.join(OUT_DIR, 'pairs.json')))
    for s in load_sets():
        _COCO[s[0]] = s
    index = []
    for r in rows:
        flagged = [p for p in r['pairs'] if p['same_arch'] and severity(p) in levels]
        if not flagged:
            continue
        _, coco, img_dir, fdi_of, _ = _COCO[r['set']]
        img = cv2.imread(os.path.join(img_dir, r['file']))
        if img is None:
            continue
        anns = {a['id']: a for a in coco.imgToAnns[r['image_id']]}
        h, w = img.shape[:2]
        for p in sorted(flagged, key=lambda p: -max(p['contain'], p['crown_contain'])):
            x0, y0, x1, y1 = p['box']
            mx, my = int(0.6 * (x1 - x0)) + 20, int(0.25 * (y1 - y0)) + 20
            cx0, cy0, cx1, cy1 = max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)
            sc = tile_h / (cy1 - cy0)
            size = (max(1, round((cx1 - cx0) * sc)), tile_h)
            base = cv2.resize(img[cy0:cy1, cx0:cx1], size, interpolation=cv2.INTER_CUBIC)

            def overlay(ann_ids, highlight):
                out = base.copy()
                ms = {}
                for aid in ann_ids:
                    a = anns[aid]
                    f = fdi_of.get(a['category_id'])
                    if f is None or not a.get('segmentation'):
                        continue
                    m = cv2.resize(coco.annToMask(a)[cy0:cy1, cx0:cx1], size, interpolation=cv2.INTER_NEAREST) > 0
                    if not m.any():
                        continue
                    ms[aid] = (m, f)
                    out[m] = (out[m] * 0.55 + np.array(tooth_color(f)) * 0.45).astype(np.uint8)
                if highlight and all(i in ms for i in p['ann']):
                    ov = ms[p['ann'][0]][0] & ms[p['ann'][1]][0]
                    out[ov] = (out[ov] * 0.25 + np.array([20, 20, 230]) * 0.75).astype(np.uint8)
                for aid, (m, f) in ms.items():
                    ctr, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(out, ctr, -1, tooth_color(f), 2 if aid in p['ann'] else 1, cv2.LINE_AA)
                    bx, by, bw, bh = cv2.boundingRect(max(ctr, key=cv2.contourArea))
                    org = (bx + bw // 2 - 10, by + bh // 2 + 5)
                    cv2.putText(out, str(f), org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(out, str(f), org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                return out

            tile = np.concatenate([base, overlay(list(anns), False), overlay(p['ann'], True)], 1)
            bar = np.full((44, tile.shape[1], 3), 20, np.uint8)
            stem = os.path.splitext(os.path.basename(r['file']))[0]
            txt = (f"{r['source']} {r['set']} {stem}  FDI {p['fdi'][0]}/{p['fdi'][1]}  contain={p['contain']:.2f} "
                   f"crown={p['crown_contain']:.2f} iou={p['iou']:.2f}")
            cv2.putText(bar, txt.encode('ascii', 'replace').decode(), (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (240, 240, 240), 1, cv2.LINE_AA)
            sev = severity(p)
            d = os.path.join(OUT_DIR, sev, r['source'].replace('/', '_'))
            os.makedirs(d, exist_ok=True)
            score = int(round(max(p['contain'], p['crown_contain']) * 100))
            name = f"{score:03d}_{r['set']}_{stem}_{p['fdi'][0]}-{p['fdi'][1]}.jpg"
            cv2.imwrite(os.path.join(d, name), np.concatenate([bar, tile], 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
            index.append(dict(severity=sev, source=r['source'], set=r['set'], file=r['file'], image=os.path.join(d, name),
                              **{k: p[k] for k in ('fdi', 'contain', 'crown_contain', 'iou', 'adjacent', 'same_fdi')}))
    index.sort(key=lambda x: -max(x['contain'], x['crown_contain']))
    json.dump(index, open(os.path.join(OUT_DIR, 'flagged_index.json'), 'w'), indent=1, ensure_ascii=False)
    print('rendered', len(index), '->', OUT_DIR)


def make_clean(out_dir=os.path.join(OUT_DIR, 'clean')):
    """pairs.json 기준으로 통합 데이터셋의 학습용 정리본 annotation을 만든다 (원본 파일은 수정하지 않음).

    - A(같은 번호 + IoU>=0.8 완전 중복): 두 주석 중 하나만 제거하고 영상은 유지
    - B/C(같은 악궁 쌍의 포함/심한 겹침), 같은 번호가 서로 다른 위치에 두 번(번호 오류): 영상 제외
    - D(의심)는 실제 총생이 대부분이라 유지
    산출: train_annotations_clean.json, train_excluded.json(검수 목록), valid_flagged.json(평가 시 제외 목록)
    """
    os.makedirs(out_dir, exist_ok=True)
    rows = json.load(open(os.path.join(OUT_DIR, 'pairs.json')))
    from rfdetr.datasets.xraypanoramic import label_to_fdi

    def decide(r, coco, fdi_of):
        drop_anns, reasons = set(), []
        for p in r['pairs']:
            if p['same_arch'] and p['same_fdi'] and p['iou'] >= 0.8:
                drop_anns.add(max(p['ann']))  # 완전 중복: 나중 주석 제거
        for p in r['pairs']:
            if not p['same_arch'] or set(p['ann']) & drop_anns:
                continue
            sev = severity(p)
            if sev == 'severe':
                kind = 'B_nested' if p['contain'] >= 0.8 else 'C_heavy_overlap'
                reasons.append(dict(type=kind, fdi=p['fdi'], contain=round(p['contain'], 3),
                                    crown_contain=round(p['crown_contain'], 3)))
        left = Counter(fdi_of[a['category_id']] for a in coco.imgToAnns[r['image_id']]
                       if a['id'] not in drop_anns and a['category_id'] in fdi_of)
        dup = sorted(f for f, n in left.items() if n > 1)
        if dup:
            reasons.append(dict(type='dup_fdi', fdi=dup))
        return drop_anns, reasons

    summary = {}
    for split in ('train', 'valid'):
        ann_path = os.path.join(DATA, split, 'annotations.json')
        coco = COCO(ann_path)
        fdi_of = {c['id']: int(label_to_fdi(np.array([c['id']]))[0]) for c in coco.dataset['categories']}
        drop_anns, excluded = set(), []
        for r in rows:
            if r['set'] != split:
                continue
            d, reasons = decide(r, coco, fdi_of)
            if reasons:
                excluded.append(dict(file=r['file'], image_id=r['image_id'], source=r['source'], reasons=reasons))
            else:
                drop_anns |= d
        stat = Counter()
        for e in excluded:
            stat[e['source']] += 1
            for t in {x['type'] for x in e['reasons']}:
                stat['type:' + t] += 1
        summary[split] = dict(images=len(coco.imgs), excluded=len(excluded), dedup_annotations=len(drop_anns),
                              by=dict(stat))
        if split == 'train':
            ex_ids = {e['image_id'] for e in excluded}
            data = json.load(open(ann_path))
            n_img, n_ann = len(data['images']), len(data['annotations'])
            data['images'] = [im for im in data['images'] if im['id'] not in ex_ids]
            data['annotations'] = [a for a in data['annotations']
                                   if a['image_id'] not in ex_ids and a['id'] not in drop_anns]
            json.dump(data, open(os.path.join(out_dir, 'train_annotations_clean.json'), 'w'))
            json.dump(excluded, open(os.path.join(out_dir, 'train_excluded.json'), 'w'), indent=1, ensure_ascii=False)
            summary[split].update(images_after=len(data['images']), annotations=f"{n_ann} -> {len(data['annotations'])}")
        else:
            json.dump(excluded, open(os.path.join(out_dir, 'valid_flagged.json'), 'w'), indent=1, ensure_ascii=False)
    json.dump(summary, open(os.path.join(out_dir, 'summary.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--render', action='store_true')
    ap.add_argument('--report', action='store_true', help='저장된 pairs.json으로 표만 다시 출력')
    ap.add_argument('--make_clean', action='store_true', help='학습용 정리본 annotation 생성')
    ap.add_argument('--levels', nargs='+', default=['severe', 'suspect'])
    a = ap.parse_args()
    if a.make_clean:
        make_clean()
    elif a.render:
        render(set(a.levels))
    elif a.report:
        report(json.load(open(os.path.join(OUT_DIR, 'pairs.json'))))
    else:
        run_audit()
