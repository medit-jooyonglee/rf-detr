"""학습 데이터 로더 비용 프로파일.

체크포인트에 저장된 학습 args로 train dataset을 그대로 만들고
  1) 샘플 1개 로딩 시간 분포 (소스/종류별)
  2) cProfile 상위 함수 (어디에 시간이 드는지)
  3) DataLoader num_workers별 batch 처리 속도
를 측정한다. GPU 불필요.

Run:
  PYTHONPATH=. /opt/conda/bin/python rfdetr/scripts/profile_dataloader.py --n 300 --workers 0 4 8
"""
import argparse
import cProfile
import io
import os
import pstats
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

CKPT = 'outputs/peri_data_fusion_1127_edge_ft/checkpoint.pth'


def build_train_dataset(overrides=None, train_annotations=None):
    from rfdetr.datasets import build_dataset
    args = torch.load(CKPT, map_location='cpu', weights_only=False)['args']
    for k, v in (overrides or {}).items():
        setattr(args, k, v)
    if train_annotations:
        args.coco_directories = [(args.coco_directories[0][0], train_annotations)]
    return build_dataset('train', args, args.resolution), args


def seed_worker(worker_id):
    seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    np.random.seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--workers', type=int, nargs='*', default=[0, 4, 8])
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--batches', type=int, default=120)
    ap.add_argument('--profile', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--cache', type=str, default=None, help='dataset coco_cache 값: ram 또는 디렉터리')
    args = ap.parse_args()

    torch.set_num_threads(4)
    ds, targs = build_train_dataset({'coco_cache': args.cache} if args.cache else None)
    print(f'dataset len={len(ds)} cache={args.cache}')
    rng = np.random.RandomState(0)
    idxs = rng.choice(len(ds), size=min(args.n, len(ds)), replace=False)

    if args.profile:
        np.random.seed(0)
        times = []
        pr = cProfile.Profile()
        for i in idxs:
            t = time.perf_counter()
            pr.enable()
            ds[int(i)]
            pr.disable()
            times.append(time.perf_counter() - t)
        times = np.array(times) * 1e3
        print(f'single sample ms: mean={times.mean():.1f} p50={np.median(times):.1f} p90={np.percentile(times, 90):.1f} '
              f'max={times.max():.1f}  -> batch{args.batch_size} ~{times.mean() * args.batch_size:.0f} ms (workers=0)')
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats('cumulative').print_stats(45)
        print(s.getvalue())
        if args.cache:
            np.random.seed(0)
            t2 = []
            for i in idxs:
                t = time.perf_counter()
                ds[int(i)]
                t2.append(time.perf_counter() - t)
            t2 = np.array(t2) * 1e3
            print(f'[cache warm] single sample ms: mean={t2.mean():.1f} p50={np.median(t2):.1f} p90={np.percentile(t2, 90):.1f}')

    from rfdetr.util import misc as utils
    for nw in args.workers:
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=utils.collate_fn,
                            num_workers=nw, worker_init_fn=seed_worker, drop_last=True,
                            persistent_workers=nw > 0)
        for rep in range(2 if args.cache else 1):
            it = iter(loader)
            next(it)
            t = time.perf_counter()
            n = 0
            for _ in range(args.batches):
                try:
                    next(it)
                except StopIteration:
                    break
                n += 1
            dt = (time.perf_counter() - t) / max(1, n)
            print(f'num_workers={nw} pass{rep}: {dt * 1e3:.0f} ms / batch ({n} batches)', flush=True)
        del loader


if __name__ == '__main__':
    main()
