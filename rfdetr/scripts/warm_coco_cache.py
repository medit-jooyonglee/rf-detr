"""coco_cache(디스크)를 미리 전부 채운다. 학습 첫 epoch이 느려지지 않게 하거나 여러 run이 같은 cache를 공유할 때 사용.

Run:
  PYTHONPATH=. /opt/conda/bin/python rfdetr/scripts/warm_coco_cache.py --cache outputs/cache/coco_masks --workers 16
"""
import argparse
import time
from multiprocessing import Pool

from rfdetr.scripts.profile_dataloader import build_train_dataset

_DS = None


def _init():
    import torch
    torch.set_num_threads(1)  # 프로세스마다 코어 수만큼 스레드를 띄우면 서로 경합해 오히려 느려진다


def _fill(i):
    _DS._load_coco_sample(i)
    return i


def main():
    global _DS
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--train_annotations', default=None, help='coco_directories의 annotation 경로 override')
    a = ap.parse_args()
    overrides = {'coco_cache': a.cache}
    ds, args = build_train_dataset(overrides, train_annotations=a.train_annotations)
    _DS = ds.base_datset
    n = len(_DS.coco_apis)
    t = time.time()
    with Pool(a.workers, initializer=_init) as pool:
        for k, _ in enumerate(pool.imap_unordered(_fill, range(n), chunksize=8)):
            if k % 500 == 0:
                print(k, '/', n, flush=True)
    print(f'done {n} samples in {time.time() - t:.0f}s -> {_DS._coco_cache_dir}')


if __name__ == '__main__':
    main()
