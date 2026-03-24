#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将「图像 + 同基名 .txt 标注」目录转为 image-ids-CTR/data/lmdbReader.py 可读 LMDB。

键约定与常见 CRNN 数据一致：
  - num-samples: 样本总数（ASCII 数字）
  - image-%09d: 图像二进制（与磁盘格式一致，如 PNG）
  - label-%09d: UTF-8 文本（读入后 lmdbReader 会追加 '$' 并做 strQ2B）

用法:
  # 全部写入一个 LMDB
  python scripts/img_txt_to_lmdb.py --input datasets/hwdb-test --output datasets/hwdb-test.lmdb

  # 同一目录随机划分训练/测试（适合无官方划分的自建数据；HWDB 请对 trn/tst 各跑一次，勿随机划分）
  python scripts/img_txt_to_lmdb.py --input datasets/all --output datasets/train.lmdb \\
      --output_test datasets/test.lmdb --test_ratio 0.1 --seed 42
"""
from __future__ import print_function

import argparse
import os
import random
import sys

import lmdb

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}


def write_cache(env, cache):
    with env.begin(write=True) as txn:
        for k, v in cache.items():
            if not isinstance(k, bytes):
                k = k.encode("utf-8") if isinstance(k, str) else k
            txn.put(k, v)


def collect_pairs(root):
    by_stem = {}
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if not os.path.isfile(path):
            continue
        base, ext = os.path.splitext(name)
        ext = ext.lower()
        if ext in IMG_EXT:
            by_stem.setdefault(base, {})["img"] = path
        elif ext == ".txt":
            by_stem.setdefault(base, {})["txt"] = path
    pairs = []
    for stem in sorted(by_stem.keys()):
        d = by_stem[stem]
        if "img" not in d or "txt" not in d:
            continue
        pairs.append((d["img"], d["txt"]))
    return pairs


def _load_pair(img_path, txt_path):
    with open(txt_path, "rb") as f:
        raw = f.read().decode("utf-8").strip()
    if not raw:
        return None
    with open(img_path, "rb") as f:
        image_bin = f.read()
    return image_bin, raw.encode("utf-8")


def build_lmdb(pairs, out, map_size):
    """pairs: list of (img_path, txt_path)."""
    if os.path.exists(out):
        print("output already exists, remove it first:", out, file=sys.stderr)
        sys.exit(1)
    os.makedirs(out)
    env = lmdb.open(out, map_size=map_size)

    cache = {}
    cnt = 1
    for img_path, txt_path in pairs:
        loaded = _load_pair(img_path, txt_path)
        if loaded is None:
            print("skip empty label:", txt_path)
            continue
        image_bin, label_bytes = loaded

        cache["image-%09d" % cnt] = image_bin
        cache["label-%09d" % cnt] = label_bytes

        if cnt % 1000 == 0:
            write_cache(env, cache)
            cache = {}
            print("written", cnt, "->", out)
        cnt += 1

    n = cnt - 1
    cache["num-samples"] = str(n).encode("ascii")
    write_cache(env, cache)
    env.sync()
    env.close()
    print("Created LMDB with %d samples -> %s" % (n, out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="image-ids-CTR/datasets/HWDB1.1-webdataset/webdataset", help="含同名 .png/.jpg 与 .txt 的目录")
    ap.add_argument("--output", default='image-ids-CTR/datasets/hwdb-lmdb/train.lmdb', help="输出 LMDB 目录；划分时作为训练集路径")
    ap.add_argument(
        "--output_test",
        default='image-ids-CTR/datasets/hwdb-lmdb/test.lmdb',
        help="若与 --test_ratio 同用，写出测试集 LMDB 到此路径",
    )
    ap.add_argument(
        "--test_ratio",
        type=float,
        default=0.1,
        help="0~1，测试集占比；设置后必须同时提供 --output_test，并在打乱后划分",
    )
    ap.add_argument("--seed", type=int, default=42, help="划分时的随机种子")
    ap.add_argument(
        "--map_gb",
        type=float,
        default=1.0,
        help="LMDB map_size（GB），数据很大时调大",
    )
    args = ap.parse_args()

    root = os.path.abspath(args.input)
    out_train = os.path.abspath(args.output)
    if not os.path.isdir(root):
        print("input is not a directory:", root, file=sys.stderr)
        sys.exit(1)

    if args.test_ratio is not None:
        if args.output_test is None:
            print("with --test_ratio you must set --output_test", file=sys.stderr)
            sys.exit(1)
        if not (0.0 < args.test_ratio < 1.0):
            print("--test_ratio must be in (0, 1)", file=sys.stderr)
            sys.exit(1)

    pairs = collect_pairs(root)
    if not pairs:
        print("no image+txt pairs found under", root, file=sys.stderr)
        sys.exit(1)

    map_size = int(args.map_gb * (1024 ** 3))

    if args.test_ratio is None:
        build_lmdb(pairs, out_train, map_size)
        return

    out_test = os.path.abspath(args.output_test)
    rng = random.Random(args.seed)
    pairs = list(pairs)
    rng.shuffle(pairs)
    n_test = max(1, int(len(pairs) * args.test_ratio))
    if n_test >= len(pairs):
        print("test_ratio too large: would empty train set", file=sys.stderr)
        sys.exit(1)
    test_pairs = pairs[:n_test]
    train_pairs = pairs[n_test:]
    print(
        "split: train %d, test %d (ratio=%.4f, seed=%d)"
        % (len(train_pairs), len(test_pairs), args.test_ratio, args.seed)
    )
    build_lmdb(train_pairs, out_train, map_size)
    build_lmdb(test_pairs, out_test, map_size)


if __name__ == "__main__":
    main()
