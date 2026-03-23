import json
import os
import random
from collections import defaultdict


def class_frequency(dataset, charset):
    char_set = set(charset)
    freq = defaultdict(int)
    for i in range(len(dataset)):
        _, label, _ = dataset[i]
        ch = label.replace("$", "")
        if ch in char_set:
            freq[ch] += 1
    return freq


def build_zero_shot_split(charset, freq_map, seen_classes, rare_unseen_classes, seed):
    if seen_classes <= 0 or seen_classes >= len(charset):
        raise ValueError("seen_classes must be in (0, num_classes)")
    rng = random.Random(seed)
    classes = list(charset)
    rng.shuffle(classes)

    seen = sorted(classes[:seen_classes])
    unseen = sorted(classes[seen_classes:])

    # rare-unseen by global frequency in training data, from low to high
    unseen_with_freq = [(ch, freq_map.get(ch, 0)) for ch in unseen]
    unseen_with_freq = sorted(unseen_with_freq, key=lambda x: (x[1], x[0]))
    rare = [x[0] for x in unseen_with_freq[: min(rare_unseen_classes, len(unseen_with_freq))]]

    return {
        "seed": seed,
        "num_classes": len(charset),
        "seen_classes": seen_classes,
        "unseen_classes": len(unseen),
        "seen": seen,
        "unseen": unseen,
        "rare_unseen": sorted(rare),
    }


def split_path(cfg):
    return os.path.join(cfg["split_dir"], cfg["split_file"])


def ensure_split(cfg, train_dataset, charset):
    path = split_path(cfg)
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    freq = class_frequency(train_dataset, charset)
    split = build_zero_shot_split(
        charset=charset,
        freq_map=freq,
        seen_classes=cfg["seen_classes"],
        rare_unseen_classes=cfg["rare_unseen_classes"],
        seed=cfg["seed"],
    )
    os.makedirs(cfg["split_dir"], exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=2)
    return split
