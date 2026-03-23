import json
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.lmdbReader import lmdbDataset, resizeNormalize
from higita.config import build_config, apply_profile
from higita.lexicon import ensure_stroke_lexicon, load_charset
from higita.split import ensure_split, split_path


def main():
    cfg = build_config()
    apply_profile(cfg)
    ensure_stroke_lexicon(cfg["stroke_decompose_path"], cfg["stroke_source_path"])
    charset, _ = load_charset(cfg["charset_path"])
    ds = lmdbDataset(cfg["train_lmdb"], resizeNormalize((cfg["image_size"], cfg["image_size"])))
    split = ensure_split(cfg, ds, charset)
    path = split_path(cfg)
    print("wrote split:", path)
    print(json.dumps({k: len(v) if isinstance(v, list) else v for k, v in split.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
