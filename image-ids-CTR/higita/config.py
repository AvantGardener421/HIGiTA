import os


def _root_dir():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_config():
    root = _root_dir()
    cfg = {
        "seed": 3407,
        "charset_name": "3755",
        "profile": "conservative",  # conservative | aggressive
        "device": "cuda",
        "num_workers": 4,
        "image_size": 128,
        "max_stroke_len": 50,
        "max_radical_len": 50,
        "hidden_dim": 256,
        "num_heads": 8,
        "num_layers": 3,
        "resnet_pretrained": True,
        "dropout": 0.1,
        "alpha": 1.0,
        "beta": 0.1,
        "gamma": 1.0,
        "fcc_lambda": 5.0,
        "epochs": 30,
        "grad_accum_steps": 1,
        # None: 每 epoch 约 10 条进度；正整数: 每 N 个 batch 一条；0: 仅保留 train_one_epoch 结束汇总
        "train_log_every_batches": None,
        "amp": True,
        "use_grad_checkpointing": False,
        "save_dir": os.path.join(root, "history", "higita_3755hwdb_1st_try"),
        "train_lmdb": os.path.join(root, "datasets", "hwdb-lmdb", "train.lmdb"),
        "test_lmdb": os.path.join(root, "datasets", "hwdb-lmdb", "test.lmdb"),
        "charset_path": os.path.join(root, "CCR-CLIP", "data", "char_3755.txt"),
        "radical_decompose_path": os.path.join(root, "data", "decompose.txt"),
        "radical_alphabet_path": os.path.join(root, "data", "radical_all_Chinese.txt"),
        "stroke_decompose_path": os.path.join(root, "data", "decompose-stroke-3755.txt"),
        "stroke_source_path": os.path.abspath(
            os.path.join(root, "..", "stroke-level-decomposition", "data", "decompose-stroke-3755.txt")
        ),
        "split_dir": os.path.join(root, "higita", "splits"),
        "split_file": "zs_seen3000_unseen755_seed3407.json",
        "seen_classes": 3000,
        "rare_unseen_classes": 200,
        "weight_init_path": os.path.join(root, "pretrained", "best_model.pth"),
    }
    apply_profile(cfg)
    return cfg


def apply_profile(cfg):
    profile = cfg.get("profile", "conservative")
    if profile == "aggressive":
        cfg["batch_size"] = 96
        cfg["lr"] = 2e-4
        cfg["grad_accum_steps"] = 1
        cfg["amp"] = True
        cfg["use_grad_checkpointing"] = True
    else:
        cfg["batch_size"] = 40
        cfg["lr"] = 1e-4
        cfg["grad_accum_steps"] = 2
        cfg["amp"] = True
        cfg["use_grad_checkpointing"] = False
    return cfg
