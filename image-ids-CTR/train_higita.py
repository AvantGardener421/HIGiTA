import argparse
import json
import logging
import os
import random
import time

import torch
import torch.optim as optim

from data.lmdbReader import lmdbDataset, resizeNormalize
from higita.config import build_config, apply_profile
from higita.dataset import HiGITADataset, build_loader
from higita.lexicon import (
    build_structure_vocab,
    ensure_stroke_lexicon,
    load_charset,
    load_radical_lexicon,
    load_stroke_lexicon,
)
from higita.model import HiGITAModel
from higita.split import ensure_split
from higita.trainer import build_class_text_bank, evaluate_top1, make_scaler, train_one_epoch

logger = logging.getLogger(__name__)


def _setup_logging():
    if logging.root.handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_class_items(
    chars,
    char2id,
    radical_map,
    radical2id,
    stroke_map,
    stroke2id,
    structure_map,
    structure2id,
    max_radical_len,
    max_stroke_len,
):
    items = []
    for ch in chars:
        if ch not in stroke_map or ch not in radical_map:
            continue
        radical_seq = list(radical_map[ch])[: max_radical_len - 1] + ["EOS"]
        seq = list(stroke_map[ch])[: max_stroke_len - 1] + ["EOS"]
        radical_ids = [radical2id.get(x, 0) for x in radical_seq]
        stroke_ids = [stroke2id.get(x, 0) for x in seq]
        items.append(
            {
                "class_id": char2id[ch],
                "structure_id": structure2id.get(structure_map.get(ch, "UNK_STRUCT"), 0),
                "radical_ids": torch.tensor(radical_ids, dtype=torch.long),
                "radical_length": len(radical_ids),
                "stroke_ids": torch.tensor(stroke_ids, dtype=torch.long),
                "stroke_length": len(stroke_ids),
            }
        )
    return items


def _pad_for_bank(items):
    max_rad_len = max([x["radical_ids"].numel() for x in items])
    max_stk_len = max([x["stroke_ids"].numel() for x in items])
    padded = []
    for x in items:
        rad = x["radical_ids"]
        stk = x["stroke_ids"]
        if rad.numel() < max_rad_len:
            rad = torch.cat([rad, torch.zeros(max_rad_len - rad.numel(), dtype=torch.long)], dim=0)
        if stk.numel() < max_stk_len:
            stk = torch.cat([stk, torch.zeros(max_stk_len - stk.numel(), dtype=torch.long)], dim=0)
        padded.append(
            {
                "class_id": x["class_id"],
                "structure_id": x["structure_id"],
                "radical_ids": rad,
                "radical_length": x["radical_length"],
                "stroke_ids": stk,
                "stroke_length": x["stroke_length"],
            }
        )
    return padded


def warm_start_visual(model, ckpt_path):
    if not os.path.isfile(ckpt_path):
        print("warm start skipped, no file:", ckpt_path)
        return
    raw = torch.load(ckpt_path, map_location="cpu")
    if isinstance(raw, dict) and "state_dict" in raw:
        raw = raw["state_dict"]
    src = {}
    for k, v in raw.items():
        if k.startswith("module."):
            k = k[len("module.") :]
        src[k] = v

    tgt = model.state_dict()
    loaded = 0
    for tk in list(tgt.keys()):
        if not tk.startswith("visual."):
            continue
        tv = tgt[tk]
        for sk, sv in src.items():
            if sv.shape == tv.shape and sk.endswith(tk.replace("visual.", "")):
                tgt[tk] = sv
                loaded += 1
                break
    model.load_state_dict(tgt, strict=False)
    print("visual warm-start params loaded:", loaded)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Hi-GITA style zero-shot recognizer")
    parser.add_argument("--profile", default="conservative", choices=["conservative", "aggressive"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = build_config()
    cfg["profile"] = args.profile
    apply_profile(cfg)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.device is not None:
        cfg["device"] = args.device

    os.makedirs(cfg["save_dir"], exist_ok=True)
    _setup_logging()
    log_path = os.path.join(cfg["save_dir"], "train_log.jsonl")
    set_seed(cfg["seed"])
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    ensure_stroke_lexicon(cfg["stroke_decompose_path"], cfg["stroke_source_path"])
    charset, char2id = load_charset(cfg["charset_path"])
    radical_map, radical_tokens, radical2id, structure_map = load_radical_lexicon(
        cfg["radical_decompose_path"], cfg["radical_alphabet_path"]
    )
    stroke_map, stroke_tokens, stroke2id = load_stroke_lexicon(cfg["stroke_decompose_path"])
    _, structure2id = build_structure_vocab()

    split_ref_dataset = lmdbDataset(cfg["train_lmdb"], resizeNormalize((cfg["image_size"], cfg["image_size"])))
    split = ensure_split(cfg, split_ref_dataset, charset)
    seen_chars = split["seen"]
    unseen_chars = split["unseen"]
    rare_chars = split["rare_unseen"]
    print("split:", json.dumps({k: len(v) if isinstance(v, list) else v for k, v in split.items()}, ensure_ascii=False))

    train_set = HiGITADataset(
        lmdb_root=cfg["train_lmdb"],
        image_size=cfg["image_size"],
        split_chars=seen_chars,
        char2id=char2id,
        radical_map=radical_map,
        radical2id=radical2id,
        stroke_map=stroke_map,
        stroke2id=stroke2id,
        structure_map=structure_map,
        structure2id=structure2id,
        max_radical_len=cfg["max_radical_len"],
        max_stroke_len=cfg["max_stroke_len"],
    )
    unseen_test_set = HiGITADataset(
        lmdb_root=cfg["test_lmdb"],
        image_size=cfg["image_size"],
        split_chars=unseen_chars,
        char2id=char2id,
        radical_map=radical_map,
        radical2id=radical2id,
        stroke_map=stroke_map,
        stroke2id=stroke2id,
        structure_map=structure_map,
        structure2id=structure2id,
        max_radical_len=cfg["max_radical_len"],
        max_stroke_len=cfg["max_stroke_len"],
    )
    rare_test_set = HiGITADataset(
        lmdb_root=cfg["test_lmdb"],
        image_size=cfg["image_size"],
        split_chars=rare_chars,
        char2id=char2id,
        radical_map=radical_map,
        radical2id=radical2id,
        stroke_map=stroke_map,
        stroke2id=stroke2id,
        structure_map=structure_map,
        structure2id=structure2id,
        max_radical_len=cfg["max_radical_len"],
        max_stroke_len=cfg["max_stroke_len"],
    )
    print("dataset sizes train/unseen/rare:", len(train_set), len(unseen_test_set), len(rare_test_set))
    print("config: O=3 fixed | resnet_pretrained={}".format(cfg["resnet_pretrained"]))

    train_loader = build_loader(train_set, cfg["batch_size"], True, cfg["num_workers"])
    unseen_loader = build_loader(unseen_test_set, cfg["batch_size"], False, cfg["num_workers"])
    rare_loader = build_loader(rare_test_set, cfg["batch_size"], False, cfg["num_workers"])

    model = HiGITAModel(
        hidden_dim=cfg["hidden_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        resnet_pretrained=cfg["resnet_pretrained"],
        radical_vocab_size=len(radical_tokens),
        stroke_vocab_size=len(stroke_tokens),
        structure_vocab_size=len(structure2id),
    ).to(device)
    warm_start_visual(model, cfg["weight_init_path"])

    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"])
    scaler = make_scaler(cfg)

    unseen_items = _pad_for_bank(
        make_class_items(
            unseen_chars,
            char2id,
            radical_map,
            radical2id,
            stroke_map,
            stroke2id,
            structure_map,
            structure2id,
            cfg["max_radical_len"],
            cfg["max_stroke_len"],
        )
    )
    rare_items = _pad_for_bank(
        make_class_items(
            rare_chars,
            char2id,
            radical_map,
            radical2id,
            stroke_map,
            stroke2id,
            structure_map,
            structure2id,
            cfg["max_radical_len"],
            cfg["max_stroke_len"],
        )
    )

    best_unseen = -1.0
    with open(log_path, "a", encoding="utf-8", buffering=1) as logf:
        for epoch in range(cfg["epochs"]):
            epoch_start = time.time()
            train_start = time.time()
            train_stats = train_one_epoch(model, train_loader, optimizer, scaler, cfg, device)
            train_time_s = time.time() - train_start

            eval_start = time.time()
            unseen_class_ids, unseen_text_bank = build_class_text_bank(model, unseen_items, device)
            rare_class_ids, rare_text_bank = build_class_text_bank(model, rare_items, device)
            unseen_acc = evaluate_top1(model, unseen_loader, unseen_class_ids, unseen_text_bank, device)
            rare_acc = evaluate_top1(model, rare_loader, rare_class_ids, rare_text_bank, device)
            eval_time_s = time.time() - eval_start
            epoch_time_s = time.time() - epoch_start
            lr = optimizer.param_groups[0]["lr"]
            throughput = float(len(train_set)) / max(train_time_s, 1e-6)

            log_record = {
                "epoch": epoch + 1,
                "epochs": cfg["epochs"],
                "lr": lr,
                "loss": train_stats["loss"],
                "loss_s": train_stats["loss_s"],
                "loss_shat": train_stats["loss_shat"],
                "loss_r": train_stats["loss_r"],
                "loss_rhat": train_stats["loss_rhat"],
                "loss_u": train_stats["loss_u"],
                "optimizer_steps": train_stats["optimizer_steps"],
                "unseen_top1": unseen_acc,
                "rare_unseen_top1": rare_acc,
                "train_time_s": train_time_s,
                "eval_time_s": eval_time_s,
                "epoch_time_s": epoch_time_s,
                "samples_per_sec": throughput,
            }
            logger.info(
                "epoch %d/%d | lr %.2e | loss %.4f "
                "(s %.4f, sh %.4f, r %.4f, rh %.4f, u %.4f) | "
                "unseen %.4f | rare %.4f | "
                "train %.1fs eval %.1fs total %.1fs | %.1f samp/s",
                epoch + 1,
                cfg["epochs"],
                lr,
                train_stats["loss"],
                train_stats["loss_s"],
                train_stats["loss_shat"],
                train_stats["loss_r"],
                train_stats["loss_rhat"],
                train_stats["loss_u"],
                unseen_acc,
                rare_acc,
                train_time_s,
                eval_time_s,
                epoch_time_s,
                throughput,
            )
            logf.write(json.dumps(log_record, ensure_ascii=False) + "\n")

            if unseen_acc > best_unseen:
                best_unseen = unseen_acc
                save_path = os.path.join(cfg["save_dir"], "best_higita.pth")
                torch.save({"model": model.state_dict(), "cfg": cfg, "split": split}, save_path)
                logger.info("saved best unseen_top1=%.4f -> %s", unseen_acc, save_path)


if __name__ == "__main__":
    main()
