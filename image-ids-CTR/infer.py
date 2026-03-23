#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CTR 推理：默认使用同目录下 config_infer.py（可用 --config 指定其它配置文件）。
不调用 util.saver / must_in_screen，不删除已有 history；仅创建 history/<exp_name> 写入结果。
运行前请在工作目录 image-ids-CTR 下执行，或自举 chdir 至本脚本所在目录。
"""
import argparse
import importlib.util
import os
import sys
import types

import torch
import torch.nn as nn


def _load_config_dict(config_path: str):
    spec = importlib.util.spec_from_file_location("_infer_user_config", config_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "config"):
        raise ValueError("配置文件必须定义顶层变量 config (dict)")
    return mod.config


def _install_config_module(config_dict):
    m = types.ModuleType("config")
    m.config = config_dict
    sys.modules["config"] = m


@torch.no_grad()
def run_eval(model, test_loader, text_features, alphabet, config, converter, tensor2str):
    exp = config["exp_name"]
    out_dir = os.path.join("history", exp)
    os.makedirs(out_dir, exist_ok=True)

    model.eval()
    print("Start Eval!")
    dataloader = iter(test_loader)
    test_loader_len = len(test_loader)
    print("test batches:", test_loader_len)

    result_path = os.path.join(out_dir, "result_infer.txt")
    result_file = open(result_path, "w", encoding="utf-8")

    correct = 0
    total = 0
    end_idx = len(alphabet) - 1

    for iteration in range(test_loader_len):
        data = dataloader.next()
        image, label, _ = data
        image = image.cuda()
        image = torch.nn.functional.interpolate(
            image, size=(config["imageH"], config["imageW"])
        )

        length, text_input, text_gt, string_label = converter(label)
        max_length = max(length)
        batch = image.shape[0]
        pred = torch.zeros(batch, 1).long().cuda()
        image_features = None
        prob = torch.zeros(batch, max_length).float()

        for i in range(max_length):
            length_tmp = torch.zeros(batch).long().cuda() + i + 1
            result = model(image, length_tmp, pred, conv_feature=image_features, test=True)
            prediction = result["pred"][:, -1:, :].squeeze()
            prediction = prediction / prediction.norm(dim=1, keepdim=True)
            prediction = prediction @ text_features.t()
            now_pred = torch.max(torch.softmax(prediction, 1), 1)[1]
            prob[:, i] = torch.max(torch.softmax(prediction, 1), 1)[0]
            pred = torch.cat((pred, now_pred.view(-1, 1)), 1)
            image_features = result["conv"]

        text_gt_list = []
        start = 0
        for i in length:
            text_gt_list.append(text_gt[start : start + i])
            start += i

        text_pred_list = []
        text_prob_list = []
        for i in range(batch):
            now_pred = []
            for j in range(max_length):
                if pred[i][j] != end_idx:
                    now_pred.append(pred[i][j])
                else:
                    break
            text_pred_list.append(torch.Tensor(now_pred)[1:].long().cuda())
            overall_prob = 1.0
            for j in range(len(now_pred)):
                overall_prob *= prob[i][j]
            text_prob_list.append(overall_prob)

        for i in range(batch):
            state = False
            pred_str = tensor2str(text_pred_list[i])
            gt_str = tensor2str(text_gt_list[i])
            if pred_str == gt_str:
                correct += 1
                state = True
            total += 1
            line = "{} | {} | {} | {} | {} | {}".format(
                total, pred_str, gt_str, state, text_prob_list[i], correct / total
            )
            print(line)
            result_file.write(
                "{} | {} | {} | {} | {}\n".format(
                    total, pred_str, gt_str, state, text_prob_list[i]
                )
            )

    result_file.close()
    acc = correct / total if total else 0.0
    print("ACC : {}".format(acc))
    with open(os.path.join(out_dir, "record_infer.txt"), "a", encoding="utf-8") as f:
        f.write("ACC : {}\n".format(acc))
    print("Wrote:", result_path)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_cfg = os.path.join(script_dir, "config_infer.py")

    parser = argparse.ArgumentParser(description="Image-IDS CTR 推理（LMDB 测试集）")
    parser.add_argument(
        "--config",
        default=default_cfg,
        help="推理配置 .py 路径，默认：同目录 config_infer.py",
    )
    args = parser.parse_args()

    config_path = os.path.abspath(args.config)
    if not os.path.isfile(config_path):
        print("找不到配置文件:", config_path)
        sys.exit(1)

    os.chdir(script_dir)

    config = _load_config_dict(config_path)
    _install_config_module(config)

    from util import (  # noqa: E402
        convert_char,
        converter,
        get_alphabet,
        get_data_package,
        get_radical_alphabet,
        tensor2str,
    )
    from model.clip import CLIP  # noqa: E402
    from model.transformer import Transformer  # noqa: E402

    resume = (config.get("resume") or "").strip()
    if not resume:
        print("config 中 resume 为空，请指定 CTR 权重路径（如 best_model.pth）")
        sys.exit(1)
    if not os.path.isfile(resume):
        print("找不到权重文件:", os.path.abspath(resume))
        sys.exit(1)

    alphabet = get_alphabet()
    radical_alphabet = get_radical_alphabet()

    _, test_loader = get_data_package()

    model = Transformer().cuda()
    model = nn.DataParallel(model)
    model.load_state_dict(torch.load(resume))
    print("Loaded CTR:", os.path.abspath(resume))

    clip_model = CLIP(
        embed_dim=2048,
        context_length=30,
        vocab_size=len(radical_alphabet),
        transformer_width=512,
        transformer_heads=8,
        transformer_layers=12,
    ).cuda()
    clip_model = nn.DataParallel(clip_model)
    clip_model.load_state_dict(torch.load(config["radical_model"]), strict=False)

    char_file = open(config["alpha_path"], "r").read()
    chars = list(char_file)
    tmp_text = convert_char(chars)
    text_features = []
    iters = len(chars) // 100
    text_features.append(torch.zeros([1, 2048]).cuda())
    for i in range(iters + 1):
        s = i * 100
        e = (i + 1) * 100
        if e > len(chars):
            e = len(chars)
        text_features_tmp = clip_model.module.encode_text(tmp_text[s:e])
        text_features.append(text_features_tmp)
    text_features.append(torch.ones([1, 2048]).cuda())
    text_features = torch.cat(text_features, dim=0).detach()

    torch.cuda.empty_cache()
    run_eval(model, test_loader, text_features, alphabet, config, converter, tensor2str)


if __name__ == "__main__":
    main()
