## Chinese Text Recognition with A Pre-Trained CLIP-Like Model Through Image-IDS Aligning

This is the code of the ICCV2023 paper "Chinese Text Recognition with A Pre-Trained CLIP-Like Model Through Image-IDS Aligning" (Oral).

![architecture](./architecture.png)

## Dependencies
Use the configuration file "env.yaml" to create the environment.
```python
conda env create -f env.yaml
```

## PyTorch 与 GPU（RTX 3090 / 30 系、40 系等）

从 PyPI 默认装到的 `torch` 常为 **CUDA 10.2（cu102）**，**不含 sm_86**，会出现：

`CUDA error: no kernel image is available for execution on the device`

**已有环境 `transformer` 时，在同一环境中覆盖安装 CUDA 11.3 版（与代码里 1.10.x API 一致）：**

```bash
conda activate transformer
pip uninstall torch torchvision -y
pip install torch==1.10.2+cu113 torchvision==0.11.3+cu113 \
  -f https://download.pytorch.org/whl/torch_stable.html
```

**验证：**

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"
```

应看到 `cu113` 且架构列表中含 `sm_86`（或与当前显卡匹配）。**驱动**需支持 CUDA 11.x（一般 3090 机器已满足）。

若希望用较新 PyTorch，可另建 Python 3.10+ 环境并从 [PyTorch 官网](https://pytorch.org/get-started/locally/) 选择 CUDA 11.8/12.x，再按需重装本目录 `pip` 依赖（注意与 Python 版本的兼容性）。

## Download
* The pre-trained CCR-CLIP model is available in  [BaiduCloud](https://pan.baidu.com/s/1SOkVASfDDh_oagvP2Jy2IQ)(pw:5qfm).
* The adopted CTR datasets are derived from the [CTR Benchmark](https://arxiv.org/abs/2112.15093).
* Following [SDN](https://arxiv.org/abs/2106.11613), we have conducted experiments on three types of CCR datasets. They can be accessed in [link](https://github.com/FudanVI/FudanOCR/tree/main/stroke-level-decomposition).

## Training
* Execute the following command to train the CCR-CLIP model.
```python
CUDA_VISIBLE_DEVICES=GPU_NUM python ./CCR-CLIP/main.py
```
* After pre-training the CCR-CLIP model, the canonical representation of each Chinese character can be obtained. Then, the learned representations are used as the supervision for training the CTR model.
```python
CUDA_VISIBLE_DEVICES=GPU_NUM python train.py
```

## Hi-GITA-style zero-shot training (new)

This repository now includes an independent `higita/` pipeline for a Hi-GITA-style
multi-granularity training route on HWDB LMDB.

1) Generate or reuse the reproducible split file:
```bash
python higita/make_split.py
```

2) Train with a single profile switch:
```bash
# stable on single 3090
CUDA_VISIBLE_DEVICES=0 python train_higita.py --profile conservative

# higher throughput
CUDA_VISIBLE_DEVICES=0 python train_higita.py --profile aggressive
```

Output metrics include:
- `unseen_top1`: zero-shot unseen classes
- `rare_unseen_top1`: rare-unseen subset

## Citation
```python
@inproceedings{yu2023chinese,
  title={Chinese Text Recognition with A Pre-Trained CLIP-Like Model Through Image-IDS Aligning},
  author={Yu, Haiyang and Wang, Xiaocong and Li, Bin and Xue, Xiangyang},
  booktitle={ICCV},
  year={2023},
}
```
