import torch
from torch.utils.data import Dataset, DataLoader

from data.lmdbReader import lmdbDataset, resizeNormalize
from pathlib import Path
from tqdm import tqdm
import pickle

class HiGITADataset(Dataset):
    def __init__(
        self,
        lmdb_root,
        image_size,
        split_chars,
        char2id,
        radical_map,
        radical2id,
        stroke_map,
        stroke2id,
        structure_map,
        structure2id,
        max_radical_len=50,
        max_stroke_len=50,
    ):
        self.lmdb_root = lmdb_root
        self.inner = lmdbDataset(lmdb_root, resizeNormalize((image_size, image_size)))
        self.allowed = set(split_chars)
        self.char2id = char2id
        self.radical_map = radical_map
        self.radical2id = radical2id
        self.stroke_map = stroke_map
        self.stroke2id = stroke2id
        self.structure_map = structure_map
        self.structure2id = structure2id
        self.max_radical_len = max_radical_len
        self.max_stroke_len = max_stroke_len

        self.indices = []
        lmdb_name = Path(lmdb_root).stem                    # train 或 test
        cache_dir = Path(lmdb_root).parent / "indices_cache"
        cache_dir.mkdir(exist_ok=True, parents=True)
        
        cache_path = cache_dir / f"indices_{lmdb_name}_{len(self.allowed)}_seen3000.pkl"
        
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                self.indices = pickle.load(f)
            print(f"✅ 已加载缓存 indices: {len(self.indices)} 条 | {cache_path.name}")
        else:
            print(f"🔄 首次构建 indices（仅这一次，会慢几分钟）...")
            self.indices = []
            for i in tqdm(range(len(self.inner)), desc=f"过滤 {lmdb_name}"):
                try:
                    _, label, _ = self.inner[i]
                    ch = label.replace("$", "")
                    if (ch in self.allowed and 
                        ch in self.char2id and 
                        ch in self.radical_map and 
                        ch in self.stroke_map):
                        self.indices.append(i)
                except Exception as e:
                    continue  # 跳过坏样本
            
            # 保存缓存
            with open(cache_path, "wb") as f:
                pickle.dump(self.indices, f)
            print(f"✅ 缓存已保存: {cache_path}")

    def __len__(self):
        return len(self.indices)

    def _encode_radical(self, ch):
        toks = list(self.radical_map[ch])[: self.max_radical_len - 1] + ["EOS"]
        ids = [self.radical2id.get(t, 0) for t in toks]
        return ids

    def _encode_stroke(self, ch):
        seq = list(self.stroke_map[ch])[: self.max_stroke_len - 1] + ["EOS"]
        ids = [self.stroke2id.get(t, 0) for t in seq]
        return ids

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        image, label, _ = self.inner[real_idx]
        ch = label.replace("$", "")

        sample = {
            "image": image,
            "char": ch,
            "class_id": self.char2id[ch],
            "radical_ids": self._encode_radical(ch),
            "stroke_ids": self._encode_stroke(ch),
            "structure_id": self.structure2id.get(self.structure_map.get(ch, "UNK_STRUCT"), 0),
        }
        return sample


def _pad_1d(seqs, pad_value=0):
    max_len = max(len(x) for x in seqs)
    out = torch.full((len(seqs), max_len), pad_value, dtype=torch.long)
    lengths = torch.zeros(len(seqs), dtype=torch.long)
    for i, seq in enumerate(seqs):
        lengths[i] = len(seq)
        out[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return out, lengths


def collate_higita(batch):
    images = torch.stack([x["image"] for x in batch], dim=0)
    class_ids = torch.tensor([x["class_id"] for x in batch], dtype=torch.long)
    structure_ids = torch.tensor([x["structure_id"] for x in batch], dtype=torch.long)
    radical_ids, radical_lengths = _pad_1d([x["radical_ids"] for x in batch], pad_value=0)
    stroke_ids, stroke_lengths = _pad_1d([x["stroke_ids"] for x in batch], pad_value=0)
    chars = [x["char"] for x in batch]
    return {
        "images": images,
        "class_ids": class_ids,
        "structure_ids": structure_ids,
        "radical_ids": radical_ids,
        "radical_lengths": radical_lengths,
        "stroke_ids": stroke_ids,
        "stroke_lengths": stroke_lengths,
        "chars": chars,
    }


def build_loader(dataset, batch_size, shuffle, num_workers):
    kw = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_higita,
    )
    if num_workers > 0:
        kw["persistent_workers"] = True
        kw["prefetch_factor"] = 2
    return DataLoader(**kw)
