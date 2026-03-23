import os
import shutil


IDS_STRUCTURES = ["⿰", "⿱", "⿲", "⿳", "⿴", "⿵", "⿶", "⿷", "⿸", "⿹", "⿺", "⿻"]


def ensure_stroke_lexicon(stroke_path, source_path):
    if os.path.isfile(stroke_path):
        return
    os.makedirs(os.path.dirname(stroke_path), exist_ok=True)
    if not os.path.isfile(source_path):
        raise FileNotFoundError("stroke lexicon not found: {}".format(source_path))
    shutil.copyfile(source_path, stroke_path)


def load_charset(charset_path):
    chars = list(open(charset_path, "r", encoding="utf-8").read().strip())
    char2id = {}
    for idx, ch in enumerate(chars):
        char2id[ch] = idx
    return chars, char2id


def load_radical_lexicon(radical_path, alphabet_path):
    radical_tokens = ["PAD"]
    for line in open(alphabet_path, "r", encoding="utf-8").readlines():
        tk = line.strip("\n")
        if tk:
            radical_tokens.append(tk)
    radical_tokens.append("EOS")
    radical2id = {}
    for i, tk in enumerate(radical_tokens):
        radical2id[tk] = i

    radical_map = {}
    structure_map = {}
    for line in open(radical_path, "r", encoding="utf-8").readlines():
        line = line.strip("\n")
        if not line or ":" not in line:
            continue
        ch, raw = line.split(":", 1)
        tokens = [x for x in raw.strip().split(" ") if x]
        if not tokens:
            continue
        radical_map[ch] = tokens
        structure = "UNK_STRUCT"
        for tk in tokens:
            if tk in IDS_STRUCTURES:
                structure = tk
                break
        structure_map[ch] = structure
    return radical_map, radical_tokens, radical2id, structure_map


def load_stroke_lexicon(stroke_path):
    stroke_map = {}
    for line in open(stroke_path, "r", encoding="utf-8").readlines():
        line = line.strip("\n")
        if not line or "|" not in line:
            continue
        ch, seq = [x.strip() for x in line.split("|", 1)]
        stroke_map[ch] = seq
    stroke_tokens = ["PAD", "1", "2", "3", "4", "5", "EOS"]
    stroke2id = {}
    for i, tk in enumerate(stroke_tokens):
        stroke2id[tk] = i
    return stroke_map, stroke_tokens, stroke2id


def build_structure_vocab():
    structures = ["UNK_STRUCT"] + IDS_STRUCTURES
    st2id = {}
    for i, s in enumerate(structures):
        st2id[s] = i
    return structures, st2id
