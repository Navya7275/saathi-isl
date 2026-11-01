"""
Dataset: INCLUDE keypoint clips -> (T, 162) tensors + label index.

Splits come from INCLUDE's OFFICIAL train/val/test lists
(data/splits/include/*.txt), matched to our .npz files by path WITHOUT the
extension (the lists say .MOV but some videos are .MP4).

To keep training fast, each clip is preprocessed once up to "normalized,
gaps filled" (the expensive part). Each time a training clip is used:
augment (train only) -> resample to T -> append presence flags.
"""

import os
import re

import numpy as np
import torch
from torch.utils.data import Dataset

from src.extract.clipio import load_clip
from src.preprocess.augment import AugmentConfig, augment
from src.preprocess.masks import interpolate_gaps, part_presence
from src.preprocess.normalize import canonicalize_hands, mirror, normalize
from src.preprocess.pipeline import PreprocessConfig, smooth
from src.preprocess.resample import resample


def label_key(name):
    """Compare labels ignoring case, spaces, underscores, numbers: 'Thank you' == 'thank_you' == 'thankyou'."""
    return re.sub(r"[^a-z]", "", re.sub(r"^\s*\d+\s*\.\s*", "", name).lower())


def read_vocab(path):
    return [w.strip() for w in open(path, encoding="utf-8") if w.strip()]


def read_split(path):
    """Official list -> set of paths without extension, e.g. 'Greetings/48. Hello/MVI_0001'."""
    return {os.path.splitext(l.strip().replace("\\", "/"))[0]
            for l in open(path, encoding="utf-8") if l.strip()}


def find_clips(keypoint_root, vocab, split_file):
    """Return [(npz_path, class_index)] for clips in this split whose label is in vocab."""
    wanted = read_split(split_file)
    index = {label_key(w): i for i, w in enumerate(vocab)}
    out = []
    for dirpath, _, files in os.walk(keypoint_root):
        for f in sorted(files):
            if not f.endswith(".npz"):
                continue
            path = os.path.join(dirpath, f)
            rel = os.path.splitext(os.path.relpath(path, keypoint_root))[0].replace(os.sep, "/")
            # Word folder is always the 2nd part (Category/<NN. Word>/[Extra 2/]file).
            word = label_key(rel.split("/")[1]) if rel.count("/") >= 2 else ""
            if rel in wanted and word in index:
                out.append((path, index[word]))
    return sorted(out)


def prepare_clip(clip, pp: PreprocessConfig, mirror_input=False):
    """
    Expensive part, done once per clip: smooth -> presence -> fill gaps -> normalize
    -> (optional) handedness canonicalisation.
    mirror_input: mirror the clip right after normalizing, i.e. pretend the
                  signer was left-handed (used only to TEST handedness handling).
    """
    sm = smooth(clip["frames"], clip["t"], pp)
    pres = part_presence(sm)
    sm, pres = interpolate_gaps(sm, pres, clip["t"], pp.max_gap_s)
    norm = normalize(sm, pres, clip["width"], clip["height"]) if pp.normalize else sm.astype(np.float32)
    if mirror_input:
        norm, pres = mirror(norm, pres)
    if pp.canonical_hand and pp.normalize:
        norm, pres, _ = canonicalize_hands(norm, pres)
    return norm, pres, np.asarray(clip["t"], dtype=np.float64)


class SignDataset(Dataset):
    def __init__(self, items, pp: PreprocessConfig = PreprocessConfig(),
                 aug: AugmentConfig = None, seed=0, mirror_input=False):
        """
        items: [(npz_path, class_index)] from find_clips
        aug:   AugmentConfig for training, None for val/test (no randomness)
        mirror_input: simulate left-handed signers (testing only)
        """
        self.items = items
        self.pp, self.aug = pp, aug
        self.rng = np.random.default_rng(seed)
        self.cache = [prepare_clip(load_clip(p), pp, mirror_input) for p, _ in items]
        self.labels = [y for _, y in items]

    def __len__(self):
        return len(self.items)

    def features(self, i):
        norm, pres, t = self.cache[i]
        start = end = None
        if self.aug is not None:
            norm, pres, t, start, end = augment(norm, pres, t, self.aug, self.rng)
        x, p = resample(norm, pres, t, self.pp.T, start, end)
        return np.concatenate([x, p.astype(np.float32)], axis=1)  # (T, 162)

    def __getitem__(self, i):
        return torch.from_numpy(self.features(i)), self.labels[i]
