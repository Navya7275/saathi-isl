"""
Held-out-SESSION evaluation for INCLUDE (our closest proxy for signer-independent).

THE PROBLEM
INCLUDE's official split is effectively random: a signer records a word
3-4 times in a row (camera files MVI_4470, 4471, 4472, 4473), and the test
video is often one of those repeats while the others are in training.
Testing on a repeat by the same person minutes later is much easier than
testing on someone new, so official-split accuracy is optimistic.

INCLUDE doesn't publish signer IDs. But camera file numbers increase as
videos are recorded, so a run of consecutive numbers for one word = one
recording SESSION (one person, one sitting).

THE FIX
Group each word's videos into sessions (a new session starts when the file
number jumps by more than `gap`), then do K-fold cross-validation over
sessions: in fold k, the word's sessions numbered k (mod K) are TEST,
sessions k+1 (mod K) are VALIDATION (for early stopping), the rest TRAIN.
No session is ever split between train and test.

Honest limitation: one person may have recorded several sessions, so a
test signer can still appear in training via a different session. This is
"session-independent", stricter than the official split, but not a
guaranteed signer-independent split.
"""

import os
import re
from collections import defaultdict

from src.train.dataset import label_key

FILE_NUM = re.compile(r"(\d+)")


def clip_number(path):
    """'.../MVI_4471.npz' -> 4471"""
    return int(FILE_NUM.findall(os.path.basename(path))[0])


def group_sessions(items, gap=3):
    """
    items: [(npz_path, class_index)] -> {class_index: [[items of session 1], [session 2], ...]}
    Sessions are sorted by file number.
    """
    by_class = defaultdict(list)
    for item in items:
        by_class[item[1]].append(item)
    sessions = {}
    for c, its in by_class.items():
        its = sorted(its, key=lambda it: clip_number(it[0]))
        groups = [[its[0]]]
        for prev, cur in zip(its, its[1:]):
            if clip_number(cur[0]) - clip_number(prev[0]) > gap:
                groups.append([])
            groups[-1].append(cur)
        sessions[c] = groups
    return sessions


def session_folds(items, k=4, gap=3):
    """Return k tuples (train_items, val_items, test_items), with whole sessions per split."""
    sessions = group_sessions(items, gap)
    folds = []
    for f in range(k):
        train, val, test = [], [], []
        for c, groups in sessions.items():
            for i, g in enumerate(groups):
                if i % k == f:
                    test += g
                elif i % k == (f + 1) % k:
                    val += g
                else:
                    train += g
        folds.append((sorted(train), sorted(val), sorted(test)))
    return folds


def all_clips(keypoint_root, vocab):
    """Every clip of the vocab, ignoring the official split."""
    index = {label_key(w): i for i, w in enumerate(vocab)}
    out = []
    for dirpath, _, files in os.walk(keypoint_root):
        for f in files:
            if f.endswith(".npz"):
                # Path is Category/<NN. Word>/[subfolder/]file: the word is always the
                # 2nd part (a few INCLUDE videos sit in an extra "Extra 2" subfolder).
                rel = os.path.relpath(dirpath, keypoint_root).replace(os.sep, "/").split("/")
                word = label_key(rel[1]) if len(rel) >= 2 else ""
                if word in index:
                    out.append((os.path.join(dirpath, f), index[word]))
    return sorted(out)
