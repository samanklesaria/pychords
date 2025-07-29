import kagglehub
import csv
from harte.harte import Harte
from music21 import pitch
from os import path
import os
import numpy as np
import torch
from torch.utils.data import Dataset, random_split
from torch.nn.utils.rnn import pad_sequence

DEGS = ["3", "b3", "5", "7", "b7"]

# 16000

# Why are we splitting?
# Let's just use an ordinary dataset and not split it.
# Also: what's our target sample rate and how does it compare to what we got?

# Okay: the problem is that the window is too small. We could compute moving avgs
# We could use a u-net to retain precision in timing information
# We could smooth things.
# Ideally we'd like a 5 second window at least.
# 0.046439908999985846

mcgill_path = kagglehub.dataset_download("jacobvs/mcgill-billboard") # 1300 examples

filename = path.join(mcgill_path, 'annotations/annotations/0003/majmin7.lab')

feat = path.join(mcgill_path, 'metadata/metadata/0003/bothchroma.csv')

def noneset(a):
    return set() if a is None else set(a)

def features(filename):
    prev_offset = 0.0
    chromas = []
    frame_secs = 0.0
    with open(filename, "r") as f:
        for row in csv.reader(f):
            offset = float(row[1])
            chroma24 = np.array([float(f) for f in row[2:]], dtype=np.float32)
            chroma = (chroma24[:12] + chroma24[12:]) / 2
            frame_secs = offset - prev_offset
            prev_offset = offset
            chromas.append(chroma)
    return np.stack(chromas, axis=0), frame_secs

def annotations(filename):
    with open(filename) as tsv:
        for row in csv.reader(tsv, dialect="excel-tab"):
            if len(row) != 3: continue
            start, end, lab = row
            if lab != 'N':
                h = Harte(lab)
                yield (float(start), float(end),
                    pitch.Pitch(h.get_root()).pitchClass,
                    noneset(h.unwrap_shorthand()))

def tensor_data(id):
    cqt, frame_secs = features(path.join(mcgill_path, f"metadata/metadata/{id}/bothchroma.csv"))
    root_targets = np.zeros(cqt.shape[0], dtype=int)
    deg_targets = np.zeros((cqt.shape[0], len(DEGS)), dtype=bool)
    mask = np.zeros(cqt.shape[0], dtype=bool)
    for row in annotations(path.join(mcgill_path, f"annotations/annotations/{id}/majmin7.lab")):
        if len(row) != 4: continue
        s, e, p, d = row
        fs = int(s // frame_secs)
        fe = int(e // frame_secs)
        root_targets[fs:fe] = p
        deg_targets[fs:fe] = [(D in d) for D in DEGS]
        mask[fs:fe] = 1
    return cqt, root_targets, deg_targets, mask

# If we downsample by 0.5, what is the resulting shape?
#
def collate_nested_tensor(batch):
    cols = list(zip(*batch))
    return [pad_sequence(list(map(torch.from_numpy, b)), batch_first=True) for b in cols]

class BillboardDataset(Dataset):
    def __init__(self):
        self.ids = [f for f in os.listdir(path.join(mcgill_path, "annotations/annotations/")) if not f.startswith('.')]

    def __getitem__(self, idx):
        return tensor_data(self.ids[idx])

    def __len__(self):
        return len(self.ids)
