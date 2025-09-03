import kagglehub
import csv
from harte.harte import Harte
from music21 import pitch
from os import path
import os
import numpy as np
from torch.utils.data import Dataset, random_split
from data_util import DEGS, noneset, tensor_data, FRAME_SECS

mcgill_path = kagglehub.dataset_download("jacobvs/mcgill-billboard") # 1300 examples

filename = path.join(mcgill_path, 'annotations/annotations/0003/majmin7.lab')

feat = path.join(mcgill_path, 'metadata/metadata/0003/bothchroma.csv')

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
    assert abs(frame_secs - FRAME_SECS) <= 1e-4
    return np.stack(chromas, axis=0)

def annotations(filename):
    with open(filename) as tsv:
        for row in csv.reader(tsv, dialect="excel-tab"):
            if len(row) != 3: continue
            start, end, lab = row
            if lab != 'N':
                h = Harte(lab)
                if h.get_root():
                    yield (float(start), float(end),
                        pitch.Pitch(h.get_root()).pitchClass + 1,
                        noneset(h.unwrap_shorthand()))


class BillboardDataset(Dataset):
    def __init__(self):
        self.ids = [f for f in os.listdir(path.join(mcgill_path, "annotations/annotations/")) if not f.startswith('.')]

    def __getitem__(self, idx):
        id = self.ids[idx]
        cqt_TC = features(path.join(mcgill_path, f"metadata/metadata/{id}/bothchroma.csv"))
        return tensor_data(cqt_TC, annotations(path.join(mcgill_path, f"annotations/annotations/{id}/majmin7.lab")))

    def __len__(self):
        return len(self.ids)
