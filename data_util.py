from torch.nn.utils.rnn import pad_sequence
import torch
from harte.harte import Harte
from music21 import pitch
import numpy as np

DEGS = ["3", "b3", "7", "b7"]

HOP_LENGTH = 743
SR = 16000
FRAME_SECS = HOP_LENGTH / SR

def noneset(a):
    return set() if a is None else set(a)

def collate_nested_tensor(batch):
    cols = list(zip(*batch))
    lengths = [torch.tensor([a.shape[0] for a in cols[0]])]
    return [pad_sequence(list(map(torch.from_numpy, b)), batch_first=True) for b in cols] + lengths

def annotations(rows):
    for lab, start, end in rows:
        h = Harte(lab)
        if h.get_root():
            yield (float(start), float(end),
                pitch.Pitch(h.get_root()).pitchClass + 1,
                noneset(h.unwrap_shorthand()))

def tensor_data(cqt_TC, rows):
    root_targets = np.zeros(cqt_TC.shape[0], dtype=int)
    deg_targets = np.zeros((cqt_TC.shape[0], len(DEGS)), dtype=bool)
    for row in rows:
        if len(row) != 4: continue
        s, e, p, d = row
        fs = int(s // FRAME_SECS)
        fe = round(e / FRAME_SECS)
        assert p > 0
        assert p <= 12
        root_targets[fs:fe] = p
        deg_targets[fs:fe] = [(D in d) for D in DEGS]
    return cqt_TC, root_targets, deg_targets
