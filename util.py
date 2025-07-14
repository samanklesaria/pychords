from pandas._libs.tslibs.timedeltas import truediv_object_array
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader, random_split
from pytubefix import YouTube, Search
import jams, os, polars as pl
import librosa, numpy as np, matplotlib.pyplot as plt
from harte.harte import Harte
from music21 import interval, pitch
from torch.nn.utils.rnn import pad_sequence
import pickle
import concurrent.futures
import pdb

import torch.optim as optim
from tensorboardX import SummaryWriter

DEGS = ["3", "b3", "5", "7", "b7"]

HOP_LENGTH = 1024
SR = 16000
TIME_PER_FRAME = HOP_LENGTH / SR

def download_youtube(d):
    "Download audio from Youtube"
    artist = d['artist'] or d['performers']
    s = Search(d['title'] + ' ' + artist)
    yt = s.videos[0]
    ys = yt.streams.get_audio_only()
    file = ys.download(skip_existing=True)
    audio, ysr = librosa.load(file)
    os.remove(file)
    if ysr != SR:
        audio = librosa.resample(audio, orig_sr=ysr, target_sr=SR)
    return audio

def noneset(a):
    return set() if a is None else set(a)

def target_df(data, i):
    hartes = [Harte(d.value) for d in data]
    degs = [noneset(h.unwrap_shorthand()) for h in hartes]
    cols = {a: [a in d for d in degs] for a in DEGS}
    cols.update(
        root= [i.transposePitch(pitch.Pitch(h.get_root())).pitchClass if h.get_root() else None for h in hartes],
        time= [d.time for d in data],
        duration= [d.duration for d in data])
    return pl.DataFrame(cols).with_columns(
        frame_start = (pl.col('time') / TIME_PER_FRAME).floor().cast(int),
        frame_end= ((pl.col('time') + pl.col('duration')) / TIME_PER_FRAME).floor().cast(int)
    ).drop_nulls()

def find_key(annotations):
    key = None
    for ann in annotations:
        if len(ann.data) == 1:
            try:
                key = pitch.Pitch(ann.data[0].value.split(':')[0])
            except:
                pass
    if key is None:
        return None
    return interval.Interval(key, pitch.Pitch('C'))

def find_notes(annotations, i):
    for ann in annotations:
        if len(ann.data) > 1:
            try:
                return target_df(ann.data, i)
            except:
                pass
    return None

def features(d):
    try:
        jm = jams.load(f"choco/jams/{d}.jams")
    except jams.SchemaError:
        return None

    i = find_key(jm.annotations)
    if i is None:
        return None

    df = find_notes(jm.annotations, i)
    if df is None:
        return None

    try:
        audio = download_youtube(d)
    except:
        return None
    cqt = librosa.feature.chroma_cens(y=audio, sr=SR, hop_length=HOP_LENGTH)
    cqt = np.roll(cqt, i.semitones, axis=0)
    root_targets = np.zeros(cqt.shape[1], dtype=int)
    deg_targets = np.zeros((cqt.shape[1], len(DEGS)), dtype=bool)
    mask = np.zeros(cqt.shape[1], dtype=bool)
    for row in df.iter_rows(named=True):
        root_targets[row['frame_start']:row['frame_end']] = row['root']
        deg_targets[row['frame_start']:row['frame_end']] = [row[D] for D in DEGS]
        mask[row['frame_start']:row['frame_end']] = 1
    return cqt.T, root_targets, deg_targets, mask

def chunk(a, size, step):
    if a.shape[0] <= size:
        return [a]
    else:
        result = list(a.unfold(0, size, step).transpose(1, -1))
        last_chunk_end = size + ((a.shape[0] - size) // step) * step
        result.append(a[last_chunk_end:])
        return result

SEQ_LEN = 1024
SEQ_STEP = 256

class ChordDataset(IterableDataset):
    def __init__(self):
        df = pl.read_csv("choco/meta.csv")
        self.songs = df.filter((pl.col("type") == "audio")).get_column('id')[:10]
        if os.path.exists("data.pickle"):
            with open('data.pickle', 'rb') as f:
                self.cache = pickle.load(f)
        else:
            self.cache = {}

    def fetch_feature(self, d):
        if d not in self.cache:
            self.cache[d] = features(d)

    def pre_populate(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as e:
            e.map(self.fetch_feature, self.songs)

    def save_cache(self):
        with open('data.pickle', 'wb') as f:
            pickle.dump(self.cache, f, pickle.HIGHEST_PROTOCOL)

    def __iter__(self):
        for d in self.songs:
            if d not in self.cache:
                self.cache[d] = features(d)
            if self.cache[d] is not None:
                chunks = [chunk(torch.from_numpy(a), SEQ_LEN, SEQ_STEP) for a in self.cache[d]]
                yield from zip(*chunks)

def collate_nested_tensor(batch):
    cols = list(zip(*batch))
    return [pad_sequence(b, batch_first=True) for b in cols]

def loss(degs, keys, deg_target, key_target):
    loss1 = F.binary_cross_entropy_with_logits(degs, deg_target.float())
    loss2 = F.cross_entropy(keys.view(-1, keys.shape[-1]), key_target)
    return loss1 + loss2

HIDDEN_SIZE = 768

# Usual diagnostics: weights, gradients, etc.

class ConvReluLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm((HIDDEN_SIZE, SEQ_LEN))
        self.conv = nn.Conv1d(
            in_channels=HIDDEN_SIZE,
            out_channels=HIDDEN_SIZE,
            kernel_size=5,
            stride=1,
            padding=2)
    def forward(self, x):
        return x + F.silu(self.conv(self.norm(x)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(in_features=12, out_features=HIDDEN_SIZE)
        self.keys = nn.Linear(in_features=HIDDEN_SIZE, out_features=12)
        self.degs = nn.Linear(in_features=HIDDEN_SIZE, out_features=len(DEGS))
        self.layers = nn.Sequential(*[ConvReluLayer() for _ in range(6)])

    def __call__(self, x, mask):
        x = self.proj(x).permute((0, 2, 1))
        x = self.layers(x).permute((0, 2, 1))
        return self.degs(x[mask]), self.keys(x[mask])

def log_gradients(model, writer, step):
    total_norm = 0
    for name, param in model.named_parameters():
        writer.add_histogram(f'values/{name}', param, step)
        if param.grad is not None:
            writer.add_histogram(f'gradients/{name}', param.grad, step)
            param_norm = param.grad.data.norm(2)
            writer.add_scalar(f'gradient_norms/{name}', param_norm, step)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (1. / 2)
    writer.add_scalar('gradient_norms/total', total_norm, step)

# TODO: how do we calculate the AOC?

def log_accuracy(model, dl, writer, step):
    model.eval()
    with torch.no_grad():
        key_total = 0.0
        deg_tpr = 0.0
        deg_tnr = 0.0
        total = 0.0
        for batch in dl:
            batch = [b.cuda() for b in batch]
            x, key_targets, deg_targets, mask = batch
            degs, keys = model(x, mask)
            key_total += (keys.argmax(dim=-1) == key_targets[mask]).float().mean()
            deg_tpr += (degs[deg_targets[mask] == 1] > 0).float().mean()
            deg_tnr += (degs[deg_targets[mask] == 0] < 0).float().mean()
            total += x.shape[0]
        writer.add_scalar('key_accuracy', key_total / total, step)
        writer.add_scalar('deg_tpr', deg_tpr / total, step)
        writer.add_scalar('deg_tnr', deg_tnr / total, step)

# TODO: test this accuracy function.

def train():
    writer = SummaryWriter('runs/baseline')
    ds = ChordDataset()
    # train_ds, test_ds = random_split(ds, [0.05, 0.05])
    model = CNN().cuda()
    if os.path.exists("model.pth"):
        model.load_state_dict(torch.load('model.pth'))
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    dl = DataLoader(ds, batch_size=32, collate_fn=collate_nested_tensor)
    i = 0
    for epoch in range(1000):
        # print(f"Epoch {epoch}")
        for batch in dl:
            model.train()
            i += 1
            optimizer.zero_grad()
            batch = [b.cuda() for b in batch]
            x, key_targets, deg_targets, out_mask = batch
            degs, keys = model(x, out_mask)
            loss_val = loss(degs, keys, deg_targets[out_mask], key_targets[out_mask])
            loss_val.backward()
            if True: # i % 10 == 1:
                print("Loss ", loss_val.item())
                writer.add_scalar('loss', loss_val.item(), i)
                writer.add_histogram("deg_logits", degs, i)
                writer.add_histogram("key_logits", keys, i)
                log_gradients(model, writer, i)
            optimizer.step()
            if True: # i % 10 == 1:
                log_accuracy(model, dl, writer, i)
        # torch.save(model.state_dict(), 'model.pth')

if __name__ == "__main__":
    train()
