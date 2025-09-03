from data_util import annotations, tensor_data, SR
import torch
from torch.utils.data import IterableDataset
from pytubefix import Search
import jams, os
import librosa
import pickle
import concurrent.futures
import polars as pl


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

def find_notes(anns):
    for ann in anns:
        if len(ann.data) > 1:
            yield from annotations((d.value, d.time, d.time + d.duration) for d in ann.data)
            return

def features(d):
    try:
        jm = jams.load(f"choco/jams/{d}.jams")
    except jams.SchemaError:
        return None

    rows = list(find_notes(jm.annotations))
    if rows is None:
        return None

    try:
        audio = download_youtube(d)
    except:
        return None
    cqt = librosa.feature.chroma_cens(y=audio, sr=SR, hop_length=HOP_LENGTH).T
    return tensor_data(cqt, rows)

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
