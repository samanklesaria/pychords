import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader, random_split
from billboard_data import BillboardDataset, collate_nested_tensor, DEGS
import os
import shutil

# Could increase num params
# Could average features across larger window and decrease number of layers
# Could use cyclic learning rate or fancier learning rate stuff.

HIDDEN_SIZE = 512
FEAT_SIZE = 768

class ConvLayer(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale
        self.norm = nn.RMSNorm((HIDDEN_SIZE,))
        self.conv = nn.Conv1d(
            in_channels=HIDDEN_SIZE,
            out_channels=HIDDEN_SIZE,
            kernel_size=3,
            stride=1,
            padding=1)
    def forward(self, x, y=None):
        x2 = self.norm(x).permute((0, 2, 1))
        x3 = self.conv(F.interpolate(x2, scale_factor=self.scale))
        x4 = F.silu(x3.permute((0,2,1)))
        if y is None: return x4
        aligned = pad_sequence(
            [x4.permute((1,0,2)), y.permute((1,0,2))], batch_first=True)
        return aligned.sum(dim=0).permute((1,0,2))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(in_features=12, out_features=HIDDEN_SIZE)
        self.keys = nn.Linear(in_features=FEAT_SIZE, out_features=12)
        self.degs = nn.Linear(in_features=FEAT_SIZE, out_features=len(DEGS))
        self.down = nn.ModuleList([ConvLayer(0.5) for _ in range(5)])
        self.up = nn.ModuleList([ConvLayer(2) for _ in range(5)])
        self.final = nn.Sequential(nn.RMSNorm((HIDDEN_SIZE,)), nn.Linear(HIDDEN_SIZE, FEAT_SIZE), nn.SiLU())

    def __call__(self, x, mask):
        x = self.proj(x)
        ys = []
        for l in self.down:
            ys.append(x)
            x = l(x)
        for y, l in zip(reversed(ys), self.up):
            x = l(x, y)
        x = self.final(x)
        return self.degs(x[mask]), self.keys(x[mask])

def log_gradients(model, writer, step):
    total_norm = 0
    for name, param in model.named_parameters():
        # writer.add_histogram(f'values/{name}', param, step)
        if param.grad is not None:
            # writer.add_histogram(f'gradients/{name}', param.grad, step)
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
            batch = [b.to('mps') for b in batch]
            x, key_targets, deg_targets, mask = batch
            degs, keys = model(x, mask)
            key_total += x.shape[0] * (keys.argmax(dim=-1) == key_targets[mask]).float().mean()
            deg_tpr += x.shape[0] * (degs[deg_targets[mask] == 1] > 0).float().mean()
            deg_tnr += x.shape[0] * (degs[deg_targets[mask] == 0] < 0).float().mean()
            total += x.shape[0]
        writer.add_scalar('key_accuracy', key_total / total, step)
        writer.add_scalar('deg_tpr', deg_tpr / total, step)
        writer.add_scalar('deg_tnr', deg_tnr / total, step)

def loss(degs, keys, deg_target, key_target):
    loss1 = F.binary_cross_entropy_with_logits(degs, deg_target.float())
    loss2 = F.cross_entropy(keys.view(-1, keys.shape[-1]), key_target)
    return loss1 + loss2

def train(run):
    shutil.rmtree(f'runs/{run}', ignore_errors=True)
    writer = SummaryWriter(f'runs/{run}')
    ds = BillboardDataset()
    train_ds, test_ds = random_split(ds, [len(ds) - 15, 15])
    model = CNN().to("mps")
    if os.path.exists(f"{run}.pth"):
        model.load_state_dict(torch.load(f"{run}.pth"))
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    dl = DataLoader(train_ds, batch_size=16, collate_fn=collate_nested_tensor)
    test_dl = DataLoader(test_ds, batch_size=16, collate_fn=collate_nested_tensor)
    i = 0
    print("EPOCHS ", len(dl))
    for epoch in range(50):
        for batch in dl:
            model.train()
            i += 1
            optimizer.zero_grad()
            batch = [b.to('mps') for b in batch]
            x, key_targets, deg_targets, out_mask = batch
            degs, keys = model(x, out_mask)
            loss_val = loss(degs, keys, deg_targets[out_mask], key_targets[out_mask])
            loss_val.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if True: # i % 10 == 1:
                print("Loss ", loss_val.item())
                writer.add_scalar('loss', loss_val.item(), i)
                # writer.add_histogram("deg_logits", degs, i)
                # writer.add_histogram("key_logits", keys, i)
                log_gradients(model, writer, i)
            optimizer.step()
            if i % 10 == 5:
                log_accuracy(model, test_dl, writer, i)
        torch.save(model.state_dict(), f'{run}.pth')

if __name__ == "__main__":
    train('rmsnorm')
