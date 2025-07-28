import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader, random_split
from billboard_data import BillboardDataset, collate_nested_tensor, DEGS
import os

HIDDEN_SIZE = 512

class ConvLayer(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale
        self.norm = nn.LayerNorm((HIDDEN_SIZE,))
        self.conv = nn.Conv1d(
            in_channels=HIDDEN_SIZE,
            out_channels=HIDDEN_SIZE,
            kernel_size=3,
            stride=1,
            padding=1)
    def forward(self, x, y=0):
        x2 = self.norm(x).permute((0, 2, 1))
        x3 = self.conv(F.interpolate(x2, scale_factor=self.scale))
        return F.silu(x3.permute((0,2,1))) + y

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(in_features=12, out_features=HIDDEN_SIZE)
        self.keys = nn.Linear(in_features=HIDDEN_SIZE, out_features=12)
        self.degs = nn.Linear(in_features=HIDDEN_SIZE, out_features=len(DEGS))
        self.down = nn.ModuleList([ConvLayer(0.5) for _ in range(5)])
        self.up = nn.ModuleList([ConvLayer(2) for _ in range(5)])

    def __call__(self, x, mask):
        x = self.proj(x)
        ys = []
        for l in self.down:
            ys.append(x)
            x = l(x)
        for y, l in zip(reversed(ys), self.up):
            x = l(x, y)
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

def train():
    writer = SummaryWriter('runs/baseline')
    ds = BillboardDataset()
    train_ds, test_ds = random_split(ds, [0.95, 0.05])
    print(len(test_ds))
    return
    model = CNN().to("mps")
    if os.path.exists("model.pth"):
        model.load_state_dict(torch.load('model.pth'))
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    dl = DataLoader(ds, batch_size=32, collate_fn=collate_nested_tensor)
    i = 0
    for epoch in range(1000):
        for batch in dl:
            model.train()
            i += 1
            optimizer.zero_grad()
            batch = [b.to('mps') for b in batch]
            x, key_targets, deg_targets, out_mask = batch
            degs, keys = model(x, out_mask)
            loss_val = loss(degs, keys, deg_targets[out_mask], key_targets[out_mask])
            loss_val.backward()
            if True: # i % 10 == 1:
                print("Loss ", loss_val.item())
                writer.add_scalar('loss', loss_val.item(), i)
                # writer.add_histogram("deg_logits", degs, i)
                # writer.add_histogram("key_logits", keys, i)
                log_gradients(model, writer, i)
            optimizer.step()
            if True: # i % 10 == 1:
                log_accuracy(model, dl, writer, i)
        # torch.save(model.state_dict(), 'model.pth')


if __name__ == "__main__":
    train()
