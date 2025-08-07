import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader, random_split
from billboard_data import BillboardDataset, collate_nested_tensor, DEGS
import os
import shutil

class WaveNet(nn.Module):
    def __init__(self, channels=256, dilation_cycles=2, layers_per_cycle=6):
        super().__init__()
        self.input_conv = nn.Conv1d(12, channels, kernel_size=1)

        self.blocks = nn.ModuleList(
            [ResidualBlock(channels, 2**i)
             for _ in range(dilation_cycles) for i in range(layers_per_cycle)])

        self.feat = nn.Sequential(
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.ReLU()
        )
        self.keys = nn.Linear(in_features=channels, out_features=12)
        self.degs = nn.Linear(in_features=channels, out_features=len(DEGS))

    def forward(self, x, mask):
        x = self.input_conv(x.permute(0, 2, 1))
        skip_connections = []
        for block in self.blocks:
            x, skip = block(x)
            skip_connections.append(skip)
        features = self.feat(sum(skip_connections)).permute(0,2,1)[mask]
        return self.degs(features), self.keys(features)

class ResidualBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3,
                                     dilation=dilation, padding=dilation)
        self.norm = nn.RMSNorm(channels)
        self.residual_conv = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x):
        nx = self.norm(x.permute(0, 2, 1)).permute(0, 2, 1)
        z = F.silu(self.conv(nx))
        residual = self.residual_conv(z)
        return x + residual, residual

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

EPOCHS = 20

def train(run):
    shutil.rmtree(f'runs/{run}', ignore_errors=True)
    writer = SummaryWriter(f'runs/{run}')
    ds = BillboardDataset()
    train_ds, test_ds = random_split(ds, [len(ds) - 15, 15])
    model = WaveNet().to("mps")
    optimizer = optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
    if os.path.exists(f"{run}.checkpoint"):
        checkpoint = torch.load(f"{run}.checkpoint")
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    elif os.path.exists(f"{run}.pth"):
        model.load_state_dict(torch.load(f"{run}.pth"))
    dl = DataLoader(train_ds, batch_size=16, collate_fn=collate_nested_tensor)
    test_dl = DataLoader(test_ds, batch_size=16, collate_fn=collate_nested_tensor)
    i = 0
    for epoch in range(EPOCHS):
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
        scheduler.step()
        torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict()
                    }, f'{run}.checkpoint')

if __name__ == "__main__":
    train('wavenet')
