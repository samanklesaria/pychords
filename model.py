import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, random_split
from billboard_data import BillboardDataset, collate_nested_tensor, DEGS
import os
import shutil
import einops
import pdb

# Perhaps we need to re-weight the degrees due to the imbalance in the dataset?
# {'3': tensor(0.6035), 'b3': tensor(0.1949), '7': tensor(0.0315), 'b7': tensor(0.1700)}
# Let's try overfitting a small dataset.
#
# Let's print out the tpr and fpr before we train anything, just to confirm that they're
# around 0.5.
#
# Initial values check out!

# Perhaps the 'space' symbols are incorrect. Let's not predict these.
# Instead, let's hard code the logit to 0.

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
        self.keys = nn.Linear(in_features=channels, out_features=13)
        self.degs = nn.Linear(in_features=channels, out_features=len(DEGS))

    def forward(self, x_NTC):
        x_NCT = self.input_conv(einops.rearrange(x_NTC, 'n t c -> n c t'))
        skip_connections = []
        for block in self.blocks:
            x_NCT, skip_NCT = block(x_NCT)
            skip_connections.append(skip_NCT)
        features_NTC = einops.rearrange(self.feat(sum(skip_connections)), 'n c t -> n t c')
        return self.degs(features_NTC), self.keys(features_NTC)

class ResidualBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3,
                                     dilation=dilation, padding=dilation)
        self.norm = nn.RMSNorm(channels)
        self.residual_conv = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x_NCT):
        nx_NCT = self.norm(x_NCT.permute(0, 2, 1)).permute(0, 2, 1)
        z_NCT = F.silu(self.conv(nx_NCT))
        residual_NCT = self.residual_conv(z_NCT)
        return x_NCT + residual_NCT, residual_NCT

def log_gradients(model, writer, step):
    total_norm = 0
    for name, param in model.named_parameters():
        if param.grad is not None:
            param_norm = param.grad.data.norm(2)
            writer.add_scalar(f'gradient_norms/{name}', param_norm, step)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (1. / 2)
    writer.add_scalar('gradient_norms/total', total_norm, step)

def deg_stats(dl):
    counts = torch.zeros(len(DEGS))
    for x_NTK, key_targets_NT, deg_targets_NTD, lengths_N in dl:
        valid_mask_NT = torch.arange(x_NTK.size(1))[None, :] < lengths_N[:, None]
        nonblank_mask_NT = (key_targets_NT > 0) & valid_mask_NT
        deg_targets_BD = deg_targets_NTD[nonblank_mask_NT]
        counts += deg_targets_BD.sum(axis=0)
    return counts

def log_aligned_accuracy(model, dl, writer, step):
    model.eval()
    with torch.no_grad():
        key_correct = 0.0
        key_total = 0.0
        key_correct_nonblank = 0.0
        key_total_nonblank = 0.0
        deg_true_pos = torch.zeros(len(DEGS))
        deg_true_neg = torch.zeros(len(DEGS))
        deg_total_pos = torch.zeros(len(DEGS))
        deg_total_neg = torch.zeros(len(DEGS))
        for batch in dl:
            batch = [b.to('mps') for b in batch]
            x_NTK, key_targets_NT, deg_targets_NTD, lengths_N = batch
            # Create mask for valid (non-padded) positions
            valid_mask_NT = torch.arange(x_NTK.size(1), device=lengths_N.device)[None, :] < lengths_N[:, None]
            # Create mask for non-blank positions (where key_targets > 0)
            nonblank_mask_NT = (key_targets_NT > 0) & valid_mask_NT
            degs_NTD, keys_NTK = model(x_NTK)

            # Extract predictions and targets for non-blank, valid positions
            degs_BD = degs_NTD[nonblank_mask_NT]
            deg_targets_BD = deg_targets_NTD[nonblank_mask_NT]

            # Key accuracy calculation (only for valid positions)
            key_predictions_A = keys_NTK[valid_mask_NT]
            key_targets_A = key_targets_NT[valid_mask_NT]
            key_correct += (key_predictions_A.argmax(dim=-1) == key_targets_A).float().sum()
            key_total += key_targets_A.numel()

            # Key accuracy for non-blank positions only
            key_predictions_nonblank = keys_NTK[nonblank_mask_NT]
            key_targets_nonblank = key_targets_NT[nonblank_mask_NT]
            if key_targets_nonblank.numel() > 0:  # Check if there are any non-blank positions
                key_correct_nonblank += (key_predictions_nonblank.argmax(dim=-1) == key_targets_nonblank).float().sum()
                key_total_nonblank += key_targets_nonblank.numel()

            # Degree accuracy calculations - convert logits to probabilities
            deg_probs_BD = torch.sigmoid(degs_BD)
            deg_true_pos += (deg_probs_BD * deg_targets_BD.float()).sum(axis=0).cpu()
            deg_true_neg += ((1 - deg_probs_BD) * (~deg_targets_BD).float()).sum(axis=0).cpu()
            deg_total_pos += deg_targets_BD.float().sum(axis=0).cpu()
            deg_total_neg += (~deg_targets_BD).float().sum(axis=0).cpu()

        # Calculate TPR and TNR
        deg_tpr = deg_true_pos / (deg_total_pos + 1e-8)  # Add small epsilon to avoid division by zero
        deg_tnr = deg_true_neg / (deg_total_neg + 1e-8)

        print("KEY ACCURACY:", key_correct / key_total)
        print("KEY ACCURACY NONBLANK:", key_correct_nonblank / key_total_nonblank)
        print("DEG TPR:", deg_tpr)
        print("DEG TNR:", deg_tnr)


        # writer.add_scalar('key_accuracy', key_correct / key_total, step)
        # if key_total_nonblank > 0:
        #     writer.add_scalar('key_accuracy_nonblank', key_correct_nonblank / key_total_nonblank, step)

        # writer.add_scalars('deg_tpr', dict(zip(DEGS, deg_tpr)), step)
        # writer.add_scalars('deg_tnr', dict(zip(DEGS, deg_tnr)), step)

def aligned_loss(degs_BD, keys_AK, deg_target_BD, key_target_A):
    loss1 = F.binary_cross_entropy_with_logits(degs_BD, deg_target_BD.float())
    loss2 = F.cross_entropy(keys_AK, key_target_A)
    return loss1 + loss2

def unaligned_loss(self, degs_NTD, keys_NTK, deg_target_NSD, key_target_NS, input_lengths_N, target_lengths_N):
        key_logprobs_NTK = F.log_softmax(keys_NTK, dim=-1)
        loss1 = F.ctc_loss(
            einops.rearrange(key_logprobs_NTK, 'n t k -> t n k'),
            key_target_NS, input_lengths_N, target_lengths_N)
        blank_logprobs_NTD = einops.repeat(key_logprobs_NTK[..., 0], 'n t -> n t d', d=len(DEGS))
        non_blank_logprobs_NTD = torch.log1p(-torch.exp(key_logprobs_NTK[..., 0]))[..., None]
        deg_logprobs_NTD3 = torch.cat([
            blank_logprobs_NTD,
            non_blank_logprobs_NTD + F.logsigmoid(-degs_NTD),
            non_blank_logprobs_NTD + F.logsigmoid(degs_NTD)], dim=-1)
        loss2 = F.ctc_loss(
            einops.rearrange(deg_logprobs_NTD3, 'n t d a -> t (n d) a'),
            einops.rearrange(deg_target_NSD.int() + 1, 'n s d -> (n d) s'),
            input_lengths_N, target_lengths_N)
        return loss1 + loss2

BB_EPOCHS = 2000

def train_billboard(run):
    shutil.rmtree(f'runs/{run}', ignore_errors=True)
    writer = SummaryWriter(f'runs/{run}')
    ds = BillboardDataset()
    # train_ds, test_ds = random_split(ds, [len(ds) - 15, 15])
    train_ds, test_ds = ds, ds

    model = WaveNet().to("mps")
    optimizer = optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=BB_EPOCHS)
    # if os.path.exists(f"{run}.checkpoint"):
    #     checkpoint = torch.load(f"{run}.checkpoint")
    #     model.load_state_dict(checkpoint['model_state_dict'])
    #     optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    #     scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    dl = DataLoader(train_ds, batch_size=16, collate_fn=collate_nested_tensor)
    test_dl = DataLoader(test_ds, batch_size=16, collate_fn=collate_nested_tensor)
    i = 0
    log_aligned_accuracy(model, test_dl, writer, i)
    return
    for epoch in range(BB_EPOCHS):
        for batch in dl:
            model.train()
            i += 1
            optimizer.zero_grad()
            batch = [b.to('mps') for b in batch]
            x, key_targets, deg_targets, lengths_N = batch
            deg_mask_NT = key_targets > 0
            degs_NTD, keys_NTK = model(x)
            key_mask_NT = torch.arange(keys_NTK.size(1), device=lengths_N.device)[None, :] < lengths_N[:, None]
            loss_val = aligned_loss(degs_NTD[deg_mask_NT], keys_NTK[key_mask_NT], deg_targets[deg_mask_NT], key_targets[key_mask_NT])
            loss_val.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if True: # i % 10 == 1:
                print("Loss ", loss_val.item())
                writer.add_scalar('loss', loss_val.item(), i)
                log_gradients(model, writer, i)
            optimizer.step()
            if i % 10 == 1:
                log_aligned_accuracy(model, test_dl, writer, i)
        scheduler.step()
        torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict()
                    }, f'{run}.checkpoint')


NOMICON_EPOCHS = 20

def train_nomicon(run):
    shutil.rmtree(f'runs/{run}', ignore_errors=True)
    writer = SummaryWriter(f'runs/{run}')
    ds = NomiconDataset()
    train_ds, test_ds = random_split(ds, [len(ds) - 15, 15])
    model = WaveNet().to("mps")
    optimizer = optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=NOMICON_EPOCHS)
    if os.path.exists(f"{run}.checkpoint"):
        checkpoint = torch.load(f"{run}.checkpoint")
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    dl = DataLoader(train_ds, batch_size=16, collate_fn=collate_nested_tensor)
    test_dl = DataLoader(test_ds, batch_size=16, collate_fn=collate_nested_tensor)
    ctc_loss = nn.CTCLoss()
    i = 0
    for epoch in range(NOMICON_EPOCHS):
        for batch in dl:
            model.train()
            i += 1
            optimizer.zero_grad()
            batch = [b.to('mps') for b in batch]
            x, key_targets, deg_targets = batch
            degs, keys = model(x)
            loss_val = ctc_loss(degs, keys, deg_targets, key_targets)
            loss_val.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if True: # i % 10 == 1:
                print("Loss ", loss_val.item())
                writer.add_scalar('loss', loss_val.item(), i)
                log_gradients(model, writer, i)
            optimizer.step()
            if i % 10 == 5:
                log_aligned_accuracy(model, test_dl, writer, i)
        scheduler.step()
        torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict()
                    }, f'{run}.checkpoint')

if __name__ == "__main__":
    # ds = BillboardDataset()
    # dl = DataLoader(ds, batch_size=128, collate_fn=collate_nested_tensor)
    # stats = deg_stats(dl)
    # print(dict(zip(DEGS, stats / stats.sum())))
    train_billboard('wavenet_nomask_overfit')
