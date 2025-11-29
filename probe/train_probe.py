import argparse
import os
import random
from typing import List
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm


class HiddenPtDataset(Dataset):
    """Loads items from .pt file into memory."""
    def __init__(self, source, layers: List[int] = None):
        self.items = []  # list of tuples (stacked_hidden_states_tensor [num_layers, hidden_dim], label)
        self.layers = layers
        if source:
            if isinstance(source, str):
                d = torch.load(source, map_location="cpu", weights_only=False)
            elif isinstance(source, dict):
                d = source
            else:
                raise TypeError("source must be either a file path (str) or a dict.")
            for k in sorted(d.keys()):
                entry = d[k]
                # collect layer keys (exclude 'label')
                layer_keys = [x for x in entry.keys() if x != 'label']
                # if user provided layers, filter; else use all layer keys present sorted
                if self.layers is None:
                    self.layers = sorted(layer_keys)
                sorted_layers = self.layers

                # gather tensors for requested layers
                tensors = []
                for layer in sorted_layers:
                    assert layer in entry, f"Layer {layer} not found in entry {k}"
                    t = entry[layer]
                    if not torch.is_tensor(t):
                        t = torch.tensor(t)
                    assert t.ndim == 1
                    tensors.append(t)
                hidden_stack = torch.stack(tensors, dim=0)  # [num_layers, hidden_dim]

                # label
                label = entry['label']
                assert isinstance(label, bool)
                self.items.append((hidden_stack, label))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]
    
def merge_hidden_datasets(datasets):
    if len(datasets) == 0:
        return None
    layer_set = {tuple(ds.layers) for ds in datasets}
    assert len(layer_set) == 1
    merged = HiddenPtDataset("")
    merged.layers = list(next(iter(layer_set)))
    for ds in datasets:
        merged.items.extend(ds.items)
    return merged


class SimpleProbe(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = None):
        super().__init__()
        if hidden_dim is None or hidden_dim == 0:
            self.net = nn.Linear(input_dim, 1, bias=True)
        else:
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def collate_batch(batch):
    xs = [b[0] for b in batch]  # each is [num_layers, hidden_dim]
    ys = [b[1] for b in batch]
    # ensure all xs have same shape (num_layers and hidden_dim should be consistent)
    x_stack = torch.stack(xs, dim=0)  # [B, num_layers, hidden_dim]
    B, L, H = x_stack.shape
    x_flat = x_stack.view(B, L * H).to(torch.float32)
    y_tensor = torch.tensor([int(y) for y in ys], dtype=torch.float32)
    return x_flat, y_tensor


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')

    layers = None
    if args.layers:
        layers = [int(x) for x in args.layers]

    train_path, val_path = [], []
    for each_path in args.data_path:
        if "val" in each_path:
            val_path.append(each_path)
        else:
            train_path.append(each_path)

    model_name = os.path.basename(args.data_path[0])[:-3].split("_")[-1]
    dataset_name = "_".join([os.path.basename(each_path).split("_")[0] for each_path in train_path])

    ds = merge_hidden_datasets([HiddenPtDataset(each_path, layers) for each_path in train_path])
    val_ds = merge_hidden_datasets([HiddenPtDataset(each_path, layers) for each_path in val_path])
    n_total = sum(len(d) for d in (ds, val_ds) if d is not None)

    # infer dims from first sample
    sample_hidden, _ = ds[0] if ds is not None else val_ds[0]
    num_layers, hidden_dim = sample_hidden.shape
    input_dim = num_layers * hidden_dim
    print(f"Loaded {n_total} samples. num_layers={num_layers}, hidden_dim={hidden_dim}, input_dim={input_dim}")

    if not args.only_eval:
        assert ds is not None, "training dataset is empty"
        if val_ds is None:
            # split into train (90%) and val (10%)
            n_train = int(n_total * 0.9)
            n_val = n_total - n_train
            train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))
            print(f"Split dataset: train={len(train_ds)} samples, val={len(val_ds)} samples")
        else:
            train_ds = ds

        train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
        val_dl = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_batch)

        model = SimpleProbe(input_dim=input_dim, hidden_dim=args.hidden_dim or 0).to(device)

        loss_fn = nn.BCEWithLogitsLoss()

        optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

        best_loss = float('inf')
        best_path = os.path.join(args.output_dir, f"{dataset_name}_{model_name}.pt")
        os.makedirs(args.output_dir, exist_ok=True)

        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            for xb, yb in tqdm(train_dl, desc=f"Epoch {epoch} [train]"):
                xb = xb.to(device)
                yb = yb.to(device)
                preds = model(xb)
                loss = loss_fn(preds, yb)

                optim.zero_grad()
                loss.backward()
                optim.step()

                running_loss += loss.item() * xb.size(0)
            epoch_train_loss = running_loss / len(train_ds)
            print(f"Epoch {epoch} train loss: {epoch_train_loss:.6f}")

            model.eval()
            val_running = 0.0
            with torch.no_grad():
                for xb, yb in val_dl:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    preds = model(xb)
                    loss = loss_fn(preds, yb)
                    val_running += loss.item() * xb.size(0)
            epoch_val_loss = val_running / len(val_ds)
            print(f"Epoch {epoch} val loss: {epoch_val_loss:.6f}")

            # save best based on val loss
            if epoch_val_loss < best_loss:
                best_loss = epoch_val_loss
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'input_dim': input_dim,
                    'num_layers': num_layers,
                    'hidden_dim': hidden_dim,
                }, best_path)
                print(f"Saved new best model to {best_path} (val loss improved).")
        
        eval_probe_path = best_path
    else:
        assert args.eval_probe_path is not None
        model = SimpleProbe(input_dim=input_dim, hidden_dim=args.hidden_dim or 0).to(device)
        val_dl = DataLoader(merge_hidden_datasets([d for d in (ds, val_ds) if d is not None]), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_batch)
        eval_probe_path = args.eval_probe_path

    # final evaluation on val set
    print(f"Loading model from {eval_probe_path} for final evaluation...")
    checkpoint = torch.load(eval_probe_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    xs = []
    ys = []
    with torch.no_grad():
        for xb, yb in val_dl:
            xb = xb.to(device)
            preds = model(xb).cpu()
            xs.extend(preds.tolist())
            ys.extend(yb.tolist())

    # compute simple metrics
    logits = np.array(xs)
    probs = 1 / (1 + np.exp(-logits))
    preds_bin = (probs >= 0.5).astype(int)
    labels_bin = np.array(ys).astype(int)
    acc = float((preds_bin == labels_bin).mean())
    print(f"Final acc on val data: {acc:.6f}")


def parse_args():
    parser = argparse.ArgumentParser(description='Train simple probe on hidden-state .pt files')
    parser.add_argument('--data_path', nargs='+', type=str,
                   help='name of .pt file that contain dictionaries of hidden states')
    parser.add_argument('--layers', nargs='*', type=str,
                   help='layer indices to use. If omitted, uses all layers present in each sample')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--eval_batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--output_dir', type=str, default='/model/ytzhang/probe_classifier')
    parser.add_argument('--hidden_dim', type=int, default=0, help='Hidden dim for small MLP; 0 means linear probe')
    parser.add_argument('--eval_probe_path', type=str, default=None)
    parser.add_argument('--only_eval', action='store_true')
    parser.add_argument('--no_cuda', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    args = parse_args()
    train(args)

    # CUDA_VISIBLE_DEVICES=0 python train_probe.py --data_path /data/ytzhang/probe/hidden_state/trivia_Qwen2.5-1.5B.pt --lr 1e-3 --epochs 25
    # CUDA_VISIBLE_DEVICES=0 python train_probe.py --data_path /data/ytzhang/probe/hidden_state/trivia_Qwen2.5-1.5B.pt --only_eval --eval_probe_path /model/ytzhang/probe_classifier/trivia_Qwen2.5-1.5B.pt
    # CUDA_VISIBLE_DEVICES=0 python train_probe.py --data_path /data/ytzhang/probe/hidden_state/sciq_Llama-3.1-8B.pt --hidden_dim 512 --lr 1e-4 --epochs 5
    # CUDA_VISIBLE_DEVICES=0 python train_probe.py --data_path /data/ytzhang/probe/hidden_state/sciq_Llama-3.1-8B.pt --only_eval --eval_probe_path /model/ytzhang/probe_classifier/sciq_Llama-3.1-8B.pt --hidden_dim 512

    # CUDA_VISIBLE_DEVICES=0 python train_probe.py --data_path /data/ytzhang/probe/hidden_state/csqa-train_Qwen2.5-1.5B.pt /data/ytzhang/probe/hidden_state/csqa-val_Qwen2.5-1.5B.pt /data/ytzhang/probe/hidden_state/openbookqa-train_Qwen2.5-1.5B.pt /data/ytzhang/probe/hidden_state/openbookqa-val_Qwen2.5-1.5B.pt /data/ytzhang/probe/hidden_state/trivia-train_Qwen2.5-1.5B.pt /data/ytzhang/probe/hidden_state/trivia-val_Qwen2.5-1.5B.pt /data/ytzhang/probe/hidden_state/nq-train_Qwen2.5-1.5B.pt /data/ytzhang/probe/hidden_state/nq-val_Qwen2.5-1.5B.pt --lr 1e-4 --epochs 15
    # CUDA_VISIBLE_DEVICES=0 python train_probe.py --data_path /data/ytzhang/probe/hidden_state/arc-train_Llama-3.1-8B.pt /data/ytzhang/probe/hidden_state/arc-val_Llama-3.1-8B.pt /data/ytzhang/probe/hidden_state/csqa-train_Llama-3.1-8B.pt /data/ytzhang/probe/hidden_state/csqa-val_Llama-3.1-8B.pt /data/ytzhang/probe/hidden_state/openbookqa-train_Llama-3.1-8B.pt /data/ytzhang/probe/hidden_state/openbookqa-val_Llama-3.1-8B.pt /data/ytzhang/probe/hidden_state/trivia-train_Llama-3.1-8B.pt /data/ytzhang/probe/hidden_state/trivia-val_Llama-3.1-8B.pt /data/ytzhang/probe/hidden_state/nq-train_Llama-3.1-8B.pt /data/ytzhang/probe/hidden_state/nq-val_Llama-3.1-8B.pt --hidden_dim 512 --lr 1e-4 --epochs 5