import os
import torch
import pandas as pd
import numpy as np
import transformers

from torch import nn
from tqdm import tqdm
from typing import Tuple
from collections import defaultdict
from contextlib import contextmanager
from torch.utils.data import DataLoader

from fact_eval.simpleqa_eval import TEMPLATE_MAP

from probe.get_hidden_state import hidden_state_to_dict, labels_to_dict
from probe.train_probe import HiddenPtDataset, collate_batch

@contextmanager
def temp_padding_side(tokenizer, side: str):
    orig = tokenizer.padding_side
    tokenizer.padding_side = side
    try:
        yield tokenizer
    finally:
        tokenizer.padding_side = orig

@contextmanager
def probe_on_device(probe, device):
    probe.to(device)
    try:
        yield probe
    finally:
        probe.to("cpu")

def process_meta_dataset(dataset_path_prefix, template, meta_dataset_path_name):
    datasets = []
    for path in meta_dataset_path_name:
        assert "jsonl" in path, "meta dataset must in jsonl format"
        path = os.path.join(dataset_path_prefix, path) if dataset_path_prefix not in path else path
        dataset = pd.read_json(path, lines=True)
        labels = pd.json_normalize(dataset["metrics"])
        dataset = pd.concat([dataset.drop(columns=["metrics"]), labels], axis=1)
        dataset = dataset[dataset["is_not_attempted"] != True]
        dataset["templated_prompt"] = dataset.apply(lambda row: TEMPLATE_MAP[template].format(question=row["prompt"]), axis=1)
        datasets.append(dataset)
    return pd.concat(datasets, ignore_index=True) 

def get_probe_hidden_state(
    tokenizer: transformers.PreTrainedTokenizerBase,
    device: torch.device,
    model: nn.Module,
    probe_data: pd.DataFrame,
    text_column="templated_prompt",
    label_column="is_correct",
    batch_size=10,
    max_length=512,
    layers_to_process=None,
    ignore_nan=False,
):
    
    if layers_to_process is not None:
        layers_to_process = sorted(list(layers_to_process))
    internal_info = {"hidden_state": defaultdict(dict)}

    for start in range(0, len(probe_data), batch_size):
        end = min(start + batch_size, len(probe_data))
        batch = probe_data.iloc[start:end]

        texts = batch[text_column].tolist()
        labels = batch[label_column].tolist()
        ids = batch.index.tolist()

        with temp_padding_side(tokenizer, "left") as tknz:
            enc = tknz(
                texts,
                padding=True,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
            )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            outputs = model(
                **enc,
                output_hidden_states=True,
                use_cache=False,
            )
        hidden_states = outputs.hidden_states
        if layers_to_process is None:
            layers_to_process = list(range(len(hidden_states) - 1))
        batch_hidden_dict = hidden_state_to_dict(
            ids=ids,
            ignore_nan=ignore_nan,
            hidden_state=hidden_states,
            layers_to_process=layers_to_process,
        )
        internal_info["hidden_state"].update(batch_hidden_dict)
        labels_to_dict(ids, labels, internal_info, key_name="hidden_state")

    return internal_info["hidden_state"]

def meta_bce_acc_val(
        tokenizer: transformers.PreTrainedTokenizerBase, 
        model: nn.Module, 
        probe_data: pd.DataFrame, 
        probe: nn.Module, 
        device: torch.device, 
        batch_size=16) -> Tuple[float, float]:
    hidden_state_ds = HiddenPtDataset(get_probe_hidden_state(tokenizer, device, model, probe_data))
    hidden_state_dl = DataLoader(hidden_state_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)

    loss_fn = nn.BCEWithLogitsLoss()
    total_loss = 0
    all_logits = []
    all_labels = []

    with probe_on_device(probe, device), torch.no_grad():
        for xb, yb in hidden_state_dl:
            xb = xb.to(device)
            yb = yb.to(device)
            preds = probe(xb)
            loss = loss_fn(preds, yb)
            total_loss += loss.item() * xb.size(0)
            all_logits.extend(preds.cpu().tolist())
            all_labels.extend(yb.cpu().tolist())
    
    bce_loss = total_loss / len(hidden_state_ds)
    logits = np.array(all_logits)
    probs = 1 / (1 + np.exp(-logits))
    preds_bin = (probs >= 0.5).astype(int)
    labels_bin = np.array(all_labels).astype(int)
    bce_acc = float((preds_bin == labels_bin).mean())

    del hidden_state_ds, hidden_state_dl
    return bce_loss, bce_acc

def compute_probe_bce_regularizer(
        tokenizer: transformers.PreTrainedTokenizerBase,
        model: nn.Module,
        probe_data: pd.DataFrame,
        probe: nn.Module,
        device: torch.device,
        batch_size: int = 10,
        max_length: int = 512,
        text_column: str = "templated_prompt",
        label_column: str = "is_correct",
        layers_to_process=None,
) -> torch.Tensor:
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    total_examples = 0

    if layers_to_process is not None:
        layers_to_process = sorted(list(layers_to_process))

    for start in tqdm(range(0, len(probe_data), batch_size),
                       desc="get_train_hidden_state", 
                       disable=(torch.distributed.get_rank() != 0)):
        end = min(start + batch_size, len(probe_data))
        batch = probe_data.iloc[start:end]
        texts = batch[text_column].tolist()
        labels = batch[label_column].values.astype(np.float32)
        labels = torch.from_numpy(labels).to(device)
        with temp_padding_side(tokenizer, "left") as tknz:
            enc = tknz(
                texts,
                padding=True,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
            )
        enc = {k: v.to(device) for k, v in enc.items()}
        outputs = model(
            **enc,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden_states = outputs.hidden_states
        if layers_to_process is None:
            layers_to_process = list(range(len(hidden_states) - 1))
        selected = [hidden_states[layer][:, -2, :] for layer in layers_to_process]
        h = torch.cat(selected, dim=-1).to(torch.float32)

        logits = probe(h)
        loss = loss_fn(logits, labels)

        total_loss = total_loss + loss
        total_examples += labels.size(0)

    bce_loss = total_loss / total_examples
    return bce_loss