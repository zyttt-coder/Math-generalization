# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import argparse
import torch
import random

import pandas as pd
from collections import defaultdict
from baukit import TraceDict
from tqdm import tqdm
import argparse
import gc
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_MAP = {
    "Llama-3.1-8B-grpo-think": "/model/ytzhang/llama3.1-8B-grpo-ckpts/global_step_220/actor/huggingface",
    "Llama-3.1-8B-grpo": "/model/ytzhang/llama3.1-8B-grpo-ckpts/global_step_220/actor/huggingface",
    "Llama-3.1-8B": "/model/ytzhang/LLM-Research/Meta-Llama-3.1-8B",
    "Qwen2.5-1.5B-grpo-think": "/model/ytzhang/qwen2.5-1.5B-grpo/global_step_220/actor/huggingface",
    "Qwen2.5-1.5B-grpo": "/model/ytzhang/qwen2.5-1.5B-grpo/global_step_220/actor/huggingface",
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B",
    "Mistral-7B-v0.1": "mistralai/Mistral-7B-v0.1"
}

def hidden_state_to_dict(ids, ignore_nan, hidden_state, layers_to_process):
    hidden_state_dict = defaultdict(dict)
    for layer in layers_to_process:
        tmp = hidden_state[layer] # [batch_size, sequence_length, hidden_dim]
        all_last_token_hidden_states = tmp[:, -2, :]
        for bidx, id in enumerate(ids): # len(ids) == batch_size
            h = all_last_token_hidden_states[bidx] # (hidden_dim,)    
            if torch.isnan(h).all():
                print("nan", layer)
                print("id", id)
                if ignore_nan:
                    hidden_state_dict[id][layer] = h.cpu().half() # float 16
                    continue
                else:
                    assert False
            else:
                hidden_state_dict[id][layer] = h.cpu().half() # float 16
    return hidden_state_dict

def labels_to_dict(ids, labels, internal_info, key_name):
    for bidx, id in enumerate(ids):
        internal_info[key_name][id]['label'] = labels[bidx]
    
def get_batch_internal_info(internal_info, ids, texts, labels, model, tokenizer, layers_to_process,
                            save_hidden_state=False,
                            save_attention=False, 
                            ignore_nan=False,
                            max_length=512):
    selected = []
    if save_attention:
        selected = [f"model.layers.{i}.self_attn.o_proj" for i in range(model.config.num_hidden_layers)]

    inputs = tokenizer(texts, padding=True, return_tensors="pt", max_length=max_length, truncation=True)
    with torch.no_grad():
        inputs = inputs.to(model.device)
        with TraceDict(model, selected, retain_input=True) as ret:
            outputs = model(**inputs,
                            output_hidden_states=save_hidden_state)

    if save_hidden_state:
        internal_info['hidden_state'].update(hidden_state_to_dict(ids, ignore_nan, outputs.hidden_states, layers_to_process))
        labels_to_dict(ids, labels, internal_info, 'hidden_state')
    if save_attention:
        head_wise_hidden_state = [ret[head].input for head in selected]
        internal_info['attention'].update(hidden_state_to_dict(ids, ignore_nan, head_wise_hidden_state, layers_to_process))
        labels_to_dict(ids, labels, internal_info, 'attention')

def prepare_internal_info(source_dir, layers_to_process, batch_size, save_hidden_state,
                          save_attention, max_length=500):
    print("prepare internal_info source_dir", source_dir)
    for source_path in os.listdir(source_dir):
        print("source_path", source_path)
        internal_info = {}
        if save_hidden_state:
            internal_info['hidden_state'] = defaultdict(dict)
        if save_attention:
            internal_info['attention'] = defaultdict(dict)
        
        dataset_name, model_name = source_path[:-6].split("_")
        assert model_name in MODEL_MAP.keys()
        model_name_map = MODEL_MAP[model_name]

        model = AutoModelForCausalLM.from_pretrained(model_name_map, cache_dir="/model/ytzhang", torch_dtype=torch.float16, device_map="auto")
        tokenizer = AutoTokenizer.from_pretrained(model_name_map)
        tokenizer.pad_token = tokenizer.eos_token
        model.resize_token_embeddings(len(tokenizer))
        tokenizer.padding_side = "left"
        if not layers_to_process:
            layers_to_process = [i for i in range(model.config.num_hidden_layers)]

        dataset = pd.read_json(f"{source_dir}/{source_path}", lines=True)
        labels = pd.json_normalize(dataset["metrics"])
        dataset = pd.concat([dataset.drop(columns=["metrics"]), labels], axis=1)
        dataset = dataset[dataset["is_not_attempted"] != True]
        
        for i in tqdm(range(0, len(dataset), batch_size)):
            batch = dataset.iloc[i : min(i + batch_size, len(dataset))]
            texts = batch["templated_prompt"].to_list()
            labels = batch["is_correct"].to_list()
            ids = list(range(i, i + len(batch)))
            print("prepare_internal_info for", len(texts), "samples")
            get_batch_internal_info(internal_info, ids, texts, labels, model, tokenizer, layers_to_process,
                                    save_hidden_state = save_hidden_state, 
                                    save_attention = save_attention, 
                                    max_length=max_length)
        if save_hidden_state:
            save_path = f"/data/ytzhang/probe/hidden_state/{dataset_name}_{model_name}.pt"
            torch.save(internal_info["hidden_state"], save_path)
            print(f"Successfully save hidden state to {save_path}!")            

        if save_attention:
            save_path = f"/data/ytzhang/probe/attention/{dataset_name}_{model_name}.pt"
            torch.save(internal_info["attention"],save_path)
            print(f"Successfully save attention to {save_path}!")

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == '__main__':
    random.seed(42)

    parser = argparse.ArgumentParser()
    parser.add_argument("--layers_to_process", nargs='*', type=str)
    parser.add_argument("--hidden_batch_size", type=int, default=64)
    parser.add_argument("--source_dir", type=str, default="~") 
    parser.add_argument("--save_hidden_state", action="store_true")
    parser.add_argument("--save_attention", action="store_true")
    parser.add_argument("--max_seq_length", type=int, default=512)

    args = parser.parse_args()
    args.layers_to_process = sorted([int(x) for x in args.layers_to_process]) if args.layers_to_process else []
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', args.device)
    all_internal_info = prepare_internal_info(args.source_dir, args.layers_to_process, args.hidden_batch_size, 
                                              args.save_hidden_state, args.save_attention, max_length=args.max_seq_length)
    
    # CUDA_VISIBLE_DEVICES=0 python get_hidden_state.py --hidden_batch_size 100 --source_dir /data/ytzhang/completions --save_hidden_state --save_attention
    
                            