import os
import torch
import argparse
from transformers import AutoModelForCausalLM, AutoConfig
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.fsdp_utils import apply_fsdp2
from verl.workers.fsdp_workers import create_device_mesh

def parse_args():
    parser = argparse.ArgumentParser(description="Convert FSDP sharded checkpoints to HuggingFace format")
    parser.add_argument("--ckpt_dir", type=str, required=True,
                        help="Path to the directory containing model_world_size_*_rank_*.pt")
    return parser.parse_args()

def main():
    args = parse_args()
    hf_dir = os.path.join(args.ckpt_dir,"huggingface")

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    torch.distributed.init_process_group(
        backend="cpu:gloo,cuda:nccl",
        rank=rank,
        world_size=world_size
    )
    device_mesh = create_device_mesh(world_size=world_size, fsdp_size=-1)
    torch.cuda.set_device(rank)

    config = AutoConfig.from_pretrained(hf_dir)
    model = AutoModelForCausalLM.from_config(config).cuda()
    apply_fsdp2(model, {"mesh":device_mesh}, {})
    checkpoint_config = {"load_contents":["model"], "save_contents":["model", "hf_model"]}
    checkpoint_manager = FSDPCheckpointManager(model=model, checkpoint_config=checkpoint_config)
    checkpoint_manager.load_checkpoint(local_path=args.ckpt_dir, del_local_after_load=False)
    checkpoint_manager.save_checkpoint(local_path=args.ckpt_dir)

if __name__ == "__main__":
    main()
    #CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 to_huggingface.py --ckpt_dir "/model/ytzhang/llama_best_ckpt/global_step_170/actor"
    #CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 to_huggingface.py --ckpt_dir "/model/ytzhang/qwen2.5-1.5B-grpo-ckpts/global_step_210/actor"