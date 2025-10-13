import json
import os
import argparse
from simpleqa_eval import SimpleQAEval, LocalSampler

def main():
    parser = argparse.ArgumentParser(
        description="Run sampling and evaluations using different samplers and evaluations."
    )
    parser.add_argument(
        "--examples", type=int, help="Number of examples to use (overrides default)"
    )
    parser.add_argument("--models", type=str, default="~/verl/fact_eval/models.json", help="path to a JSON file with a list of model configs, including model name, model path, and prompt format")
    parser.add_argument("--data_paths", type=str, default="trivia", help="comma-separated data paths, e.g. 'trivia,nq,sciq'")
    parser.add_argument("--temperature", type=float, default=0.0, help="temperature in sampling")
    parser.add_argument("--top_p", type=float, default=1.0, help="top_p in sampling")
    parser.add_argument("--max_new_tokens", type=int, default=1024, help="maximum number of new tokens for generation")
    parser.add_argument("--n_gpus", type=int, default=1, help="number of gpus used in sampling")
    parser.add_argument("--max_gpu_utilization", type=float, default=0.9, help="max gpu utilization for vllm generation")
    parser.add_argument("--save_completions", action="store_true", help="whether to save the completions")

    args = parser.parse_args()
    
    with open(os.path.expanduser(args.models), "r") as f:
        model_configs = json.load(f)
    assert isinstance(model_configs, list)

    data_paths = [p.strip() for p in args.data_paths.split(",") if p.strip()]

    for data_path in data_paths:
        eval_obj = SimpleQAEval(
            grader_model="Qwen/Qwen3-32B",
            num_examples=args.examples,
            data_path=data_path,
            save_completions=args.save_completions
        )
        for model_config in model_configs:
            model_name = model_config["model_name"]
            sampler = LocalSampler(
                model_path=model_config["model_path"],
                model_name=model_name,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                prompt_format=model_config["prompt_format"],
                n_gpus=args.n_gpus,
                max_gpu_utilization=args.max_gpu_utilization
            )
            result = eval_obj(sampler)
            result_filename = f"/data/ytzhang/metrics/{data_path}_{model_name}.json"
            with open(result_filename, "w") as f:
                f.write(json.dumps(result, indent=2))
            print(f"Writing results to {result_filename}")
    
if __name__ == "__main__":
    main()
    # CUDA_VISIBLE_DEVICES=6,7 python ./fact_eval/simple_evals.py --examples 1000 --data_paths trivia,nq,sciq --n_gpus 2 --max_gpu_utilization 0.8
    # CUDA_VISIBLE_DEVICES=0,1,2,3 python ./fact_eval/simple_evals.py --data_paths trivia-train,trivia-val,nq-train,nq-val,arc-train,arc-val,csqa-train,csqa-val,openbookqa-train,openbookqa-val --n_gpus 4 --save_completions