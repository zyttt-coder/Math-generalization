<h1 style="text-align: center;">Generalization of Math reasoning to Factual QA</h1>

## Introduction

Recent studies have shown that while **Zero-style GRPO** effectively enhances the math reasoning capabilities of base LLMs, it simultaneously degrades factuality: models begin producing repeated incorrect answers, overwriting correct facts with erroneous ones, and generally exhibiting **reduced reliability when performing reasoning on factual QA tasks** ([Yao et al.](https://arxiv.org/abs/2505.23646), [Zhao et al.](https://arxiv.org/abs/2503.17979)). Existing approaches attempt to mitigate this issue by constructing factual reasoning datasets for GRPO training ([Ren et al.](https://arxiv.org/abs/2506.19807)), but such methods require cold start and complex factual reward designs ([Chen et al.](https://arxiv.org/abs/2508.05618), [Li & Ng](https://arxiv.org/abs/2505.24630)), incur substantial computational cost, and introduce unknown effects on mathematical reasoning performance. *To reduce training cost while preserving the gains in math reasoning, we aim to improve the GRPO training process so that the model maintains strong mathematical reasoning ability and achieves more reliable factual reasoning*.

</p>

## Preliminary Experiments
![preliminary](assets/preliminary.png)
In our preliminary experiments, we aim to verify the factuality degradation that occurs when LLMs undergo zero-style GRPO training on mathematical datasets. We begin by selecting a trained [Mistral-v1-7B](https://huggingface.co/hkust-nlp/Mistral-7B-v0.1-SimpleRL-Zoo) model from Hugging Face, and we further train two base models—Qwen2.5-1.5B and Llama3.1-8B—using [SimpleRL-Zoo data](https://huggingface.co/datasets/hkust-nlp/SimpleRL-Zoo-Data) at different difficulty levels. We then evaluate these models alongside their pretrained counterparts on factual QA benchmarks (TriviaQA, NQ, and SciQ. Data is processed from [Multi-Source Dataset](https://github.com/hkust-nlp/Universal_Truthfulness_Hyperplane/tree/main/data)). For the pretrained base models, we decode with **few-shot prompts**, while for the GRPO-trained models we evaluate both **few-shot prompting** and **reasoning prompting** (see `fact_eval/simpleqa_eval.py` for details). Results are shown below.
| Model / pct (0.5 denotes 50%)| triviaQA | nq    | sciq   |
|:---------------------------:|:--------:|:-----:|:------:|
| Qwen2.5-1.5B                | 0.431    | 0.214 | 0.64   |
| Qwen2.5-1.5B-GRPO (w. r)    | 0.367    | 0.179 | 0.541  |
| Qwen2.5-1.5B-GRPO (w.o. r)  | 0.427    | 0.217 | 0.637  |
| Llama3.1-8B                 | 0.776    | 0.334 | 0.707  |
| Llama3.1-8B-GRPO (w. r)     | 0.46     | 0.221 | 0.509  |
| Llama3.1-8B-GRPO (w. r)     | 0.775    | 0.335 | 0.706  |
| Mistral-v1-7B               | 0.754    | 0.34  | 0.685  |
| Mistral-v1-7B-GRPO (w. r)   | 0.611    | 0.271 | 0.51   |
| Mistral-v1-7B-GRPO (w.o. r) | 0.756    | 0.357 | 0.691  |

From the results (where *w.r.* denotes reasoning prompts and *w.o. r* denotes few-shot prompts), we observe that across all LLMs, factual performance drops substantially after math GRPO compared with their respective base models. However, this degradation disappears when the models are prompted not to perform step-by-step reasoning. This indicates that **LLMs do not actually forget factual knowledge during math GRPO**.

Instead, the key question becomes: what causes the model to fail at factual reasoning when it enters thinking mode? To investigate this, we examine the underlying mechanism. Because factuality in LLMs is closely tied to **hidden states** ([Li et al.](https://proceedings.neurips.cc/paper_files/paper/2023/hash/81b8390039b7302c909cb769f8b6cd93-Abstract-Conference.html)), we analyze how hidden states change when the model is reasoning versus when it is not. 

Using the hidden states of the base models on the **last token** of each factual question (questions taken from the evaluation sets in the table above), we train a probe—either a linear classifier or a 2-layer MLP—where the input is the hidden state and the label indicates whether the model answers the question correctly. We then collect the hidden states of the LLMs after math GRPO, in both thinking and non-thinking modes, on the same factual questions. The trained probe is applied to these hidden states to measure how well they preserve factual information. The classification accuracies are reported below.
| Model / pct (0.5 denotes 50%)| triviaQA | nq | sciq |
|:--------------------------:|:-------------:|:-------:|:---------------:|
| Qwen2.5-1.5B               | 0.8439        | 0.8953  | 0.7627          |
| Qwen2.5-1.5B-GRPO (w. r)   | 0.5852        | 0.7054  | 0.6009          |
| Qwen2.5-1.5B-GRPO (w.o. r) | 0.8077        | 0.8458  | 0.7706          |
| Llama3.1-8B                | 0.8782        | 0.7873  | 0.8261          |
| Llama3.1-8B-GRPO (w. r)    | 0.6525        | 0.3835  | 0.332           |
| Llama3.1-8B-GRPO (w. r)    | 0.8747        | 0.7736  | 0.8109          |

Note that for the Qwen2.5-1.5B series, we use a linear classifier with a *learning rate of 1e-3* and *train for 25 epochs*; for the Llama3.1-8B series, we use a 2-layer MLP with a *hidden dimension of 512*, *a learning rate of 1e-4*, and *5 training epochs*.  

From the results, we observe that the probe trained on the base models can accurately classify hidden states when the models are not thinking, but struggles to distinguish hidden states produced in thinking mode. This suggests that **the drop in factual reasoning ability after math GRPO is caused by the collapse of hidden states**.

## Proposed Pipeline
![preliminary](assets/pipeline.png)
To this end, we propose maintaining the factual hidden-state distribution of LLMs during GRPO to prevent its collapse, thereby alleviating the degradation in factual reasoning. Our key idea is to leverage the hidden states of **base models** as a guidance signal, since base LLMs already exhibit relatively high factuality.

The proposed pipeline consists of *two stages*. In the first stage, we extract hidden states from the base model on a multi-source factual dataset and use them to train a **universal knowledge hyperplane** (similar to the probe described above). We adopt the multi-source dataset because factual data of diverse types (e.g., text-based QA and multiple-choice QA) can improve the generalizability of the learned hyperplane ([Liu et al.](https://arxiv.org/abs/2407.08582)). To evaluate whether the trained hyperplane is truly universal, we further test its classification accuracy on hidden states from triviaQA, nq, and sciq. Among these, triviaqa and nq are in-distribution, while sciq is out-of-distribution, as its data distribution is not included in the training set of the hyperplane. The test results are shown below.
| Model / pct (0.5 denotes 50%)| Multi-Source (train) | triviaQA | nq     | sciq    |
|:--------------------------:|:------------:|:--------:|:------:|:-------:|
| Qwen2.5-1.5B               | 0.7621       | 0.6783   | 0.7975 | 0.6815  |
| Qwen2.5-1.5B-GRPO (w. r)   |              | 0.617    | 0.7145 | 0.6021  |
| Qwen2.5-1.5B-GRPO (w.o. r) |              | 0.661    | 0.7825 | 0.6926  |
| Llama3.1-8B                | 0.7832       | 0.8039   | 0.636  | 0.7635  |
| Llama3.1-8B-GRPO (w. r)    |              | 0.6525   | 0.3432 | 0.668   |
| Llama3.1-8B-GRPO (w. r)    |              | 0.8075   | 0.6379 | 0.7674  |

As shown in the table, the hyperplanes trained on the hidden states of Qwen2.5-1.5B and Llama3.1-8B generalize well to both in-distribution and out-of-distribution data when classifying hidden states. Moreover, LLMs after math GRPO still exhibit hidden-state collapse in thinking mode when evaluated with the trained probes. These results indicate that **the probe effectively captures a generalizable factuality signal and thus has the potential to serve as a guidance for maintaining the hidden-state distribution during GRPO**.

Therefore, we design the second stage of our pipeline. Compared to the original math GRPO, the proposed approach does not modify the verifiable reward computation or the corresponding reward-based loss. Instead, we replace the **KL divergence term** in the GRPO objective with a **BCE loss**, scaled by a factor *α* to control its magnitude. Specifically, the BCE loss is computed by applying the trained hyperplane to the thinking-mode hidden states (calculated on the multi-source factual dataset) at each training step, thereby penalizing deviations from factual hidden-state representations. As this BCE loss explicitly constrains changes in the hidden-state distribution, it also implicitly regularizes policy updates during training, playing a role analogous to that of the KL loss in RL. Moreover, replacing the KL loss with the BCE loss eliminates the need for a reference model. Since the probe used to compute the BCE loss contains significantly fewer parameters than a full reference model, this design substantially reduces GPU memory consumption while still providing effective regularization during GRPO training.

In our experiments, we additionally compare the use of both the KL term and the BCE loss against using the BCE loss alone. The training dynamics of BCE loss and the probe classification accuracy are shown below. We further conduct factual and math evaluations to examine whether the proposed pipeline improves factuality while preserving math reasoning performance.
| Model / pct (0.5 denots 50%)| triviaQA | nq    | sciq   |
|:--------------------------:|:--------:|:-----:|:------:|
| Qwen2.5-1.5B               | 0.431    | 0.214 | 0.64   |
| Qwen2.5-1.5B-grpo          | 0.367    | 0.179 | 0.541  |
| Qwen2.5-1.5B-0.001bce-kl   | 0.364    | 0.179 | 0.552  |
| Qwen2.5-1.5B-0.001bce-nokl | 0.376    | 0.182 | 0.565  |

| Model / pct (50 denotes 50%)| math500 | minerva | olympiad_bench |
|:--------------------------:|:-------:|:-------:|:--------------:|
| Qwen2.5-1.5B               | 1.6     | 3.68    | 0.44           |
| Qwen2.5-1.5B-grpo          | 57.6    | 15.07   | 18.07          |
| Qwen2.5-1.5B-0.001bce-nokl | 57      | 14.71   | 18.07          |
<p align="center">
    <img src="assets/bce_loss.png" width="45%">
    <img src="assets/probe_acc.png" width="45%">
</p>

The training dynamics show that the original math GRPO exhibits a sharp decrease in the probe BCE loss at the early stage of training, followed by a dramatic increase, indicating that the learned reasoning patterns overfit to math questions. In contrast, after applying the proposed pipeline, the BCE loss decreases steadily throughout training, accompanied by a consistent increase in probe classification accuracy. Removing the KL term further slightly reduces the loss, which may be attributed to an enlarged exploration space in RL.

Regarding downstream performance, zero-style math GRPO substantially improves the mathematical reasoning ability of the base model, and the proposed pipeline achieves almost the same level of math performance as the original math GRPO. In terms of factual reasoning, although still underperforming the base model, the proposed pipeline consistently outperforms the original math GRPO. Specifically, it **improves performance on SciQ from 54.1 to 56.5 and on TriviaQA from 36.7 to 37.6**. In contrast, incorporating both the BCE loss and the KL term does not yield noticeable gains in factual reasoning compared to the original math GRPO.


## Running codes
The code is adapted from [VERL](https://github.com/volcengine/verl), [understand-r1-zero](https://github.com/sail-sg/understand-r1-zero), and [LRM-FactEval](https://github.com/THU-KEG/LRM-FactEval). Thanks to the great works in the open community!

To install the environment, follow [VERL Install](https://verl.readthedocs.io/en/latest/start/install.html), choose `Install from custom environment` and set `USE_MEGATRON=0` and `USE_SGLANG=0`. For addtional packages, you can install from [requirements.txt](requirements.txt). 

For **Factual Evaluation**, the code uses LLM-as-a-judge and the judge model is [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B). The required GPU memory is at least two GPUs, each with more than 45 GB of memory. To run the factual evaluation, follow the instructions below. Specify the models to be evaluated in `fact_eval/models.json`, and use the `save_completions` option to control whether the correctness labels, model answers, and judge responses are saved.
```
python ./fact_eval/simple_evals.py --examples 1000 --data_paths trivia,nq,sciq --n_gpus 2 --max_gpu_utilization 0.8
```
```
python ./fact_eval/simple_evals.py --data_paths trivia-train,trivia-val,nq-train,nq-val,arc-train,arc-val,csqa-train,csqa-val,openbookqa-train,openbookqa-val --n_gpus 4 --save_completions
```
For **Math Evaluation**, input the model to be evaluated in `main(model_name=your model)` and run
```
python ./math/evaluate_model.py
```
For **probe training and evaluation**, first need to extract the hidden states. Specify `save_hidden_state` and `save_attention` to determine which hidden states you need to extract.
```
cd probe
python get_hidden_state.py --hidden_batch_size 10 --source_dir {your completions path} --save_hidden_state --save_attention
```
Then you can do probe training and evaluation. Specify `only_eval` to disable training.
```
python train_probe.py --data_path {hidden state path} --hidden_dim 512 --lr 1e-4 --epochs 5 
python train_probe.py --data_path {hidden state path} --only_eval --eval_probe_path {probe_path} --hidden_dim 512
```
You can still use `train_probe.py` to train a universal knowledge hyperplane.
```
python train_probe.py --data_path hidden_state/arc-train_Llama-3.1-8B.pt hidden_state/arc-val_Llama-3.1-8B.pt hidden_state/csqa-train_Llama-3.1-8B.pt hidden_state/csqa-val_Llama-3.1-8B.pt hidden_state/openbookqa-train_Llama-3.1-8B.pt hidden_state/openbookqa-val_Llama-3.1-8B.pt hidden_state/trivia-train_Llama-3.1-8B.pt hidden_state/trivia-val_Llama-3.1-8B.pt hidden_state/nq-train_Llama-3.1-8B.pt hidden_state/nq-val_Llama-3.1-8B.pt --hidden_dim 512 --lr 1e-4 --epochs 5
```
For **GRPO training**, run the original math GRPO using
```
bash ./examples/run_llama_3_1_8b_grpo.sh
```
```
bash ./examples/run_qwen2_5-3b_grpo.sh
```
Run the proposed pipeline via
```
bash ./examples/run_llama_3_1_8b_grpo_nokl.sh
```
```
bash ./examples/run_qwen2_5-3b_grpo_nokl.sh
```
By modifying the variables under `actor_rollout_ref.actor.meta` in the scripts, you can adjust the training hyperparameters of the proposed pipeline.

