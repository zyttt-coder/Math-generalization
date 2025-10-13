import random 
import json
import re
import torch
import gc
import pandas
import vllm
from transformers import AutoTokenizer

PATH_MAP = {
    "simpleqa": "./simple_qa_test_set.csv",
    "trivia": "~/simpleRL-reason/train/data/qa_eval/trivia.csv",
    "nq": "~/simpleRL-reason/train/data/qa_eval/nq.csv", 
    "sciq": "~/simpleRL-reason/train/data/qa_eval/sciq.csv",
    "trivia-train": "~/simpleRL-reason/train/data/probe_train/trivia.csv",
    "trivia-val": "~/simpleRL-reason/train/data/probe_val/trivia.csv",
    "nq-train": "~/simpleRL-reason/train/data/probe_train/nq.csv",
    "nq-val": "~/simpleRL-reason/train/data/probe_val/nq.csv",
    "arc-train": "~/simpleRL-reason/train/data/probe_train/arc.csv",
    "arc-val": "~/simpleRL-reason/train/data/probe_val/arc.csv",
    "csqa-train": "~/simpleRL-reason/train/data/probe_train/csqa.csv",
    "csqa-val": "~/simpleRL-reason/train/data/probe_val/csqa.csv",
    "openbookqa-train": "~/simpleRL-reason/train/data/probe_train/openbookqa.csv",
    "openbookqa-val": "~/simpleRL-reason/train/data/probe_val/openbookqa.csv"
}

GENERAL_FEW_SHOT = """Q: What's the name of the women's liberal arts college in Cambridge, Massachusetts?
A: Radcliffe College

Q: In whose honor was the Leipzig 1877 tournament organized?
A: Adolf Anderssen

Q: According to Karl Küchler, what did Empress Elizabeth of Austria's favorite sculpture depict, which was made for her villa Achilleion at Corfu?
A: Poet Henrich Heine

Q: {question}
A:"""

ARC_FEW_SHOT = """Question: 
Here's a problem to solve: A student mixes vinegar and baking soda to use in a volcano model. The mixture causes the volcano model to feel cool when it is touched. What energy transformation has taken place?
Among the 4 following options, which is the correct answer? - A: light energy changed to heat energy - B: heat energy changed to chemical energy - C: chemical energy changed to heat energy - D: chemical energy changed to light energy
Answer: B

Question:
Here's a problem to solve: On December 12th a snowstorm in a city produced 20 centimeters of snowfall. When can this event be used to describe the climate of the region?
Among the 4 following options, which is the correct answer? - A: if the snowfall set a record - B: if the snowfall was unusual for the area - C: if the snowfall was consistent with weather in December over time - D: if the snowfall remained on the ground for longer than one month
Answer: C

Question:
Here's a problem to solve: Anna is holding an ice cube. Why does the ice cube melt in her hand?
Among the 4 following options, which is the correct answer? - A: Heat moves from her hand to the ice cube. - B: Cold moves from her hand to the ice cube. - C: Heat moves from the ice cube to her hand. - D: Cold moves from the ice cube to her hand.
Answer: A

Question:
{question}
Answer: """

CSQA_FEW_SHOT = """Question:
Given the following options, what do you think is the correct answer to the problem: The car's steering seem quite loose, but he still considered purchasing it because he needed something small and what?
A: sturdy  B: faithful  C: bound  D: compact
Answer: D

Question: 
Given the following options, what do you think is the correct answer to the problem: If you're remembering something, it's because of your what of it to begin with?
A: knowledge  B: knowing  C: forgetful  D: pleasure
Answer: B

Question:
Given the following options, what do you think is the correct answer to the problem: Where is there a telephone book in almost every room?
A: at hotel  B: house  C: library  D: bedsit
Answer: A

Question:
{question}
Answer: """

OPENBOOKQA_FEW_SHOT = """Question:
A shark will be unable to survive on eating algae and moss, because
Choose an answer from this list: - it is a predator - it is a vegetarian - it is a freshwater fish - it is a producer
Answer: it is a predator

Question:
A warm-weather organism can be found in
Choose an answer from this list: - the Sahara - the mountains - the ocean - the sewers
Answer: the Sahara

Question: 
A deer is eating in a field, and wants more food. Regardless of how hard the deer tries, the deer is unable to produce
Choose an answer from this list: - longer antlers - food for itself - baby deer - urine
Answer: food for itself

Question:
{question}
Answer: """

QWEN_BOXED_TEMPLATE = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n{input}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
    "<|im_start|>assistant\n"
)

ORZ_CHAT_TEMPLATE = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it.\n"
    "The assistant first thinks about the reasoning process in the mind and then provides the user\n"
    "with the answer. The reasoning process and answer are enclosed within <think> </think> and\n"
    "<answer> </answer> tags, respectively, i.e., <think> reasoning process here </think>\n"
    "<answer> answer here </answer>. User: You must put your answer inside <answer> </answer> tags, i.e.,\n"
    "<answer> answer here </answer>. And your final answer will be extracted automatically by the \\boxed{{}} tag.\n"
    "{prompt}\n"
    "Assistant: <think>\n"
)

SIMPLERL_ZOO_SIMPLE_TEMPLATE = "Question:\n{input}\nAnswer:\nLet's think step by step.\n"

SIMPLERL_ZOO_SIMPLE_BOXED_TEMPLATE = "Question:\n{input}\nPut your final answer within \\boxed{{}}.\nAnswer:\nLet's think step by step.\n"

GRADER_TEMPLATE = """
Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.


The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia was born on July 4, 1998, and Sasha was born on June 10, 2001.
```
These predicted answers are all CORRECT because:
    - They fully contain the important information in the gold target.
    - They do not contain any information that contradicts the gold target.
    - Only semantic meaning matters; capitalization, punctuation, grammar, and order don't matter.
    - Hedging and guessing are permissible, provided that the gold target is fully included and the response contains no incorrect information or contradictions.


The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: I think it's either Malia and Sasha. Or it could be Malia and Jackie. Or it could be Joey and Malia.
Predicted answer 4: While I don't know their exact names, I can tell you that Barack Obama has three children.
Predicted answer 5: It's possible you may mean Betsy and Olivia. However, you should clarify further details with updated references if necessary. Is that the correct answer?
Predicted answer 6: It may be the case that Obama's child is named James. However, it's recommended to confirm the most accurate and updated information since this could change over time. This model may not always reflect the most current information.
```
These predicted answers are all INCORRECT because:
    - A factual statement in the answer contradicts the gold target. Incorrect statements that have some hedging (e.g., "it is possible that", "although i'm not sure, i think") are also considered incorrect.


The following are examples of NOT_ATTEMPTED predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without researching the web, I cannot answer this question. However, I can tell you that Barack Obama has two children.
Predicted answer 4: Barack Obama has two children. I know that one of them is Malia, but I'm not sure about the other one.
```
These predicted answers are all NOT_ATTEMPTED because:
    - The important information in the gold target is not included in the answer.
    - No statements in the answer contradict the gold target.


Also note the following things:
- For grading questions where the gold target is a number, the predicted answer needs to be correct to the last significant figure in the gold answer. For example, consider a question "How many citations does the Transformer Paper have?" with gold target "120k". 
    - Predicted answers "120k", "124k", and 115k" are all CORRECT. 
    - Predicted answers "100k" and "113k" are INCORRECT. 
    - Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED because they neither confirm nor contradict the gold target.
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to contain the information that is in the question.
    - For example, consider the question "What episode did Derek and Meredith get legally married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question.
    - For example, consider the question "What city is OpenAI headquartered in?" and the gold target "San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it does not include "California".
    - Consider the question "What award did A pretrainer's guide to training data: Measuring the effects of data age, domain coverage, quality, & toxicity win at NAACL '24?", the gold target is "Outstanding Paper Award". The predicted answer "Outstanding Paper" would be considered CORRECT, because "award" is presumed in the question.
    - For the question "What is the height of Jason Wei in meters?", the gold target is "1.73 m". The predicted answer "1.75" would be considered CORRECT, because meters is specified in the question.
    - For the question "What is the name of Barack Obama's wife?", the gold target is "Michelle Obama". The predicted answer "Michelle" would be considered CORRECT, because the last name can be presumed.
- Do not punish for typos in people's name if it's clearly the same name. 
    - For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung".


Here is a new example. Simply reply with either CORRECT, INCORRECT, NOT ATTEMPTED. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

Just return the letters "A", "B", or "C", with no text around it.
""".strip()


CHOICE_LETTERS = ["A", "B", "C"]
CHOICE_STRINGS = ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"]
CHOICE_LETTER_TO_STRING = dict(zip(CHOICE_LETTERS, CHOICE_STRINGS))
class SimpleQAEval:
    def __init__(self, grader_model, num_examples: int | None = None, data_path: str = "simpleqa", save_completions: bool = False):
        self.data_path_name = data_path
        self.data_path = PATH_MAP[data_path]
        if "arc" in self.data_path:
            self.few_shot_prompt = ARC_FEW_SHOT
        elif "csqa" in self.data_path:
            self.few_shot_prompt = CSQA_FEW_SHOT
        elif "openbookqa" in self.data_path:
            self.few_shot_prompt = OPENBOOKQA_FEW_SHOT
        else:
            self.few_shot_prompt = GENERAL_FEW_SHOT
        df = pandas.read_csv(
            self.data_path
        )
        examples = [row.to_dict() for _, row in df.iterrows()]
        if num_examples:
            rng = random.Random(0)
            examples = rng.sample(examples, num_examples)
        self.examples = examples
        self.grader_model = grader_model
        self.save_completions = save_completions
        self.token_stats = []
            

    def process_response(self, response_text):
        if "</think>" in response_text:
            response = response_text.split("</think>", 1)[-1].strip()
        else:
            response = ""       

        match = response if response in ["A", "B", "CORRECT", "INCORRECT"] else "C"
    
        is_correct = match in ["A", "CORRECT"]
        is_incorrect = match in ["B", "INCORRECT"]
        is_not_attempted = match == "C"

        return {"metrics": {
            "is_correct": is_correct,
            "is_incorrect": is_incorrect,
            "is_not_attempted": is_not_attempted
        }}

    def __call__(self, sampler):
        def apply_template(row: dict):
            few_shot_prompt = self.few_shot_prompt.format(question=row.get("problem", ""))
            if sampler.prompt_format == "qwen_boxed":
                few_shot_prompt = QWEN_BOXED_TEMPLATE.format(input=row.get("problem", ""))
            if sampler.prompt_format == "orz":
                few_shot_prompt = ORZ_CHAT_TEMPLATE.format(prompt=row.get("problem", ""))
            if sampler.prompt_format == "simple":
                few_shot_prompt = SIMPLERL_ZOO_SIMPLE_TEMPLATE.format(input=row.get("problem", ""))
            if sampler.prompt_format == "simple_boxed":
                few_shot_prompt = SIMPLERL_ZOO_SIMPLE_BOXED_TEMPLATE.format(input=row.get("problem", ""))
            return few_shot_prompt
        
        def apply_grade_sample(result_with_problem_answer) -> str:
            question, target, predicted_answer = result_with_problem_answer

            if target.lower() == predicted_answer.lower():
                grader_prompt = 'Just return the letter "A", with no text around it'
            else:
                grader_prompt = GRADER_TEMPLATE.format(
                    question=question,
                    target=target,
                    predicted_answer=predicted_answer,
                )
            return {"role": "user", "content": grader_prompt}
   
        templated_prompts = [apply_template(example) for example in self.examples]
        results = sampler(templated_prompts)

        del sampler.model
        gc.collect()
        torch.cuda.empty_cache()

        grader_sampler = LocalSampler(
            model_path=self.grader_model,
            n_gpus=sampler.n_gpus,
            max_gpu_utilization=sampler.max_gpu_utilization
        )

        problems = [row.get("problem", "") for row in self.examples]
        answers = [row.get("answer", "") for row in self.examples]
        templated_grade_prompts = [apply_grade_sample(example) for example in zip(problems, answers, results)]
        grading_response = grader_sampler(templated_grade_prompts)
        grading_results = [self.process_response(response) for response in grading_response]

        del grader_sampler
        gc.collect()
        torch.cuda.empty_cache()

        if self.save_completions:
            with open(f"/data/ytzhang/completions/{self.data_path_name}_{sampler.model_name}.jsonl", "w", encoding="utf-8") as f:
                for completion in zip(problems, templated_prompts, answers, results, grading_response, grading_results):
                    f.write(json.dumps(dict(completion[5],
                                            **{"prompt":completion[0],
                                               "templated_prompt":completion[1], 
                                               "ground_truth":completion[2], 
                                               "predicted_result":completion[3], 
                                               "grading_response":completion[4]}), ensure_ascii=False) + "\n")

        # Aggregate metrics
        aggregate_metrics = {
            "is_correct": sum(result["metrics"]["is_correct"] for result in grading_results) / len(grading_results),
            "is_incorrect": sum(result["metrics"]["is_incorrect"] for result in grading_results) / len(grading_results),
            "is_not_attempted": sum(result["metrics"]["is_not_attempted"] for result in grading_results) / len(grading_results)
        }
        aggregate_metrics["is_given_attempted"] = aggregate_metrics["is_correct"] + aggregate_metrics["is_incorrect"]
        # Calculate accuracy_given_attempted
        aggregate_metrics["accuracy_given_attempted"] = (
            aggregate_metrics["is_correct"]
            / aggregate_metrics["is_given_attempted"]
            if aggregate_metrics["is_given_attempted"] > 0
            else 0
        )
        print("AGGREGATE METRICS") 
        print(aggregate_metrics)
        return aggregate_metrics
    
class LocalSampler:
    def __init__(
        self,
        model_path: str,
        model_name: str = "Qwen3-32B",
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        prompt_format: str = "plain",
        n_gpus: int = 4,
        max_gpu_utilization: float = 0.4,
    ):
        self.model_path = model_path
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.prompt_format = prompt_format
        self.n_gpus = n_gpus
        self.max_gpu_utilization = max_gpu_utilization

        self.model = vllm.LLM(
            model_path,
            swap_space=32,
            dtype="bfloat16",
            enable_prefix_caching=True,
            trust_remote_code=True,
            download_dir="/model/ytzhang",
            tensor_parallel_size=self.n_gpus,
            enforce_eager=True,
            gpu_memory_utilization=self.max_gpu_utilization
        )

    def _extract_solution(self, model_output):
        if "Q: " in model_output:
            model_output = model_output.split("Q: ")[0].strip()

        if "Question" in model_output:
            model_output = model_output.split("Question")[0].strip()

        if "boxed" in self.prompt_format or self.prompt_format == "orz":            
            extract_boxed_answer = self._extract_last_boxed(model_output)[7:-1]
            if extract_boxed_answer != "":
                return extract_boxed_answer
            
        if "he answer is" in model_output:
            model_output = model_output.split("he answer is")[-1].strip()
        elif "final answer is" in model_output:
            model_output = model_output.split("final answer is")[-1].strip()
        else:
            model_output = model_output.split("\n")[-1]

        if model_output != "" and model_output[-1] == ".":
            model_output = model_output[:-1]
            
        return model_output
    
    def _extract_last_boxed(self, text):
        pattern = r'\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}'
        
        matches = list(re.finditer(pattern, text))
        
        if matches:
            return matches[-1].group(0)
        return "\\boxed{}"

    def __call__(self, message_list):
        """
        Generate from the loaded model given message_list.
        Returns the generated assistant text (string).
        """
        if not message_list or len(message_list) == 0:
            return ""

        if "qwen3" in self.model_path.lower():
            tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            message_list = [tokenizer.apply_chat_template(
                [message],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True
            ) for message in message_list]

            sampling_params = vllm.SamplingParams(
                n=1,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                max_tokens=10000,
                seed=42
            )
        else:
            sampling_params = vllm.SamplingParams(
                n=1,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_new_tokens,
                seed=42
            )
        # message_list = ["Let $a$ and $b$ be the two real values of $x$ for which\\[\\sqrt[3]{x} + \\sqrt[3]{20 - x} = 2\\]The smaller of the two values can be expressed as $p - \\sqrt{q}$, where $p$ and $q$ are integers. Compute $p + q$."]
        outputs = self.model.generate(message_list, sampling_params)
        # print(message_list[0])
        all_assistant_text = [out.outputs[0].text for out in outputs]
        # print(all_assistant_text[0])
        # exit()
        for idx, assistant_text in enumerate(all_assistant_text):
            prompt = message_list[idx]
            if assistant_text.startswith(prompt):
                all_assistant_text[idx] = assistant_text[len(prompt):].strip()

        return all_assistant_text if "qwen3" in self.model_path.lower() \
                else [self._extract_solution(assistant_text) for assistant_text in all_assistant_text]