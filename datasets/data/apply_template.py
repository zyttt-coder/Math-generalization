import argparse
import pandas as pd

TEMPLATE = "Question:\n{input}\nPut your final answer within \\boxed{{}}.\nAnswer:\nLet's think step by step.\n"

def main():
    parser = argparse.ArgumentParser(description="Filter JSON by label==1 and export problem/answer CSV.")
    parser.add_argument("--input", help="Path to input JSON file")
    parser.add_argument("--output", help="Path to output CSV file")
    args = parser.parse_args()

    dataframe = pd.read_parquet(args.input)
    for i, row in dataframe.iterrows():
        row['prompt'][0]['content'] = TEMPLATE.format(input=row['extra_info']['question'])
    dataframe.to_parquet(args.output, engine="pyarrow", index=False)

main()