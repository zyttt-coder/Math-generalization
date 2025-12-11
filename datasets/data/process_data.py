"""
Convert a JSON list of QA dicts to a CSV of problem/answer pairs,
keeping only items with label == 1.

Usage:
    python json_to_csv.py input.json output.csv
"""
import json
import csv
import argparse
import os
from typing import Any

def is_label_one(label: Any) -> bool:
    """Return True if label represents logical '1'."""
    return label in (1, "1", True, "True", "true")

def strip_outer_quotes(s: str) -> str:
    """Remove a single leading and trailing double quote if both exist."""
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s

def convert_json_to_csv(input_path: str, output_path: str, train_split: float, encoding: str = "utf-8") -> int:
    """Convert and write CSV. Returns number of rows written (excluding header)."""
    # Load JSON
    with open(input_path, "r", encoding=encoding) as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of objects.")

    rows = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError
        label = item.get("label")
        if not is_label_one(label):
            continue

        question = item.get("question", "")
        answer = item.get("answer", "")
        # Clean up whitespace
        if isinstance(question, str):
            question = question.strip()
        else:
            question = str(question)
        if isinstance(answer, str):
            answer = answer.strip()
        else:
            answer = str(answer)

        question = strip_outer_quotes(question.strip())
        answer = strip_outer_quotes(answer.strip())
        if answer.endswith("."):
            answer = answer[:-1]

        rows.append({"problem": question, "answer": answer})

    if 0 < train_split < 1:
        os.makedirs(os.path.join(os.path.dirname(output_path), "probe_train"), exist_ok=True)
        os.makedirs(os.path.join(os.path.dirname(output_path), "probe_val"), exist_ok=True)
        train_output_path = os.path.join(os.path.dirname(output_path), "probe_train", os.path.basename(output_path))
        val_output_path = os.path.join(os.path.dirname(output_path), "probe_val", os.path.basename(output_path))
        n_train = int(len(rows) * train_split)

        with open(train_output_path, "w", newline="", encoding=encoding) as csvfile:
            fieldnames = ["problem", "answer"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
            writer.writeheader()
            for r in rows[:n_train]:
                writer.writerow(r)
        print(f"Saved {n_train} rows to {train_output_path}")

        with open(val_output_path, "w", newline="", encoding=encoding) as csvfile:
            fieldnames = ["problem", "answer"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
            writer.writeheader()
            for r in rows[n_train:]:
                writer.writerow(r)
        print(f"Saved {len(rows)-n_train} rows to {val_output_path}")
    else:
        # Write CSV
        with open(output_path, "w", newline="", encoding=encoding) as csvfile:
            fieldnames = ["problem", "answer"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        print(f"Saved {len(rows)} rows to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Filter JSON by label==1 and export problem/answer CSV.")
    parser.add_argument("--input", help="Path to input JSON file")
    parser.add_argument("--output", help="Path to output CSV file")
    parser.add_argument("--train_split", default=1.0, type=float, help="fraction of training split")
    args = parser.parse_args()

    convert_json_to_csv(args.input, args.output, args.train_split)

if __name__ == "__main__":
    main()
