import json
import os
import re
import argparse


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute accuracy metrics for MM-CoT video benchmark"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to model prediction JSONL file",
    )
    return parser.parse_args()


def compute_single_accuracy(json_file):
    total = 0
    correct = 0

    with open(json_file, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    for sample in data:
        right_answer = [x.strip() for x in sample["Right_answer"].split(",")]
        pred_answer = [x.strip() for x in sample["Predicted_Answer"].split(",")]

        right_pairs = ["->".join(seq.split("->")[:2]) for seq in right_answer]
        pred_pairs = ["->".join(seq.split("->")[:2]) for seq in pred_answer]
        
        if set(pred_pairs) == set(right_pairs):
            sample_correct = 1
        else:
            sample_correct = 0

        total += 1
        correct += sample_correct

    overall_acc = correct / total if total > 0 else 0
    return overall_acc


def compute_multi_accuracy(jsonl_file_path):

    def parse_chain(s: str):
        mapping = {}
        if not isinstance(s, str):
            return mapping

        for chunk in s.split(","):
            seg = chunk.strip()
            if not seg:
                continue
            m = re.match(r'^(A[123])\s*->\s*(B\d+)\s*->\s*(C\d+)$', seg)
            if m:
                a, b, c = m.groups()
                mapping[a] = (b, c)
        return mapping

    total_samples = 0
    fully_correct = 0

    slot_keys = ["A1", "A2", "A3"]
    slot_totals = {k: 0 for k in slot_keys}
    slot_correct = {k: 0 for k in slot_keys}

    with open(jsonl_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)

            total_samples += 1

            right_answer = item.get("Right_answer", "")
            pred_answer = item.get("Predicted_Answer", "")

            right_map = parse_chain(right_answer)
            pred_map  = parse_chain(pred_answer)

            if right_map == pred_map and len(right_map) > 0:
                fully_correct += 1

            for k in slot_keys:
                if k in right_map:
                    slot_totals[k] += 1
                    if k in pred_map and pred_map[k] == right_map[k]:
                        slot_correct[k] += 1

    sample_acc = (fully_correct / total_samples) if total_samples > 0 else 0.0

    return sample_acc


if __name__ == "__main__":
    args = parse_args()

    single_acc = compute_single_accuracy(args.input)
    multi_acc = compute_multi_accuracy(args.input)

    print(f"Single Accuracy: {single_acc:.2%}")
    print(f"Multi Accuracy: {multi_acc:.2%}")