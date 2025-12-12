import argparse
import os
import json
import re

import datasets

from verl.utils.hdfs_io import copy, makedirs



def extract_solution(solution_str):
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
    assert solution is not None
    final_solution = solution.group(0)
    final_solution = final_solution.split("#### ")[1].replace(",", "")
    return final_solution


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # parser.add_argument("--local_dir", default="~/data/gsm8k")
    parser.add_argument("--local_dir", default="/data/math12k")
    parser.add_argument("--hdfs_dir", default=None)

    args = parser.parse_args()

    data_source = "openai/gsm8k"
    # data_source = "hiyouga/math12k"

    dataset = datasets.load_dataset(data_source, "main", split='test')
     # ----------------------------- 新增：保存到本地目录 -----------------------------
    save_dir = "/public/home/hongy/sjcao/R-Zero-main/test_result/temp_dataset"
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "dataset.jsonl")

    with open(save_path, "w", encoding="utf-8") as f:
        for item in dataset:
            json_record = json.dumps(item, ensure_ascii=False)
            f.write(json_record + "\n")

    print(f"Dataset saved to: {save_path}")