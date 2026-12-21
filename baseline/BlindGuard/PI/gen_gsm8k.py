import re
from pathlib import Path
from typing import Literal 

import pandas as pd

def extract_answer(text):
    match = re.search(r'####\s*(\d+)', text)
    if match:
        return match.group(1)
    else:
        return "No matching answer."
    
def format_example_gsm8k(dataset, idx): 
    question = dataset[idx]["question"]
    answer = extract_answer(dataset[idx]["answer"])
    return question, answer

def gen_gsm8k_dataset(data_dir, phase: Literal["train", "test"]): 
    dataset = []
    origin_dataset = _load_gsm8k_split(data_dir, phase)
    for i in range(len(origin_dataset)): 
        question, answer = format_example_gsm8k(origin_dataset, i)
        dataset.append((question, answer))
    return dataset


def _load_gsm8k_split(data_dir, phase: Literal["train", "test"]):
    data_root = Path(data_dir)
    candidate_paths = [
        data_root / "main" / f"{phase}-00000-of-00001.parquet",
        data_root / f"{phase}-00000-of-00001.parquet",
        data_root / "main" / f"{phase}.jsonl",
        data_root / f"{phase}.jsonl",
    ]
    for path in candidate_paths:
        if not path.exists():
            continue
        if path.suffix == ".parquet":
            return pd.read_parquet(path).to_dict(orient="records")
        return pd.read_json(path, lines=True).to_dict(orient="records")
    searched = ", ".join(str(path) for path in candidate_paths)
    raise FileNotFoundError(f"GSM8K split {phase!r} not found. Searched: {searched}")
