"""Write the first N GSM8K test questions as an AIPerf single_turn jsonl."""

import json
import sys

import pyarrow.parquet as pq

parquet, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
questions = pq.read_table(parquet, columns=["question"]).column(0).to_pylist()[:n]
with open(out, "w") as f:
    for q in questions:
        f.write(json.dumps({"text": q}) + "\n")
