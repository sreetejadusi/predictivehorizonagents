#!/usr/bin/env python3
import glob
import json
from collections import Counter

files = glob.glob("results/phase4/khanal/raw/*.json")
tool_counts = Counter()
error_types = Counter()
output_lengths = []
token_counts = []
latencies = []
has_tool_input = 0
has_tool_output = 0

for fpath in files:
    with open(fpath, "r") as f:
        data = json.load(f)
    for s in data.get("steps", []):
        tname = s.get("tool_name", "unknown")
        tool_counts[tname] += 1
        err = s.get("error")
        if err is not None:
            error_types[str(type(err).__name__) + ":" + str(err)[:40]] += 1
        tout = s.get("tool_output")
        if tout is not None:
            has_tool_output += 1
            output_lengths.append(len(str(tout)))
        tin = s.get("tool_input")
        if tin is not None:
            has_tool_input += 1
        tok = s.get("tokens")
        if tok is not None:
            token_counts.append(tok)
        lat = s.get("latency")
        if lat is not None:
            latencies.append(lat)

print("Unique tools:", tool_counts.most_common(15))
print("Sample error types:", error_types.most_common(10))
print(f"Total steps surveyed: {sum(tool_counts.values())}")
print(f"Steps with tool_input: {has_tool_input}, with tool_output: {has_tool_output}")
if output_lengths:
    print(f"Tool output length: min={min(output_lengths)}, max={max(output_lengths)}, avg={sum(output_lengths)/len(output_lengths):.1f}")
if token_counts:
    print(f"Tokens: min={min(token_counts)}, max={max(token_counts)}, avg={sum(token_counts)/len(token_counts):.1f}")
if latencies:
    print(f"Latencies: min={min(latencies):.2f}, max={max(latencies):.2f}, avg={sum(latencies)/len(latencies):.2f}")
