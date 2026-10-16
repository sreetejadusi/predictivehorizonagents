#!/usr/bin/env python3
import glob
import json

files = glob.glob("results/phase4/khanal/raw/*.json")
if files:
    with open(files[0], "r") as f:
        data = json.load(f)
    s = data["steps"][0]
    print("Tokens type/content:", type(s.get("tokens")), s.get("tokens"))
    print("Latency type/content:", type(s.get("latency")), s.get("latency"))
