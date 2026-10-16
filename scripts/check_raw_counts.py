#!/usr/bin/env python3
import glob

p4_files = glob.glob("results/phase4/khanal/raw/*.json")
p3_files = glob.glob("results/baseline/raw/*.json")
print(f"Phase 4 raw files: {len(p4_files)}")
print(f"Phase 3 raw files: {len(p3_files)}")
