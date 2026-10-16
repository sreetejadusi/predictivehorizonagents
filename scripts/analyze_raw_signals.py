#!/usr/bin/env python3
"""
Inspect and quantify candidate trajectory signals from raw traces.
"""

import glob
import json
import math
from collections import Counter, defaultdict

def compute_entropy(window):
    if not window: return 0.0
    c = Counter(window)
    n = len(window)
    return -sum((cnt/n) * math.log(cnt/n) for cnt in c.values() if cnt > 0)

def analyze_raw_signals(files):
    trajectories = 0
    total_steps = 0
    
    # Feature accumulators
    cum_errors_all = []
    consec_errors_all = []
    rep_streaks_all = []
    tool_entropies_all = []
    tool_output_lens_all = []
    input_tokens_all = []
    model_latencies_all = []
    unique_tools_all = []
    cyclic_rep_all = []
    
    for fpath in files:
        with open(fpath, "r") as f:
            data = json.load(f)
        trajectories += 1
        steps = data.get("steps", [])
        
        cum_err = 0
        consec_err = 0
        actions = []
        tools = []
        unique_tools = set()
        
        for idx, s in enumerate(steps, start=1):
            total_steps += 1
            # 1. Error signals
            err = s.get("error")
            has_err = 1 if err is not None else 0
            if has_err:
                cum_err += 1
                consec_err += 1
            else:
                consec_err = 0
            cum_errors_all.append(cum_err)
            consec_errors_all.append(consec_err)
            
            # 2. Action repetition
            act = s.get("agent_action", {})
            act_str = json.dumps(act, sort_keys=True)
            streak = 0
            for past_act in reversed(actions):
                if past_act == act_str:
                    streak += 1
                else:
                    break
            actions.append(act_str)
            rep_streaks_all.append(streak)
            
            # Cyclic repetition (period 2: A B A B)
            is_cycle2 = 0
            if len(actions) >= 4 and actions[-1] == actions[-3] and actions[-2] == actions[-4] and actions[-1] != actions[-2]:
                is_cycle2 = 1
            cyclic_rep_all.append(is_cycle2)
            
            # 3. Tool entropy & diversity
            tname = s.get("tool_name", "none")
            tools.append(tname)
            unique_tools.add(tname)
            unique_tools_all.append(len(unique_tools))
            tool_entropies_all.append(compute_entropy(tools[-5:]))
            
            # 4. Tool output length
            tout = s.get("tool_output")
            tout_len = len(str(tout)) if tout is not None else 0
            tool_output_lens_all.append(tout_len)
            
            # 5. Tokens & Latency
            tok = s.get("tokens", {})
            if isinstance(tok, dict):
                input_tokens_all.append(tok.get("input", 0))
            lat = s.get("latency", {})
            if isinstance(lat, dict):
                model_latencies_all.append(lat.get("model", 0.0))

    print(f"Total Trajectories: {trajectories}, Total Steps: {total_steps}")
    print(f"cum_errors: max={max(cum_errors_all)}, mean={sum(cum_errors_all)/len(cum_errors_all):.2f}")
    print(f"consec_errors: max={max(consec_errors_all)}, mean={sum(consec_errors_all)/len(consec_errors_all):.2f}")
    print(f"rep_streaks: max={max(rep_streaks_all)}, mean={sum(rep_streaks_all)/len(rep_streaks_all):.2f}")
    print(f"cyclic_rep_2 occurrences: {sum(cyclic_rep_all)} ({sum(cyclic_rep_all)/len(cyclic_rep_all)*100:.2f}%)")
    print(f"tool_entropy (nats): max={max(tool_entropies_all):.2f}, mean={sum(tool_entropies_all)/len(tool_entropies_all):.2f}")
    print(f"unique_tools count: max={max(unique_tools_all)}, mean={sum(unique_tools_all)/len(unique_tools_all):.2f}")
    print(f"tool_output length: max={max(tool_output_lens_all)}, mean={sum(tool_output_lens_all)/len(tool_output_lens_all):.1f}")
    print(f"input_tokens: min={min(input_tokens_all)}, max={max(input_tokens_all)}, mean={sum(input_tokens_all)/len(input_tokens_all):.1f}")
    print(f"model_latency (s): min={min(model_latencies_all):.2f}, max={max(model_latencies_all):.2f}, mean={sum(model_latencies_all)/len(model_latencies_all):.2f}")

if __name__ == "__main__":
    files = glob.glob("results/phase4/khanal/raw/*.json")
    analyze_raw_signals(files)
