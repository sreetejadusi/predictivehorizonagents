import urllib.request
import re
import time
import os
import ssl

os.makedirs("results/phase4/papers", exist_ok=True)

urls = [
    ("Khanal26", "https://arxiv.org/abs/2603.29231"),
    ("Zhang26", "https://arxiv.org/abs/2605.08715"),
    ("Huang26", "https://arxiv.org/abs/2605.06455"),
    ("Lin26", "https://arxiv.org/abs/2608.05695"),
    ("Li26", "https://arxiv.org/abs/2608.29685"),
    ("Barke26", "https://arxiv.org/abs/2602.02475"),
    ("Zhuang26", "https://arxiv.org/abs/2608.14380"),
    ("Zhao26", "https://arxiv.org/abs/2607.06273"),
    ("Dubey26", "https://arxiv.org/abs/2608.02464"),
    ("Wang26", "https://arxiv.org/abs/2603.19685")
]

ctx = ssl._create_unverified_context()

for name, url in urls:
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, context=ctx) as response:
            html = response.read().decode('utf-8', errors='ignore')
            match = re.search(r'<blockquote class="abstract mathjax">\s*<span class="descriptor">Abstract:</span>(.*?)</blockquote', html, re.DOTALL)
            if match:
                text = match.group(1).strip()
                with open(f"results/phase4/papers/{name}.txt", "w") as f:
                    f.write(text)
                print(f"Saved abstract for {name}")
            else:
                print(f"No abstract found for {name}")
    except Exception as e:
        print(f"Error fetching {name}: {e}")
    time.sleep(1)
