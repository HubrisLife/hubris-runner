#!/usr/bin/env python3
"""Correction buffer for the self-learn 'sleep' cycle."""
import json, time, argparse, os
BUF = os.environ.get("HUBRIS_CORR", "/workspace/corrections.jsonl")
def add(prompt, model, corrected, source="human", tags=None):
    rec = {"ts": time.time(), "source": source, "prompt": prompt, "model": model, "corrected": corrected, "tags": tags or []}
    with open(BUF, "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
    return rec
def export(out="/workspace/corrections_msgs.jsonl"):
    n = 0
    if not os.path.exists(BUF):
        print("no buffer yet:", BUF); open(out, "w").close(); return 0
    with open(BUF, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as o:
        for line in f:
            line = line.strip()
            if not line: continue
            r = json.loads(line)
            msgs = [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["corrected"]}]
            o.write(json.dumps({"messages": msgs}) + "\n"); n += 1
    print("exported", n, "->", out); return n
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["add", "export"]); ap.add_argument("--out", default="/workspace/corrections_msgs.jsonl")
    ap.add_argument("--prompt"); ap.add_argument("--model"); ap.add_argument("--corrected"); ap.add_argument("--tags", default="")
    a = ap.parse_args()
    if a.cmd == "add": add(a.prompt, a.model, a.corrected, tags=a.tags.split(",") if a.tags else []); print("added")
    else: export(a.out)
