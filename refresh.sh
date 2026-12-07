#!/usr/bin/env bash
set -euo pipefail
cd /workspace
export HF_HOME=/workspace/hf
echo "[refresh] 1/4 export corrections"
python corrections.py export --out corrections_msgs.jsonl
echo "[refresh] 2/4 build refresh dataset"
cat messages_cyber.jsonl corrections_msgs.jsonl > refresh_msgs.jsonl
python - <<'PY'
import os
from datasets import load_dataset
from transformers import AutoTokenizer
M = os.environ.get("QWEN4_CHECKPOINT", "OpenUncensored/Qwen4-35B-A3B-Uncensored")
MAXLEN = int(os.environ.get("MAXLEN", "3072"))
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
ds = load_dataset("json", data_files="refresh_msgs.jsonl", split="train")
def enc(ex):
    e = tok.apply_chat_template(ex["messages"], tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt")
    return {"input_ids": e.input_ids[0].tolist()}
t = ds.map(enc, remove_columns=ds.column_names).filter(lambda r: 0 < len(r["input_ids"]) <= MAXLEN)
t.to_json("refresh_train.jsonl"); print("refresh examples", len(t))
PY
echo "[refresh] 3/4 train refresher"
TRAIN=refresh_train.jsonl MAXLEN="${MAXLEN:-3072}" STEPS="${STEPS:-300}" LR=1e-4 python train.py
echo "[refresh] 4/4 eval gate"
if [ -f eval_baseline.json ]; then
  python eval_gate.py --adapter /workspace/outputs/lora-hubris --baseline eval_baseline.json || { echo "[refresh] GATE FAILED"; exit 1; }
else
  python eval_gate.py --adapter /workspace/outputs/lora-hubris --save /workspace/eval_baseline.json
fi
echo "[refresh] PROMOTED"
