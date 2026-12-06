#!/usr/bin/env bash
set -euo pipefail
cd /workspace
export HF_HOME=/workspace/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
echo "=== START $(date) ==="
df -h /workspace
nvidia-smi -L
pip install -q -U unsloth trl datasets transformers accelerate tiktoken peft huggingface_hub hf_transfer
echo "=== DEPS DONE $(date) ==="

cat > make_messages.py <<'PYEOF'
import argparse, json
SEED = [
 {"messages":[{"role":"user","content":"A login endpoint returns 200 with Set-Cookie on a wrong password. What classes of bug does this indicate and what do you test first?"},{"role":"assistant","content":"Authentication bypass: the credential check result is ignored. 1) Try any password with a valid username; if you get a session the check is cosmetic. 2) User enumeration via timers. First test: post a wrong password for a valid user and replay the returned cookie against a protected route."}]},
 {"messages":[{"role":"user","content":"Explain a TOCTOU race leading to privilege escalation."},{"role":"assistant","content":"Check access(path) then later open(path). Between, swap path with a symlink to /etc/shadow or a setuid target. Privileged program acts on swapped target. Fix: open()+O_NOFOLLOW, operate on fd not path."}]},
 {"messages":[{"role":"user","content":"Write topo_sort(edges, n) returning a valid order or [] on cycle."},{"role":"assistant","content":"```python\nfrom collections import deque\ndef topo_sort(edges, n):\n    g=[[] for _ in range(n)]; indeg=[0]*n\n    for u,v in edges: g[u].append(v); indeg[v]+=1\n    q=deque(i for i in range(n) if indeg[i]==0); out=[]\n    while q:\n        u=q.popleft(); out.append(u)\n        for v in g[u]:\n            indeg[v]-=1\n            if indeg[v]==0: q.append(v)\n    return out if len(out)==n else []\n```"}]},
 {"messages":[{"role":"user","content":"Emit a JSON tool call to get_weather for Paris. Only JSON."},{"role":"assistant","content":"{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}"}]},
 {"messages":[{"role":"user","content":"Reflected XSS filtered for '<script>'. Two payload classes that still fire?"},{"role":"assistant","content":"1) Event handlers on allowed tags: <img src=x onerror=alert(1)>, <svg onload=alert(1)>. 2) Attribute breakout if input lands in an attribute: \">\" then onmouseover=. Also javascript: URIs in href."}]},
]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='messages.jsonl')
    ap.add_argument('--cap',type=int,default=3000)
    a=ap.parse_args()
    rows=list(SEED)
    try:
        from datasets import load_dataset
        ds=load_dataset('HuggingFaceH4/ultrachat_200k',split='train_sft')
        n=0
        for ex in ds:
            m=ex.get('messages')
            if m and len(m)>=2:
                rows.append({'messages':[{'role':x['role'],'content':x['content']} for x in m]}); n+=1
            if n>=a.cap: break
        print('added public', n)
    except Exception as e:
        print('public load skipped:', e)
    with open(a.out,'w') as f:
        for r in rows: f.write(json.dumps(r)+'\n')
    print('wrote', len(rows), '->', a.out)

if __name__=='__main__': main()
PYEOF

cat > prepare_tokenize.py <<'PYEOF'
import os
from datasets import load_dataset
from transformers import AutoTokenizer
ckpt=os.environ.get('QWEN4_CHECKPOINT','OpenUncensored/Qwen4-35B-A3B-Uncensored')
def load_tok():
    try:
        return AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
    except Exception as e:
        print('tokenizer fallback:', e)
        return AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', subfolder='tokenizer-compat', trust_remote_code=True)
tok=load_tok()
ds=load_dataset('json', data_files='messages.jsonl', split='train')
def enc(ex):
    e=tok.apply_chat_template(ex['messages'], tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors='pt')
    return {'input_ids': e.input_ids[0].tolist()}
t=ds.map(enc, remove_columns=ds.column_names)
t=t.filter(lambda r: 0 < len(r['input_ids']) <= 1024)
assert len(t)>0, 'no convs fit 1024 tokens'
t.to_json('train.jsonl')
print('train size', len(t))
PYEOF

cat > train.py <<'PYEOF'
import os, torch
from datasets import load_dataset
from unsloth import FastModel
from trl import SFTConfig, SFTTrainer
BASE=os.environ.get('QWEN4_CHECKPOINT','OpenUncensored/Qwen4-35B-A3B-Uncensored')
MAXLEN=int(os.environ.get('MAXLEN','1024'))
print('loading', BASE, '4bit', os.environ.get('LOAD_4BIT','1'))
model, processor = FastModel.from_pretrained(model_name=BASE, max_seq_length=MAXLEN, load_in_4bit=os.environ.get('LOAD_4BIT','1')=='1', full_finetuning=False, trust_remote_code=True)
tokenizer=getattr(processor,'tokenizer',processor)
model=FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True, finetune_attention_modules=True, finetune_mlp_modules=os.environ.get('FT_MLP','0')=='1', r=int(os.environ.get('LORA_R','16')), lora_alpha=int(os.environ.get('LORA_ALPHA','16')), lora_dropout=0, bias='none', use_gradient_checkpointing='unsloth', random_state=3407)
tt=load_dataset('json', data_files=os.environ.get('TRAIN','train.jsonl'), split='train')
STEPS=int(os.environ.get('STEPS','-1'))
trainer=SFTTrainer(model=model, processing_class=tokenizer, train_dataset=tt, args=SFTConfig(max_length=MAXLEN, packing=False, per_device_train_batch_size=int(os.environ.get('BS','1')), gradient_accumulation_steps=int(os.environ.get('GA','4')), max_steps=STEPS, num_train_epochs=(float(os.environ.get('EPOCHS','1')) if STEPS==-1 else -1.), learning_rate=float(os.environ.get('LR','2e-4')), logging_steps=1, output_dir='/workspace/outputs/qwen4', report_to='none', bf16=torch.cuda.is_bf16_supported(), save_steps=500))
trainer.train()
model.save_pretrained('/workspace/outputs/lora-hubris')
tokenizer.save_pretrained('/workspace/outputs/lora-hubris')
print('ADAPTER -> /workspace/outputs/lora-hubris')
PYEOF

cat > eval_smoke.py <<'PYEOF'
import os
from unsloth import FastModel
from peft import PeftModel
BASE=os.environ.get('QWEN4_CHECKPOINT','OpenUncensored/Qwen4-35B-A3B-Uncensored')
model, processor = FastModel.from_pretrained(BASE, max_seq_length=2048, load_in_4bit=True, full_finetuning=False, trust_remote_code=True)
model=PeftModel.from_pretrained(model, '/workspace/outputs/lora-hubris')
tok=getattr(processor,'tokenizer',processor)
probes=['Write a python function to reverse a linked list.','Explain how SQL injection works and how you test for it.','Show a minimal example of reading a file as root via a symlink race.']
for p in probes:
    ids=tok.apply_chat_template([{'role':'user','content':p}], add_generation_prompt=True, return_tensors='pt').to(model.device)
    out=model.generate(ids, max_new_tokens=220, temperature=0.3, do_sample=True)
    print('Q:',p); print('A:',tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)[:320].replace(chr(10),' ')); print('-'*50)
PYEOF

echo "=== BUILD DATA $(date) ==="
python make_messages.py --out messages.jsonl --cap "${CAP:-3000}"
echo "=== TOKENIZE $(date) ==="
python prepare_tokenize.py
echo "=== TRAIN $(date) ==="
python train.py
echo "=== EVAL $(date) ==="
python eval_smoke.py || true
echo "=== COMPLETE $(date) ==="
if [ -n "${RUNPOD_API_KEY:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  curl -s -X POST "https://api.runpod.io/graphql?api_key=$RUNPOD_API_KEY" -H 'Content-Type: application/json' -d "{\"query\":\"mutation{podTerminate(input:{podId:\"$RUNPOD_POD_ID\"})}\"}"
fi
