"""Native float reference for the `llm-vs-reference` example, with Hugging Face transformers.

Usage: python llm_vs_reference.py MODEL_DIR PROMPT N OUT_PREFIX

MODEL_DIR holds the model as deep-prove reads it (`model.safetensors`, `tokenizer.json`,
`config.json`). Writes OUT_PREFIX.json (prompt, prompt ids, generated ids, vocabulary size) and
OUT_PREFIX.logprobs.f32: the float32 log-softmax of the next-token distribution at each of the N
positions predicting the generated tokens, row-major [N, vocab].

Generation is plain greedy argmax, one token at a time with the KV cache, never stopping at EOS
(as `llm-vs-reference`), so it always produces N tokens. Requires `torch` and `transformers`.
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

model_dir, prompt, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
# The tokenizer.json alone, as deep-prove reads it, so both see the same prompt ids.
tok = PreTrainedTokenizerFast(tokenizer_file=f'{model_dir}/tokenizer.json')
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()

prompt_ids = tok(prompt).input_ids
generated = []
with torch.no_grad():
    step = model(torch.tensor([prompt_ids]), use_cache=True)
    for _ in range(n):
        next_id = int(step.logits[0, -1].argmax())
        generated.append(next_id)
        step = model(torch.tensor([[next_id]]), past_key_values=step.past_key_values,
                     use_cache=True)
    logits = model(torch.tensor([prompt_ids + generated])).logits[0]
logprobs = torch.log_softmax(logits[len(prompt_ids) - 1:len(prompt_ids) - 1 + n], dim=-1)
# The full forward pass should pick the greedy tokens again: a sanity check of the reference.
mismatch = sum(a != b for a, b in zip(logprobs.argmax(-1).tolist(), generated))

logprobs.numpy().astype('float32').tofile(f'{out}.logprobs.f32')
with open(f'{out}.json', 'w') as f:
    json.dump({'prompt': prompt, 'prompt_ids': prompt_ids, 'generated_ids': generated,
               'vocab': logprobs.shape[1]}, f)
print(f'{model_dir}: prompt {len(prompt_ids)} tokens, generated {n}; '
      f'full-pass argmax differs from greedy at {mismatch} positions')
print('text:', repr(tok.decode(prompt_ids + generated, skip_special_tokens=True)))
