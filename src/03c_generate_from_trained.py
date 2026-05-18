"""
Step 3c: Generate L6/L7 corpora from pre-trained models.
Loads existing lstm_char.pt and gpt2_voynich/, generates 30 runs each.
"""

import sys, pickle, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'shared'))

CORPUS_PKL = Path('data/processed/corpus/IT.pkl')
MODELS_DIR = Path('models')

with open(CORPUS_PKL, 'rb') as f:
    corpus = pickle.load(f)
words = corpus['all_words']
N = len(words)
N_RUNS = 30

# Character encoding (must match what 03b used)
char_seq = ' '.join(words)
chars = sorted(set(char_seq))
c2i   = {c: i for i, c in enumerate(chars)}
i2c   = {i: c for c, i in c2i.items()}
V     = len(chars)
print(f'Vocab: {V} chars  |  corpus: {N:,} words')

# ─── L6: Load and sample LSTM ──────────────────────────────────────────────────

SEQ_LEN     = 100
LSTM_HIDDEN = 256
LSTM_LAYERS = 2

class CharLSTM(nn.Module):
    def __init__(self, vocab_size, hidden, layers):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.lstm  = nn.LSTM(hidden, hidden, layers, batch_first=True, dropout=0.2)
        self.fc    = nn.Linear(hidden, vocab_size)
    def forward(self, x, state=None):
        x = self.embed(x)
        out, state = self.lstm(x, state)
        return self.fc(out), state

model_l6 = CharLSTM(V, LSTM_HIDDEN, LSTM_LAYERS)
model_l6.load_state_dict(torch.load(MODELS_DIR / 'lstm_char.pt', map_location='cpu'))
model_l6.eval()
print('Loaded LSTM from lstm_char.pt')

def sample_lstm(model, seed_seq, n_words, temperature=0.8):
    model.eval()
    with torch.no_grad():
        inp = torch.tensor([c2i.get(c, 0) for c in seed_seq], dtype=torch.long).unsqueeze(0)
        _, state = model(inp)
        current_word = []
        words_out = []
        while len(words_out) < n_words:
            logits, state = model(inp[:, -1:], state)
            logits = logits[0, -1] / temperature
            probs  = torch.softmax(logits, dim=-1).numpy()
            c_idx  = np.random.choice(V, p=probs)
            c = i2c[c_idx]
            inp = torch.tensor([[c_idx]], dtype=torch.long)
            if c == ' ':
                if len(current_word) >= 2:
                    words_out.append(''.join(current_word))
                current_word = []
            else:
                current_word.append(c)
    return words_out[:n_words]

L6_CKPT = MODELS_DIR / 'generated_L6_checkpoint.pkl'
if L6_CKPT.exists():
    print('Loading L6 checkpoint...')
    with open(L6_CKPT, 'rb') as f:
        runs_l6 = pickle.load(f)
    print(f'  Loaded {len(runs_l6)} L6 runs from checkpoint')
else:
    print(f'\nGenerating {N_RUNS} L6-LSTM corpora...')
    seed = char_seq[:SEQ_LEN]
    runs_l6 = []
    t0 = time.time()
    for run_i in range(N_RUNS):
        np.random.seed(300 + run_i)
        torch.manual_seed(300 + run_i)
        gen = sample_lstm(model_l6, seed, N)
        runs_l6.append(gen)
        if (run_i + 1) % 5 == 0:
            print(f'  L6 run {run_i+1}/{N_RUNS}  ({(time.time()-t0)/60:.1f}min)')
    print(f'L6 done in {(time.time()-t0)/60:.1f}min')
    with open(L6_CKPT, 'wb') as f:
        pickle.dump(runs_l6, f)
    print(f'  L6 checkpoint saved -> {L6_CKPT}')

# ─── L7: Load and sample GPT-2 ────────────────────────────────────────────────

from transformers import GPT2LMHeadModel, PreTrainedTokenizerFast

print('\nLoading GPT-2 from gpt2_voynich/...')
gpt2_tok   = PreTrainedTokenizerFast.from_pretrained(str(MODELS_DIR / 'gpt2_voynich'))
model_l7   = GPT2LMHeadModel.from_pretrained(str(MODELS_DIR / 'gpt2_voynich'))
model_l7.eval()
print(f'  GPT-2 params: {sum(p.numel() for p in model_l7.parameters())/1e6:.1f}M')

def sample_gpt2(model, tokenizer, n_words, temperature=0.8):
    # GPT-2 max position = 1024; generate in 900-token chunks
    words_out = []
    with torch.no_grad():
        while len(words_out) < n_words:
            bos = torch.tensor([[tokenizer.bos_token_id]])
            ids_gen = model.generate(
                bos, max_new_tokens=480,
                do_sample=True, temperature=temperature,
                pad_token_id=tokenizer.pad_token_id,
            )
            text = tokenizer.decode(ids_gen[0], skip_special_tokens=True)
            words_out.extend(w for w in text.split(' ') if len(w) >= 2)
    return words_out[:n_words]

print(f'\nGenerating {N_RUNS} L7-GPT2 corpora...')
runs_l7 = []
t0 = time.time()
for run_i in range(N_RUNS):
    torch.manual_seed(400 + run_i)
    gen = sample_gpt2(model_l7, gpt2_tok, N)
    runs_l7.append(gen[:N])
    if (run_i + 1) % 5 == 0:
        print(f'  L7 run {run_i+1}/{N_RUNS}  ({(time.time()-t0)/60:.1f}min)')

print(f'L7 done in {(time.time()-t0)/60:.1f}min')

# ─── Save ──────────────────────────────────────────────────────────────────────

out = {'L6_lstm': runs_l6, 'L7_gpt2': runs_l7}
out_path = MODELS_DIR / 'generated_L6_L7.pkl'
with open(out_path, 'wb') as f:
    pickle.dump(out, f)
print(f'\nSaved -> {out_path}')
for name, runs in out.items():
    print(f'  {name}: {len(runs)} runs, first-run vocab={len(set(runs[0])):,}')
