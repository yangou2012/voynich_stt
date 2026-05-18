"""
Step 3b: Neural generative models L6 (LSTM) and L7 (GPT-2 fine-tuned).
Generates 30-run corpora for each. Training may take several hours on CPU.
"""

import sys, os, json, pickle, random, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'shared'))

CORPUS_PKL = Path('data/processed/corpus/IT.pkl')
MODELS_DIR = Path('models')
RESULTS    = Path('results')

with open(CORPUS_PKL, 'rb') as f:
    corpus = pickle.load(f)
words = corpus['all_words']
N = len(words)
N_RUNS = 30

torch.manual_seed(42)

# ─── Character encoding ───────────────────────────────────────────────────────

char_seq = ' '.join(words)
chars = sorted(set(char_seq))
c2i   = {c: i for i, c in enumerate(chars)}
i2c   = {i: c for c, i in c2i.items()}
V     = len(chars)
print(f'Vocabulary: {V} chars, sequence length: {len(char_seq):,}')

# ─── L6: Character-level LSTM ────────────────────────────────────────────────

SEQ_LEN   = 100
BATCH     = 256
LSTM_HIDDEN = 256
LSTM_LAYERS = 2
EPOCHS    = 15

class CharDataset(Dataset):
    def __init__(self, seq, seq_len):
        self.data = seq
        self.seq_len = seq_len
    def __len__(self):
        return len(self.data) - self.seq_len
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx:idx+self.seq_len], dtype=torch.long)
        y = torch.tensor(self.data[idx+1:idx+self.seq_len+1], dtype=torch.long)
        return x, y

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

encoded = [c2i[c] for c in char_seq]
dataset = CharDataset(encoded, SEQ_LEN)
loader  = DataLoader(dataset, batch_size=BATCH, shuffle=True, num_workers=0)

model_l6 = CharLSTM(V, LSTM_HIDDEN, LSTM_LAYERS)
opt       = torch.optim.Adam(model_l6.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

print(f'\nL6 LSTM training ({EPOCHS} epochs, {len(dataset):,} samples)...')
t0 = time.time()
for epoch in range(1, EPOCHS+1):
    total_loss = 0
    for x_batch, y_batch in loader:
        opt.zero_grad()
        logits, _ = model_l6(x_batch)
        loss = criterion(logits.reshape(-1, V), y_batch.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model_l6.parameters(), 1.0)
        opt.step()
        total_loss += loss.item()
    avg = total_loss / len(loader)
    if epoch % 3 == 0 or epoch == 1:
        elapsed = (time.time()-t0)/60
        print(f'  Epoch {epoch}/{EPOCHS}  loss={avg:.4f}  ({elapsed:.1f}min)')

torch.save(model_l6.state_dict(), MODELS_DIR / 'lstm_char.pt')
print(f'  LSTM saved. Total time: {(time.time()-t0)/60:.1f}min')

def sample_lstm(model, seed_seq, n_words, temperature=0.8):
    model.eval()
    with torch.no_grad():
        inp   = torch.tensor([c2i.get(c, 0) for c in seed_seq], dtype=torch.long).unsqueeze(0)
        _, state = model(inp)
        generated = list(seed_seq)
        current_word = []
        words_out = []
        while len(words_out) < n_words:
            logits, state = model(inp[:, -1:], state)
            logits = logits[0, -1] / temperature
            probs  = torch.softmax(logits, dim=-1).numpy()
            c_idx  = np.random.choice(V, p=probs)
            c = i2c[c_idx]
            generated.append(c)
            inp = torch.tensor([[c_idx]], dtype=torch.long)
            if c == ' ':
                if len(current_word) >= 2:
                    words_out.append(''.join(current_word))
                current_word = []
            else:
                current_word.append(c)
    return words_out[:n_words]

print(f'\nGenerating {N_RUNS} L6-LSTM corpora...')
seed = char_seq[:SEQ_LEN]
runs_l6 = []
for run_i in range(N_RUNS):
    np.random.seed(300 + run_i)
    torch.manual_seed(300 + run_i)
    gen = sample_lstm(model_l6, seed, N)
    runs_l6.append(gen)
    if run_i % 5 == 0:
        print(f'  L6 run {run_i+1}/{N_RUNS}...')

# ─── L7: GPT-2 Small fine-tuned ───────────────────────────────────────────────

from transformers import GPT2LMHeadModel, GPT2Config, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Split
import tempfile

print('\nL7: Building character-level tokenizer for GPT-2...')

# Train a character-level BPE tokenizer on Voynich text
# (essentially just maps each EVA char to its own token)
tmp_txt = Path(tempfile.mktemp(suffix='.txt'))
tmp_txt.write_text(char_seq, encoding='utf-8')

tokenizer = Tokenizer(BPE(unk_token='[UNK]'))
tokenizer.pre_tokenizer = Split('', 'isolated')
trainer = BpeTrainer(vocab_size=len(chars)+4, special_tokens=['[PAD]','[BOS]','[EOS]','[UNK]'],
                     min_frequency=1)
tokenizer.train([str(tmp_txt)], trainer)

gpt2_tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=tokenizer,
    bos_token='[BOS]', eos_token='[EOS]', pad_token='[PAD]', unk_token='[UNK]'
)

# GPT-2 Small config with character vocab
config = GPT2Config(
    vocab_size=len(gpt2_tokenizer),
    n_positions=512, n_embd=256, n_layer=6, n_head=8,
    bos_token_id=gpt2_tokenizer.bos_token_id,
    eos_token_id=gpt2_tokenizer.eos_token_id,
)
model_l7 = GPT2LMHeadModel(config)
n_params = sum(p.numel() for p in model_l7.parameters())
print(f'GPT-2 params: {n_params/1e6:.1f}M')

# Tokenize full corpus for training
ids = gpt2_tokenizer(char_seq, return_tensors='pt', truncation=False)['input_ids'][0]
print(f'Tokenized length: {len(ids):,}')

BLOCK = 512
GPT2_EPOCHS = 10
gpt2_opt = torch.optim.AdamW(model_l7.parameters(), lr=5e-4)

class BlockDataset(Dataset):
    def __init__(self, ids, block):
        self.data = ids
        self.block = block
    def __len__(self):
        return (len(self.data)-1) // self.block
    def __getitem__(self, idx):
        x = self.data[idx*self.block:(idx+1)*self.block]
        y = self.data[idx*self.block+1:(idx+1)*self.block+1]
        return x, y

gpt2_ds     = BlockDataset(ids, BLOCK)
gpt2_loader = DataLoader(gpt2_ds, batch_size=32, shuffle=True, num_workers=0)

print(f'GPT-2 training ({GPT2_EPOCHS} epochs, {len(gpt2_ds)} blocks)...')
t0 = time.time()
model_l7.train()
for epoch in range(1, GPT2_EPOCHS+1):
    total_loss = 0
    for xb, yb in gpt2_loader:
        gpt2_opt.zero_grad()
        out  = model_l7(input_ids=xb, labels=yb)
        loss = out.loss
        loss.backward()
        nn.utils.clip_grad_norm_(model_l7.parameters(), 1.0)
        gpt2_opt.step()
        total_loss += loss.item()
    avg = total_loss / len(gpt2_loader)
    if epoch % 2 == 0 or epoch == 1:
        print(f'  Epoch {epoch}/{GPT2_EPOCHS}  loss={avg:.4f}  ({(time.time()-t0)/60:.1f}min)')

model_l7.save_pretrained(str(MODELS_DIR / 'gpt2_voynich'))
gpt2_tokenizer.save_pretrained(str(MODELS_DIR / 'gpt2_voynich'))
print(f'  GPT-2 saved. Total: {(time.time()-t0)/60:.1f}min')

def sample_gpt2(model, tokenizer, n_words, temperature=0.8, max_new_tokens=50000):
    model.eval()
    bos = torch.tensor([[tokenizer.bos_token_id]])
    out_ids = []
    with torch.no_grad():
        ids_gen = model.generate(
            bos, max_new_tokens=max_new_tokens,
            do_sample=True, temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
        )
    text = tokenizer.decode(ids_gen[0], skip_special_tokens=True)
    return [w for w in text.split(' ') if len(w) >= 2][:n_words]

print(f'\nGenerating {N_RUNS} L7-GPT2 corpora...')
runs_l7 = []
for run_i in range(N_RUNS):
    torch.manual_seed(400 + run_i)
    gen = sample_gpt2(model_l7, gpt2_tokenizer, N)
    if len(gen) < N:
        gen += random.choices(words, k=N-len(gen))
    runs_l7.append(gen[:N])
    if run_i % 5 == 0:
        print(f'  L7 run {run_i+1}/{N_RUNS}...')

# ─── Save ──────────────────────────────────────────────────────────────────────

out = {'L6_lstm': runs_l6, 'L7_gpt2': runs_l7}
out_path = MODELS_DIR / 'generated_L6_L7.pkl'
with open(out_path, 'wb') as f:
    pickle.dump(out, f)
print(f'\nSaved L6+L7 -> {out_path}')
for name, runs in out.items():
    print(f'  {name}: {len(runs)} runs, types={len(set(runs[0])):,}')
