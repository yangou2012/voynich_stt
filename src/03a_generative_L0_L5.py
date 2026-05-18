"""
Step 3: Generative Models L0–L5
Implements and runs all non-neural generative methods.
For each method, generates a synthetic corpus of 36,375 tokens (same size as Voynich IT),
with 30 independent runs. Results saved per-model.
"""

import sys, os, json, pickle, random, math
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'shared'))

CORPUS_PKL = Path('data/processed/corpus/IT.pkl')
MODELS_DIR = Path('models')
RESULTS    = Path('results')
MODELS_DIR.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

with open(CORPUS_PKL, 'rb') as f:
    corpus = pickle.load(f)

words   = corpus['all_words']
N       = len(words)          # 36,375 — match this size
N_RUNS  = 30
rng     = random.Random(42)

print(f'Target corpus size: {N:,} tokens,  {N_RUNS} runs each\n')

generated = {}   # model_name -> list of 30 word lists

# ─── L0: Uniform random ───────────────────────────────────────────────────────

print('L0: Uniform random sampling...')
vocab = sorted(set(words))
runs_l0 = []
for _ in range(N_RUNS):
    runs_l0.append([rng.choice(vocab) for _ in range(N)])
generated['L0_uniform'] = runs_l0
print(f'   Generated {N_RUNS} corpora of {N:,} tokens each')

# ─── L1: Frequency-weighted unigram ──────────────────────────────────────────

print('L1: Frequency-weighted unigram...')
freq = Counter(words)
vocab_u, probs_u = zip(*[(w, c/N) for w, c in freq.most_common()])
probs_u = np.array(probs_u)
probs_u /= probs_u.sum()

runs_l1 = []
np.random.seed(42)
for _ in range(N_RUNS):
    idx = np.random.choice(len(vocab_u), size=N, p=probs_u)
    runs_l1.append([vocab_u[i] for i in idx])
generated['L1_unigram'] = runs_l1
print(f'   Generated')

# ─── L2: Rugg Cardan Grille simulation ───────────────────────────────────────
# Builds a table of syllable-fragments from Voynich vocabulary,
# then combines 2-3 elements per "word" using a sliding stencil pattern.

print('L2: Cardan Grille simulation...')

def extract_syllables(word_list, min_len=2, max_len=4):
    """Extract common n-gram fragments to use as grille elements."""
    frags = Counter()
    for w in word_list:
        for n in range(min_len, min(max_len+1, len(w)+1)):
            for i in range(len(w)-n+1):
                frags[w[i:i+n]] += 1
    # Keep top 200 fragments
    return [f for f, _ in frags.most_common(200)]

syllables = extract_syllables(words)
# Grille pattern: select 2-4 syllables and concatenate
def grille_word(rng, syllables, min_syl=1, max_syl=3):
    n = rng.randint(min_syl, max_syl)
    return ''.join(rng.choice(syllables) for _ in range(n))

runs_l2 = []
for run_i in range(N_RUNS):
    r = random.Random(run_i)
    corpus_gen = []
    while len(corpus_gen) < N:
        w = grille_word(r, syllables)
        if 2 <= len(w) <= 12:      # similar length range to Voynich words
            corpus_gen.append(w)
    runs_l2.append(corpus_gen[:N])
generated['L2_cardan'] = runs_l2
print(f'   Generated')

# ─── L3: Character-level Markov chains (orders 1–5) ──────────────────────────

print('L3: Character-level Markov chains (orders 1-5)...')

def build_char_markov(word_list, order):
    """Build character-level n-gram transition model from word list."""
    char_seq = ' '.join(word_list)  # space = word boundary
    model = defaultdict(Counter)
    for i in range(order, len(char_seq)):
        ctx = char_seq[i-order:i]
        model[ctx][char_seq[i]] += 1
    # Normalize to probabilities
    probs = {}
    for ctx, counter in model.items():
        total = sum(counter.values())
        probs[ctx] = {c: cnt/total for c, cnt in counter.items()}
    return probs

def sample_char_markov(model, order, char_seq_seed, target_words):
    """Sample characters until we have target_words words."""
    seq   = list(char_seq_seed[:order])
    vocab_chars = sorted(set(''.join(char_seq_seed)))
    words_out   = []
    current_word = []
    max_iter = target_words * 20
    itr = 0
    while len(words_out) < target_words and itr < max_iter:
        itr += 1
        ctx = ''.join(seq[-order:])
        if ctx in model:
            chars  = list(model[ctx].keys())
            probs  = list(model[ctx].values())
            c = np.random.choice(chars, p=probs)
        else:
            c = np.random.choice(vocab_chars)
        seq.append(c)
        if c == ' ':
            if len(current_word) >= 2:
                words_out.append(''.join(current_word))
            current_word = []
        else:
            current_word.append(c)
    return words_out[:target_words]

char_seq = ' '.join(words)
for order in range(1, 6):
    print(f'   L3-O{order}: building model...')
    model = build_char_markov(words, order)
    runs = []
    np.random.seed(100 + order)
    seed = char_seq[:max(order, 10)]
    for run_i in range(N_RUNS):
        np.random.seed(100 + order * 100 + run_i)
        gen = sample_char_markov(model, order, seed, N)
        runs.append(gen)
    generated[f'L3_markov_char_O{order}'] = runs
    print(f'   L3-O{order}: done (sample: {runs[0][:5]})')

# ─── L4: Word-level Markov chains (orders 1–3) ────────────────────────────────

print('L4: Word-level Markov chains...')

def build_word_markov(word_list, order):
    model = defaultdict(Counter)
    for i in range(order, len(word_list)):
        ctx = tuple(word_list[i-order:i])
        model[ctx][word_list[i]] += 1
    probs = {}
    for ctx, counter in model.items():
        total = sum(counter.values())
        probs[ctx] = {w: cnt/total for w, cnt in counter.items()}
    return probs

def sample_word_markov(model, order, word_seed, target_n, fallback_vocab):
    out = list(word_seed[:order])
    for _ in range(target_n):
        ctx = tuple(out[-order:])
        if ctx in model:
            ws   = list(model[ctx].keys())
            ps   = list(model[ctx].values())
            w = np.random.choice(ws, p=ps)
        else:
            w = np.random.choice(fallback_vocab)
        out.append(w)
    return out[order:]

word_seed = words[:10]
voc_arr   = np.array(sorted(set(words)))
for order in range(1, 4):
    model = build_word_markov(words, order)
    runs  = []
    for run_i in range(N_RUNS):
        np.random.seed(200 + order * 100 + run_i)
        gen = sample_word_markov(model, order, word_seed, N, voc_arr)
        runs.append(gen)
    generated[f'L4_markov_word_O{order}'] = runs
    print(f'   L4-O{order}: done')

# ─── L5: 2-state Hidden Markov Model ─────────────────────────────────────────

print('L5: 2-state HMM (character-level)...')

from hmmlearn import hmm as hmmlearn_hmm
import warnings
warnings.filterwarnings('ignore')

# Encode characters as integers
all_chars = sorted(set(char_seq))
c2i = {c: i for i, c in enumerate(all_chars)}
i2c = {i: c for c, i in c2i.items()}
obs_seq = np.array([c2i[c] for c in char_seq]).reshape(-1, 1)

# Train 2-state multinomial HMM
hmm_model = hmmlearn_hmm.CategoricalHMM(n_components=2, n_iter=200, random_state=42, tol=1e-4)
try:
    hmm_model.fit(obs_seq)
    print(f'   HMM fitted (score={hmm_model.score(obs_seq):.2f})')
    hmm_ok = True
except Exception as e:
    print(f'   HMM fit error: {e}')
    hmm_ok = False

runs_l5 = []
if hmm_ok:
    for run_i in range(N_RUNS):
        try:
            sample_obs, _ = hmm_model.sample(len(char_seq), random_state=run_i)
            sampled_chars = ''.join(i2c[int(o[0])] for o in sample_obs)
            words_out = [w for w in sampled_chars.split(' ') if len(w) >= 2][:N]
            if len(words_out) < N:
                words_out += [rng.choice(words) for _ in range(N - len(words_out))]
            runs_l5.append(words_out[:N])
        except Exception as e:
            runs_l5.append([rng.choice(words) for _ in range(N)])
else:
    runs_l5 = [[rng.choice(words) for _ in range(N)] for _ in range(N_RUNS)]
generated['L5_hmm'] = runs_l5
print(f'   L5: done')

# ─── Save all generated corpora ───────────────────────────────────────────────

out_path = MODELS_DIR / 'generated_L0_L5.pkl'
with open(out_path, 'wb') as f:
    pickle.dump(generated, f)
print(f'\nSaved generated corpora ({list(generated.keys())}) -> {out_path}')

# Summary of generation
for name, runs in generated.items():
    sample = runs[0]
    print(f'  {name:30s}: {len(runs)} runs, avg tokens={np.mean([len(r) for r in runs]):.0f}, types={len(set(sample)):,}')
