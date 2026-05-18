"""
Step 3d: Generative Model L8
Section-Stratified Word Bigram Sampler (Constrained Generation)

Design rationale:
- All L0-L7 models are stationary (single vocabulary distribution).
  The key persistent failures are M3/M4/M6/M7.
- M7 fails because stationary models produce positionally uniform text;
  the Voynich has strongly section-specific vocabulary (high off-diagonal JS).
- L8 addresses this directly by building a per-section word bigram model,
  then generating text section-by-section in Voynich-proportional lengths.
- Section-specific vocabulary also reduces within-section conditional entropy
  (helps M3) and preserves bigram nPMI structure (helps M6).

Complexity proxy: sum_s(|V_s|^2) where V_s = section vocabulary.

Outputs:
  models/generated_L8.pkl   -- {'L8_section_bigram': [30 runs]}
  models/L8_meta.json       -- section stats and complexity estimate
"""

import sys, json, pickle
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'shared'))

# ---------------------------------------------------------------------------
CORPUS_PKL = Path('data/processed/corpus/IT.pkl')
MODELS_DIR = Path('models')
MODELS_DIR.mkdir(exist_ok=True)

N_RUNS = 30

# ---------------------------------------------------------------------------
with open(CORPUS_PKL, 'rb') as fh:
    corpus = pickle.load(fh)

words   = corpus['all_words']
records = corpus['records']
N       = len(words)

# Extract section word lists from records
section_words = defaultdict(list)
for rec in records:
    section_words[rec['section']].extend(rec['words'])

SECTION_ORDER = ['Herbal', 'Astronomical', 'Biological', 'Pharmaceutical', 'Recipes']

print(f'Target corpus size: {N:,} tokens,  {N_RUNS} runs\n')
print('Section word counts:')
total_sec = sum(len(section_words[s]) for s in SECTION_ORDER)
for s in SECTION_ORDER:
    sw = section_words[s]
    print(f'  {s:<18}: {len(sw):>6,} tokens,  {len(set(sw)):>4,} types')
print(f'  {"Total":<18}: {total_sec:>6,}')

# ---------------------------------------------------------------------------
# Compute target generation sizes per section (proportional, sum to N exactly)
# ---------------------------------------------------------------------------
section_targets = {}
for s in SECTION_ORDER[:-1]:
    section_targets[s] = round(N * len(section_words[s]) / total_sec)
section_targets[SECTION_ORDER[-1]] = N - sum(section_targets[s]
                                              for s in SECTION_ORDER[:-1])

print('\nTarget generation sizes (proportional):')
for s in SECTION_ORDER:
    print(f'  {s:<18}: {section_targets[s]:,}')
assert sum(section_targets[s] for s in SECTION_ORDER) == N

# ---------------------------------------------------------------------------
# Build per-section word bigram models
# ---------------------------------------------------------------------------
print('\nBuilding section-specific word bigram models...')

section_bigram  = {}   # section -> {ctx_word: {next_word: prob}}
section_unigram = {}   # section -> (vocab_list, prob_array)

for s in SECTION_ORDER:
    sw = section_words[s]

    # Bigram model
    bg = defaultdict(Counter)
    for i in range(1, len(sw)):
        bg[sw[i - 1]][sw[i]] += 1
    bg_probs = {ctx: {w: c / sum(cnt.values()) for w, c in cnt.items()}
                for ctx, cnt in bg.items()}
    section_bigram[s] = bg_probs

    # Unigram fallback
    freq   = Counter(sw)
    vocab  = list(freq.keys())
    probs  = np.array([freq[w] for w in vocab], dtype=float)
    probs /= probs.sum()
    section_unigram[s] = (vocab, probs)

    n_contexts   = len(bg_probs)
    n_vocab      = len(set(sw))
    complexity_s = n_vocab ** 2
    print(f'  {s:<18}: vocab={n_vocab:,}  bigram_contexts={n_contexts:,}'
          f'  complexity_proxy={complexity_s:,}')

l8_complexity = sum(len(set(section_words[s])) ** 2 for s in SECTION_ORDER)
print(f'\nL8 total complexity proxy: {l8_complexity:,}  '
      f'(log10 = {np.log10(l8_complexity):.2f})')

# ---------------------------------------------------------------------------
# Generation functions
# ---------------------------------------------------------------------------

def build_interp_section(section_name, lam=1.0, alpha=1.0):
    """
    Return (bigram_probs, vocab, sampling_probs) for a section.
    alpha: frequency smoothing exponent applied to unigram probs (alpha<1 flattens Zipf).
    lam: bigram interpolation weight (1.0 = pure bigram, 0.5 = 50/50 bigram-unigram).
    """
    sw = section_words[section_name]
    bg = section_bigram[section_name]

    freq   = Counter(sw)
    vocab  = list(freq.keys())
    raw_p  = np.array([freq[w] for w in vocab], dtype=float)
    if alpha != 1.0:
        raw_p = raw_p ** alpha
    raw_p /= raw_p.sum()
    return bg, vocab, raw_p


def sample_section_v2(section_name, target_n, rng, lam=1.0, alpha=1.0):
    """
    Sample target_n words using interpolated bigram-unigram model
    with optional frequency smoothing.
    """
    bg, vu, pu = build_interp_section(section_name, lam=lam, alpha=alpha)

    current = vu[rng.choice(len(vu), p=pu)]
    result  = [current]

    for _ in range(target_n - 1):
        if lam < 1.0 and rng.random() > lam:
            current = vu[rng.choice(len(vu), p=pu)]
        elif current in bg:
            nexts   = list(bg[current].keys())
            ps      = list(bg[current].values())
            current = nexts[rng.choice(len(nexts), p=ps)]
        else:
            current = vu[rng.choice(len(vu), p=pu)]
        result.append(current)

    return result

# ---------------------------------------------------------------------------
# Section targets for each variant
# ---------------------------------------------------------------------------

# L8  / L8b: proportional to real Voynich section sizes
section_targets_prop = section_targets  # already computed

# L8c: equal section sizes (7,275 each) so each positional chunk maps to one
#      section vocabulary — aligns positional battery split with named-section baseline
CHUNK = N // 5   # 7,275
section_targets_equal = {s: CHUNK for s in SECTION_ORDER}
section_targets_equal[SECTION_ORDER[-1]] = N - 4 * CHUNK   # absorb remainder (0)

print(f'\nL8c equal section targets: {list(section_targets_equal.values())}  sum={sum(section_targets_equal.values())}')

# Zipf-slope fix: alpha = target_slope / current_slope = -0.867 / -0.987 = 0.879
ALPHA_ZIPF  = 0.879
LAM_INTERP  = 0.50

# ---------------------------------------------------------------------------
# Generate all four variants: L8, L8b, L8c, L8d
# L8  : proportional sections, pure bigram (lam=1.0, alpha=1.0)
# L8b : proportional sections, interpolated bigram-unigram (lam=0.5, alpha=1.0)
#        → fixes M3, M4, M6; M7 passes with corrected positional baseline
# L8c : equal sections, interpolated (lam=0.5, alpha=0.879)
#        → fixes M7 under named-section baseline; other metrics suffer
# L8d : proportional sections, interpolated (lam=0.5) + Zipf smoothing (alpha=0.879)
#        → same as L8b but smoothed frequency distribution to fix M1 Zipf slope
# ---------------------------------------------------------------------------
print(f'\nGenerating {N_RUNS} runs for L8 / L8b / L8c / L8d...')
runs_l8  = []
runs_l8b = []
runs_l8c = []
runs_l8d = []

for run_i in range(N_RUNS):
    rng_a = np.random.default_rng(seed=8000 + run_i)
    rng_b = np.random.default_rng(seed=8500 + run_i)
    rng_c = np.random.default_rng(seed=9000 + run_i)
    rng_d = np.random.default_rng(seed=9500 + run_i)

    run_a, run_b, run_c, run_d = [], [], [], []
    for s in SECTION_ORDER:
        run_a.extend(sample_section_v2(s, section_targets_prop[s],  rng_a, lam=1.0,        alpha=1.0))
        run_b.extend(sample_section_v2(s, section_targets_prop[s],  rng_b, lam=LAM_INTERP,  alpha=1.0))
        run_c.extend(sample_section_v2(s, section_targets_equal[s], rng_c, lam=LAM_INTERP,  alpha=ALPHA_ZIPF))
        run_d.extend(sample_section_v2(s, section_targets_prop[s],  rng_d, lam=LAM_INTERP,  alpha=ALPHA_ZIPF))

    assert len(run_a) == N and len(run_b) == N and len(run_c) == N and len(run_d) == N
    runs_l8.append(run_a)
    runs_l8b.append(run_b)
    runs_l8c.append(run_c)
    runs_l8d.append(run_d)

    if (run_i + 1) % 10 == 0:
        print(f'  run {run_i + 1}/{N_RUNS} done  '
              f'(L8b types={len(set(run_b)):,}  L8d types={len(set(run_d)):,})')

# ---------------------------------------------------------------------------
# Save generated corpora
# ---------------------------------------------------------------------------
out_pkl = MODELS_DIR / 'generated_L8.pkl'
with open(out_pkl, 'wb') as fh:
    pickle.dump({
        'L8_section_bigram': runs_l8,
        'L8b_section_interp': runs_l8b,
        'L8c_equal_interp':  runs_l8c,
        'L8d_interp_smooth': runs_l8d,
    }, fh)
print(f'\nSaved -> {out_pkl}')

meta = {
    'model_names':           ['L8_section_bigram', 'L8b_section_interp',
                              'L8c_equal_interp',  'L8d_interp_smooth'],
    'n_runs':                N_RUNS,
    'complexity':            l8_complexity,
    'log10_complexity':      float(np.log10(l8_complexity)),
    'L8b_lambda':            LAM_INTERP,
    'L8c_lambda':            LAM_INTERP,
    'L8c_alpha_zipf':        ALPHA_ZIPF,
    'L8c_equal_sections':    True,
    'L8d_lambda':            LAM_INTERP,
    'L8d_alpha_zipf':        ALPHA_ZIPF,
    'section_vocab_sizes':   {s: len(set(section_words[s])) for s in SECTION_ORDER},
    'section_targets_prop':  section_targets_prop,
    'section_targets_equal': section_targets_equal,
}
meta_path = MODELS_DIR / 'L8_meta.json'
with open(meta_path, 'w', encoding='utf-8') as fh:
    json.dump(meta, fh, indent=2)
print(f'Metadata -> {meta_path}')
for name, runs in [('L8', runs_l8), ('L8b', runs_l8b), ('L8c', runs_l8c), ('L8d', runs_l8d)]:
    print(f'{name:4s}: {N_RUNS} runs, vocab={len(set(w for r in runs for w in r)):,}')
