"""
Step 2: Baseline Statistics (STT Protocol)
Computes all 8 STT metrics on the Voynich corpus (IT version = primary).
Results saved to results/baseline_stats.json
"""

import sys, os, json, pickle, math
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from scipy import stats
from scipy.spatial.distance import jensenshannon

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'shared'))

CORPUS_PKL = Path('data/processed/corpus/IT.pkl')
RESULTS    = Path('results')
RESULTS.mkdir(exist_ok=True)

# ─── load corpus ────────────────────────────────────────────────────────────

with open(CORPUS_PKL, 'rb') as f:
    corpus = pickle.load(f)

words     = corpus['all_words']
sec_words = corpus['section_words']
cur_a     = corpus['currier_a']
cur_b     = corpus['currier_b']

# Character sequence (concatenate words with space as separator)
chars = list(' '.join(words))

print(f'Tokens: {len(words):,}  |  Types: {len(set(words)):,}  |  Chars: {len(chars):,}')

results = {}

# ─── M1: Zipf's Law ─────────────────────────────────────────────────────────

def zipf_fit(word_list):
    freq = Counter(word_list)
    sorted_freq = sorted(freq.values(), reverse=True)
    ranks = np.arange(1, len(sorted_freq)+1)
    log_r = np.log(ranks)
    log_f = np.log(sorted_freq)
    slope, intercept, r, p, se = stats.linregress(log_r, log_f)
    return {'slope': slope, 'intercept': intercept, 'r_squared': r**2, 'p': p}

m1 = zipf_fit(words)
print(f'\nM1 Zipf: slope={m1["slope"]:.4f}  R2={m1["r_squared"]:.4f}')
results['M1_zipf'] = m1

# ─── M2: Character-level conditional entropy ─────────────────────────────────

def conditional_entropy(seq, order=1):
    """H(x_n | x_{n-1}, ..., x_{n-order})"""
    context_counts = defaultdict(Counter)
    for i in range(order, len(seq)):
        ctx = tuple(seq[i-order:i])
        context_counts[ctx][seq[i]] += 1
    H = 0.0
    total = 0
    for ctx, counter in context_counts.items():
        n = sum(counter.values())
        total += n
        h_ctx = -sum((c/n)*math.log2(c/n) for c in counter.values())
        H += n * h_ctx
    return H / total if total > 0 else 0.0

m2_1 = conditional_entropy(chars, order=1)
m2_2 = conditional_entropy(chars, order=2)
print(f'M2 Char entropy: H1={m2_1:.4f} bits  H2={m2_2:.4f} bits')
results['M2_char_entropy'] = {'H1': m2_1, 'H2': m2_2}

# ─── M3: Word-level conditional entropy ──────────────────────────────────────

m3 = conditional_entropy(words, order=1)
print(f'M3 Word entropy: H1={m3:.4f} bits')
results['M3_word_entropy'] = {'H1': m3}

# ─── M4: Standardized TTR ────────────────────────────────────────────────────

def sttr(word_list, window=1000):
    if len(word_list) < window:
        return len(set(word_list)) / len(word_list) if word_list else 0
    ttrs = []
    for i in range(0, len(word_list)-window, window//2):
        chunk = word_list[i:i+window]
        ttrs.append(len(set(chunk)) / window)
    return float(np.mean(ttrs)), float(np.std(ttrs))

sttr_mean, sttr_std = sttr(words)
print(f'M4 STTR: mean={sttr_mean:.4f}  std={sttr_std:.4f}')
results['M4_sttr'] = {'mean': sttr_mean, 'std': sttr_std}

# ─── M5: Word length distribution ────────────────────────────────────────────

def word_length_dist(word_list, max_len=20):
    lengths = [len(w) for w in word_list]
    dist = Counter(lengths)
    total = len(lengths)
    probs = {k: v/total for k, v in dist.items()}
    mean_len = np.mean(lengths)
    return {
        'distribution': {str(k): v for k, v in sorted(dist.items())},
        'probabilities': {str(k): v for k, v in sorted(probs.items())},
        'mean': float(mean_len),
        'std': float(np.std(lengths)),
    }

m5 = word_length_dist(words)
print(f'M5 Word length: mean={m5["mean"]:.3f}  std={m5["std"]:.3f}')
results['M5_word_length'] = m5

# ─── M6: Bigram nPMI distribution ────────────────────────────────────────────

def npmi_distribution(word_list, min_count=5):
    unigram = Counter(word_list)
    bigram  = Counter(zip(word_list[:-1], word_list[1:]))
    total_uni = len(word_list)
    total_bi  = len(word_list) - 1

    npm_values = []
    for (w1, w2), cnt in bigram.items():
        if cnt < min_count:
            continue
        p_w1  = unigram[w1] / total_uni
        p_w2  = unigram[w2] / total_uni
        p_bi  = cnt / total_bi
        pmi   = math.log2(p_bi / (p_w1 * p_w2)) if p_w1*p_w2 > 0 else 0
        npmi  = pmi / (-math.log2(p_bi)) if p_bi < 1 else 0
        npm_values.append(npmi)

    return {
        'values':   npm_values,
        'mean':     float(np.mean(npm_values)) if npm_values else 0,
        'std':      float(np.std(npm_values))  if npm_values else 0,
        'n_bigrams': len(npm_values),
    }

m6 = npmi_distribution(words)
print(f'M6 nPMI: {m6["n_bigrams"]} bigrams, mean={m6["mean"]:.4f} std={m6["std"]:.4f}')
results['M6_npmi'] = {k: v for k, v in m6.items() if k != 'values'}
results['M6_npmi']['values_sample'] = m6['values'][:500]  # save sample

# ─── M7: Section-specific vocabulary JS divergence ───────────────────────────

def word_freq_vector(word_list, vocab):
    c = Counter(word_list)
    total = len(word_list)
    return np.array([c.get(w, 0)/total for w in vocab])

SECTIONS = ['Herbal', 'Astronomical', 'Biological', 'Pharmaceutical', 'Recipes']

# Build shared vocabulary (union of all sections)
all_sec_words = []
for sec in SECTIONS:
    all_sec_words.extend(sec_words.get(sec, []))
vocab = sorted(set(all_sec_words))

js_matrix = np.zeros((5, 5))
for i, s1 in enumerate(SECTIONS):
    for j, s2 in enumerate(SECTIONS):
        if i == j:
            js_matrix[i][j] = 0.0
            continue
        v1 = word_freq_vector(sec_words.get(s1, []), vocab) + 1e-10
        v2 = word_freq_vector(sec_words.get(s2, []), vocab) + 1e-10
        js_matrix[i][j] = jensenshannon(v1, v2)

print(f'M7 JS divergence matrix (sections):')
for i, s in enumerate(SECTIONS):
    row = '  '.join(f'{js_matrix[i][j]:.4f}' for j in range(5))
    print(f'  {s[:12]:12s}: {row}')
results['M7_js_sections'] = {
    'sections': SECTIONS,
    'matrix': js_matrix.tolist(),
    'mean_offdiag': float(js_matrix[js_matrix > 0].mean()),
}

# ─── M8: Currier A/B classification ──────────────────────────────────────────

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

# Build per-record feature matrix using word bigrams
records = corpus['records']

# Aggregate records into folio-level docs
folio_docs = defaultdict(list)
folio_currier = {}
for r in records:
    folio_docs[r['folio']].extend(r['words'])
    folio_currier[r['folio']] = r['currier']

# At least 20 words per folio
folios   = [f for f, ws in folio_docs.items() if len(ws) >= 20]
texts    = [' '.join(folio_docs[f]) for f in folios]
labels   = [folio_currier[f] for f in folios]
label_01 = [1 if l == 'B' else 0 for l in labels]

vec = TfidfVectorizer(analyzer='word', ngram_range=(1,2), max_features=2000)
X = vec.fit_transform(texts)

clf = LogisticRegression(max_iter=1000, C=1.0)
scores = cross_val_score(clf, X, label_01, cv=5, scoring='accuracy')
print(f'\nM8 Currier A/B CV accuracy: {scores.mean():.4f} ± {scores.std():.4f}  (n={len(folios)} folios)')
results['M8_currier'] = {
    'cv_accuracy_mean': float(scores.mean()),
    'cv_accuracy_std':  float(scores.std()),
    'n_folios': len(folios),
    'n_currier_a': sum(1 for l in labels if l == 'A'),
    'n_currier_b': sum(1 for l in labels if l == 'B'),
}

# ─── Save results ─────────────────────────────────────────────────────────────

# Remove non-serializable numpy types from values list
out_path = RESULTS / 'baseline_stats.json'
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, default=str)

print(f'\nBaseline stats saved → {out_path}')
print('\n=== SUMMARY ===')
print(f'M1 Zipf slope:          {m1["slope"]:.4f}  (natural languages ≈ -1.0 to -1.5)')
print(f'M2 Char entropy H1:     {m2_1:.4f} bits')
print(f'M2 Char entropy H2:     {m2_2:.4f} bits')
print(f'M3 Word entropy H1:     {m3:.4f} bits')
print(f'M4 STTR:                {sttr_mean:.4f}')
print(f'M5 Mean word length:    {m5["mean"]:.3f} chars')
print(f'M6 nPMI bigrams:        {m6["n_bigrams"]}')
print(f'M7 Mean JS divergence:  {results["M7_js_sections"]["mean_offdiag"]:.4f}')
print(f'M8 Currier accuracy:    {scores.mean():.4f}')
