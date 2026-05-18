"""
Sensitivity Analysis: Run baseline STT metrics on ZL3b and RF1b
corpora, compare with IT baseline to assess transcription sensitivity.
"""

import sys, json, pickle, math
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

RESULTS = Path('results')

def zipf_fit(word_list):
    freq = Counter(word_list)
    sorted_freq = sorted(freq.values(), reverse=True)
    if len(sorted_freq) < 2:
        return 0.0, 0.0
    ranks = np.arange(1, len(sorted_freq) + 1)
    slope, _, r, _, _ = stats.linregress(np.log(ranks), np.log(sorted_freq))
    return float(slope), float(r ** 2)

def conditional_entropy(seq, order=1):
    ctx_counts = defaultdict(Counter)
    for i in range(order, len(seq)):
        ctx = tuple(seq[i - order: i])
        ctx_counts[ctx][seq[i]] += 1
    H = 0.0; total = 0
    for ctx, counter in ctx_counts.items():
        n = sum(counter.values()); total += n
        h_ctx = -sum((c/n)*math.log2(c/n) for c in counter.values())
        H += n * h_ctx
    return H / total if total > 0 else 0.0

def sttr(word_list, window=1000):
    if len(word_list) < window:
        return len(set(word_list)) / len(word_list) if word_list else 0
    ttrs = []
    for i in range(0, len(word_list) - window, window // 2):
        chunk = word_list[i:i + window]
        ttrs.append(len(set(chunk)) / window)
    return float(np.mean(ttrs))

def npmi_mean(word_list, min_count=5):
    unigram = Counter(word_list)
    bigram  = Counter(zip(word_list[:-1], word_list[1:]))
    total_uni = len(word_list); total_bi = max(len(word_list) - 1, 1)
    values = []
    for (w1, w2), cnt in bigram.items():
        if cnt < min_count: continue
        p_w1 = unigram[w1]/total_uni; p_w2 = unigram[w2]/total_uni
        p_bi = cnt/total_bi
        if p_w1*p_w2 <= 0 or p_bi <= 0: continue
        pmi  = math.log2(p_bi / (p_w1 * p_w2))
        npmi = pmi / (-math.log2(p_bi)) if p_bi < 1.0 else 0.0
        values.append(npmi)
    return float(np.mean(values)) if values else 0.0

SECTIONS = ['Herbal', 'Astronomical', 'Biological', 'Pharmaceutical', 'Recipes']

def run_metrics(corpus_pkl_path, label):
    with open(corpus_pkl_path, 'rb') as f:
        corpus = pickle.load(f)
    words = corpus['all_words']
    chars = list(' '.join(words))
    sec_words = corpus['section_words']
    records = corpus['records']

    slope, r2 = zipf_fit(words)
    char_H1 = conditional_entropy(chars, order=1)
    word_H1 = conditional_entropy(words, order=1)
    sttr_val = sttr(words)
    npmi_val = npmi_mean(words)

    # M7: JS matrix
    vocab = sorted(set(w for sec in SECTIONS for w in sec_words.get(sec, [])))
    js_vals = []
    for i, s1 in enumerate(SECTIONS):
        for j, s2 in enumerate(SECTIONS):
            if i >= j: continue
            def fv(wl):
                c = Counter(wl); tot = max(len(wl), 1)
                return np.array([c.get(w, 0)/tot for w in vocab], dtype=float) + 1e-10
            v1 = fv(sec_words.get(s1, []))
            v2 = fv(sec_words.get(s2, []))
            js_vals.append(float(jensenshannon(v1, v2)))
    js_mean = float(np.mean(js_vals)) if js_vals else 0.0

    # M8: Currier accuracy
    folio_docs = defaultdict(list); folio_currier = {}
    for r in records:
        folio_docs[r['folio']].extend(r['words'])
        folio_currier[r['folio']] = r['currier']
    folios = [f for f, ws in folio_docs.items() if len(ws) >= 20]
    texts = [' '.join(folio_docs[f]) for f in folios]
    labels = [1 if folio_currier[f] == 'B' else 0 for f in folios]
    vec = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), max_features=2000)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(max_iter=1000, C=1.0)
    scores = cross_val_score(clf, X, labels, cv=5, scoring='accuracy')
    currier_acc = float(scores.mean())

    result = {
        'label': label, 'n_tokens': len(words), 'vocab_size': len(set(words)),
        'M1_slope': slope, 'M1_r2': r2,
        'M2_char_H1': char_H1, 'M3_word_H1': word_H1,
        'M4_sttr': sttr_val, 'M6_npmi': npmi_val,
        'M7_js_mean_offdiag': js_mean, 'M8_currier_acc': currier_acc,
    }
    print(f'\n{label}: {len(words):,} tokens, {len(set(words)):,} types')
    print(f'  M1 slope={slope:.4f} R2={r2:.4f}')
    print(f'  M2 char_H1={char_H1:.4f}  M3 word_H1={word_H1:.4f}')
    print(f'  M4 STTR={sttr_val:.4f}  M6 nPMI={npmi_val:.4f}')
    print(f'  M7 JS_mean={js_mean:.4f}  M8 currier_acc={currier_acc:.4f}')
    return result

corpora = {
    'IT':   Path('data/processed/corpus/IT.pkl'),
    'ZL3b': Path('data/processed/corpus/ZL3b.pkl'),
    'RF1b': Path('data/processed/corpus/RF1b.pkl'),
}

print('=== Sensitivity Analysis: Baseline metrics across 3 EVA transcriptions ===')
results = {}
for label, pkl_path in corpora.items():
    if pkl_path.exists():
        results[label] = run_metrics(pkl_path, label)
    else:
        print(f'SKIP: {pkl_path} not found')

out_path = RESULTS / 'sensitivity_analysis.json'
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f'\nSaved -> {out_path}')

# Cross-corpus comparison table
print('\n=== Cross-corpus comparison ===')
metrics = ['M1_slope', 'M1_r2', 'M2_char_H1', 'M3_word_H1',
           'M4_sttr', 'M6_npmi', 'M7_js_mean_offdiag', 'M8_currier_acc']
labels = list(results.keys())
header = f'{"Metric":<22}' + ''.join(f'{l:>12}' for l in labels)
print(header)
for m in metrics:
    row = f'{m:<22}'
    vals = [results[l][m] for l in labels if m in results[l]]
    for v in vals:
        row += f'{v:>12.4f}'
    if len(vals) > 1:
        spread = max(vals) - min(vals)
        row += f'   spread={spread:.4f}'
    print(row)
