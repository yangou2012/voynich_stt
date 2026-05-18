"""
Supplementary: Positive Control for STT Battery.

Downloads reference corpora, computes M1–M7 (M8 is Voynich-specific),
and generates a comparison figure showing how Voynich differs from
natural language (English, Latin) and random cipher text.

Outputs:
  results/positive_control_metrics.json
  figures/positive_control_comparison.png
"""

import sys, json, re, math, time, pickle, urllib.request
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from scipy import stats
from scipy.spatial.distance import jensenshannon

BASE     = Path('voynich_stt')
RESULTS  = BASE / 'results'
FIGURES  = BASE / 'figures'
CACHE    = BASE / 'data_cache'
FIGURES.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

CORPUS_PKL   = Path('data/processed/corpus/IT.pkl')
BASELINE_JSON = RESULTS / 'baseline_stats.json'

with open(CORPUS_PKL, 'rb') as f:
    corpus = pickle.load(f)
voy_words = corpus['all_words']
N_TARGET  = len(voy_words)
print(f'Voynich: {N_TARGET:,} tokens')

with open(BASELINE_JSON) as f:
    baseline = json.load(f)

VOY = {
    'M1_slope': baseline['M1_zipf']['slope'],
    'M1_r2':    baseline['M1_zipf']['r_squared'],
    'M2_H1':    baseline['M2_char_entropy']['H1'],
    'M3_H1':    baseline['M3_word_entropy']['H1'],
    'M4_sttr':  baseline['M4_sttr']['mean'],
    'M5_mean':  baseline['M5_word_length']['mean'],
    'M6_npmi':  baseline['M6_npmi']['mean'],
}

# ── Corpus download helpers ────────────────────────────────────────────────────

def download_cached(url, cache_name):
    cache_path = CACHE / cache_name
    if cache_path.exists():
        print(f'  (cached) {cache_name}')
        return cache_path.read_text(encoding='utf-8', errors='ignore')
    print(f'  Downloading {url}...')
    with urllib.request.urlopen(url, timeout=60) as r:
        text = r.read().decode('utf-8', errors='ignore')
    cache_path.write_text(text, encoding='utf-8')
    print(f'  Saved -> {cache_path}')
    return text

def text_to_words(raw_text, min_len=2, max_len=20, alpha_only=True):
    """Tokenize raw text into lowercase alphabetic word list."""
    if alpha_only:
        words = re.findall(r'[a-zA-Z]+', raw_text.lower())
    else:
        words = raw_text.lower().split()
    return [w for w in words if min_len <= len(w) <= max_len]

def strip_gutenberg_headers(text):
    """Remove Project Gutenberg boilerplate."""
    start_markers = ['*** START OF', '***START OF', 'CHAPTER I', 'BOOK I', 'ACT I']
    end_markers   = ['*** END OF', '***END OF', 'End of the Project']
    lines = text.split('\n')
    start_i, end_i = 0, len(lines)
    for i, line in enumerate(lines):
        if any(m in line.upper() for m in start_markers):
            start_i = i + 1
            break
    for i in range(len(lines) - 1, -1, -1):
        if any(m in lines[i].upper() for m in end_markers):
            end_i = i
            break
    return '\n'.join(lines[start_i:end_i])

# ── Caesar cipher ──────────────────────────────────────────────────────────────

def caesar_encrypt_wordlist(words, shift=13):
    """Apply Caesar cipher character-by-character to a list of words."""
    result = []
    for w in words:
        enc = ''.join(chr((ord(c) - ord('a') + shift) % 26 + ord('a')) for c in w)
        result.append(enc)
    return result

# ── STT metric functions (mirror 04_stt_battery.py) ───────────────────────────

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
    H, total = 0.0, 0
    for ctx, counter in ctx_counts.items():
        n = sum(counter.values())
        total += n
        h_ctx = -sum((c / n) * math.log2(c / n) for c in counter.values())
        H += n * h_ctx
    return H / total if total > 0 else 0.0

def compute_sttr(word_list, window=1000):
    if len(word_list) < window:
        return len(set(word_list)) / len(word_list) if word_list else 0.0
    ttrs = []
    for i in range(0, len(word_list) - window, window // 2):
        ttrs.append(len(set(word_list[i: i + window])) / window)
    return float(np.mean(ttrs)) if ttrs else 0.0

def compute_npmi_mean(word_list, min_count=5):
    unigram = Counter(word_list)
    bigram  = Counter(zip(word_list[:-1], word_list[1:]))
    total_uni = len(word_list)
    total_bi  = max(len(word_list) - 1, 1)
    values = []
    for (w1, w2), cnt in bigram.items():
        if cnt < min_count:
            continue
        p_w1, p_w2 = unigram[w1] / total_uni, unigram[w2] / total_uni
        p_bi = cnt / total_bi
        if p_w1 * p_w2 <= 0 or p_bi <= 0:
            continue
        pmi  = math.log2(p_bi / (p_w1 * p_w2))
        npmi = pmi / (-math.log2(p_bi)) if p_bi < 1.0 else 0.0
        values.append(npmi)
    return float(np.mean(values)) if values else 0.0

def js_matrix_5sections(word_lists):
    n     = len(word_lists)
    vocab = sorted(set(w for wl in word_lists for w in wl))
    if not vocab:
        return np.zeros((n, n))
    def freq_vec(wl):
        c = Counter(wl)
        tot = max(len(wl), 1)
        return np.array([c.get(w, 0) / tot for w in vocab], dtype=float) + 1e-10
    vecs = [freq_vec(wl) for wl in word_lists]
    mat  = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                mat[i][j] = float(jensenshannon(vecs[i], vecs[j]))
    return mat

def compute_all_metrics(words, label):
    """Compute M1-M7 for a word list. Returns dict."""
    print(f'  Computing metrics for {label} ({len(words):,} tokens)...')
    words = words[:N_TARGET]  # truncate to Voynich length
    char_seq = list(' '.join(words))

    m1s, m1r = zipf_fit(words)
    m2        = conditional_entropy(char_seq, order=1)
    m3        = conditional_entropy(words, order=1)
    m4        = compute_sttr(words)
    lengths   = [len(w) for w in words]
    ks_stat, m5_p = stats.ks_2samp(lengths, [len(w) for w in voy_words])
    m6        = compute_npmi_mean(words)

    # M7: split into 5 equal sections
    n = len(words)
    chunk = n // 5
    sections = [words[i * chunk:(i + 1) * chunk] for i in range(5)]
    m7_mat   = js_matrix_5sections(sections)
    upper_tri = m7_mat[np.triu_indices(5, k=1)]
    m7_mean  = float(np.mean(upper_tri))

    # M7 comparison vs Voynich baseline
    voy_m7_mat = np.array(baseline['M7_js_sections']['matrix'])
    voy_upper  = voy_m7_mat[np.triu_indices(5, k=1)]
    m7_mad     = float(np.mean(np.abs(upper_tri - voy_upper)))

    return {
        'label':    label,
        'n_tokens': len(words),
        'M1_slope': m1s,  'M1_r2':  m1r,
        'M2_H1':    m2,
        'M3_H1':    m3,
        'M4_sttr':  m4,
        'M5_mean_len': float(np.mean(lengths)),
        'M5_ks_stat':  float(ks_stat),
        'M5_ks_p':     float(m5_p),
        'M6_npmi':  m6,
        'M7_mean':  m7_mean,
        'M7_mad':   m7_mad,
    }

# ── Voynich metrics (from baseline) ───────────────────────────────────────────
voy_m7_mat = np.array(baseline['M7_js_sections']['matrix'])
voy_upper  = voy_m7_mat[np.triu_indices(5, k=1)]

# Voynich row computed the same way for fair comparison
voy_row = {
    'label':    'Voynich (EVA)',
    'n_tokens': len(voy_words),
    'M1_slope': VOY['M1_slope'],
    'M1_r2':    VOY['M1_r2'],
    'M2_H1':    VOY['M2_H1'],
    'M3_H1':    VOY['M3_H1'],
    'M4_sttr':  VOY['M4_sttr'],
    'M5_mean_len': VOY['M5_mean'],
    'M5_ks_stat':  0.0,   # self-comparison
    'M5_ks_p':     1.0,
    'M6_npmi':  VOY['M6_npmi'],
    'M7_mean':  float(np.mean(voy_upper)),
    'M7_mad':   0.0,      # self-comparison
}

# ── Download and process reference corpora ─────────────────────────────────────
print('\n=== Downloading reference corpora ===')

# English: Moby Dick (Gutenberg #2701)
raw_en = download_cached(
    'https://www.gutenberg.org/files/2701/2701-0.txt', 'moby_dick.txt')
raw_en = strip_gutenberg_headers(raw_en)
words_en = text_to_words(raw_en)
print(f'  English (Moby Dick): {len(words_en):,} words')

# Latin: try multiple Gutenberg sources until we have enough words
LATIN_URLS = [
    ('https://www.gutenberg.org/files/2009/2009-0.txt', 'vulgate_latin.txt'),
    ('https://www.gutenberg.org/cache/epub/2009/pg2009.txt', 'vulgate_latin2.txt'),
    ('https://www.gutenberg.org/files/25717/25717-0.txt', 'cicero_letters.txt'),
    ('https://www.gutenberg.org/files/10657/10657-0.txt', 'caesar_gallic.txt'),
]
words_la = []
la_label = 'Latin'
for url, cache_name in LATIN_URLS:
    try:
        raw = download_cached(url, cache_name)
        new_words = text_to_words(strip_gutenberg_headers(raw))
        words_la += new_words
        la_label = cache_name.split('.')[0].replace('_', ' ').title()
        print(f'  {la_label}: {len(new_words):,} words (total: {len(words_la):,})')
        if len(words_la) >= N_TARGET:
            break
    except Exception as e:
        print(f'  Skipping {cache_name}: {e}')

if len(words_la) < 5000:
    # Fallback: use Shakespeare (also Gutenberg)
    raw_sh = download_cached(
        'https://www.gutenberg.org/files/100/100-0.txt', 'shakespeare.txt')
    words_la = text_to_words(strip_gutenberg_headers(raw_sh))
    la_label = 'Shakespeare (EN)'
    print(f'  Using Shakespeare as fallback: {len(words_la):,} words')

print(f'  Latin/alt corpus: {len(words_la):,} words total')

# Caesar cipher: shift=13 on English word list
words_rot13 = caesar_encrypt_wordlist(words_en[:N_TARGET * 2], shift=13)
print(f'  ROT-13 cipher (from English): {len(words_rot13):,} words')

# ── Compute metrics ────────────────────────────────────────────────────────────
print('\n=== Computing STT metrics ===')
results = [voy_row]
results.append(compute_all_metrics(words_en,     'English (Moby Dick)'))
results.append(compute_all_metrics(words_la,     'Latin (Cicero+Caesar)'))
results.append(compute_all_metrics(words_rot13,  'ROT-13 cipher (English)'))

# Also include L0 (uniform random) for reference
rng = np.random.RandomState(0)
vocab_voy = sorted(set(voy_words))
words_l0  = list(rng.choice(vocab_voy, size=N_TARGET))
results.append(compute_all_metrics(words_l0, 'L0 uniform random'))

# Save
out_path = RESULTS / 'positive_control_metrics.json'
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f'\nSaved -> {out_path}')

# Print summary table
print(f'\n{"Label":<28} {"M1_slope":>9} {"M2_H1":>7} {"M3_H1":>7} '
      f'{"M4_sttr":>7} {"M5_len":>6} {"M6_npmi":>8} {"M7_mean":>8}')
print('-' * 90)
for r in results:
    print(f'{r["label"]:<28} {r["M1_slope"]:>9.3f} {r["M2_H1"]:>7.3f} {r["M3_H1"]:>7.3f} '
          f'{r["M4_sttr"]:>7.4f} {r["M5_mean_len"]:>6.2f} {r["M6_npmi"]:>8.4f} {r["M7_mean"]:>8.4f}')

# ── Figure ─────────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

metrics_labels = ['M1 Zipf\nslope', 'M2 Char\nentropy', 'M3 Word\nentropy',
                  'M4 STTR', 'M5 Mean\nword len', 'M6 nPMI', 'M7 JS\ndivergence']
metric_keys    = ['M1_slope', 'M2_H1', 'M3_H1', 'M4_sttr', 'M5_mean_len', 'M6_npmi', 'M7_mean']
colors = {'Voynich (EVA)': '#9467bd',
          'English (Moby Dick)': '#1f77b4',
          'Latin (Cicero+Caesar)': '#2ca02c',
          'ROT-13 cipher (English)': '#d62728',
          'L0 uniform random': '#aaaaaa'}

fig, axes = plt.subplots(2, 4, figsize=(16, 7))
axes = axes.flatten()

for idx, (mkey, mlabel) in enumerate(zip(metric_keys, metrics_labels)):
    ax = axes[idx]
    vals   = [r[mkey] for r in results]
    labels = [r['label'] for r in results]
    clrs   = [colors.get(r['label'], '#888888') for r in results]
    bars   = ax.bar(range(len(vals)), vals, color=clrs, edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.replace(' (', '\n(') for l in labels], fontsize=6, rotation=0)
    ax.set_title(mlabel, fontsize=9)
    # Voynich reference line
    ax.axhline(voy_row[mkey], color='#9467bd', ls='--', lw=1.2, alpha=0.8)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{val:.2f}', ha='center', va='bottom', fontsize=6)
    ax.grid(axis='y', alpha=0.3)

# Use last panel for a legend
axes[-1].axis('off')
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=c, label=l) for l, c in colors.items()]
axes[-1].legend(handles=legend_elements, loc='center', fontsize=8, title='Corpus')

plt.suptitle('STT Battery — Positive Control: Voynich vs. Reference Corpora\n'
             '(dashed purple line = Voynich reference value)', fontsize=11)
plt.tight_layout()
fig.savefig(FIGURES / 'positive_control_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'Figure saved -> {FIGURES}/positive_control_comparison.png')
