"""
Step 4: Full STT Battery
Runs all 8 Statistical Turing Test metrics on every generated corpus
(L0-L5 required, L6-L7 optional). For each model, evaluates 30 runs and
reports mean +/- std per metric, pass/fail per metric, overall pass/fail,
and a normalized profile_distance.

Outputs:
  results/stt_battery_results.json
  results/stt_battery_summary.txt
"""

import sys, os, json, pickle, math, warnings
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_score

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'shared'))

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CORPUS_PKL    = Path('data/processed/corpus/IT.pkl')
GENERATED_L05 = Path('models/generated_L0_L5.pkl')
GENERATED_L67 = Path('models/generated_L6_L7.pkl')
GENERATED_L8  = Path('models/generated_L8.pkl')
BASELINE_JSON = Path('results/baseline_stats.json')
RESULTS_DIR   = Path('results')
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Load baseline stats and Voynich corpus (done once, reused for every model)
# ---------------------------------------------------------------------------
with open(BASELINE_JSON, 'r', encoding='utf-8') as fh:
    baseline = json.load(fh)

with open(CORPUS_PKL, 'rb') as fh:
    corpus = pickle.load(fh)

voy_words = corpus['all_words']          # list[str], 36 375 tokens
records   = corpus['records']            # list of dicts with folio/words/currier

# Voynich word lengths array (reused for every M5 KS test)
voy_lengths = [len(w) for w in voy_words]

# ---------------------------------------------------------------------------
# Build Voynich folio dataset for M8 (trained once, reused every run)
# ---------------------------------------------------------------------------
folio_docs    = defaultdict(list)
folio_currier = {}
for rec in records:
    folio_docs[rec['folio']].extend(rec['words'])
    folio_currier[rec['folio']] = rec['currier']

folios_m8    = [f for f, ws in folio_docs.items() if len(ws) >= 20]
texts_voy    = [' '.join(folio_docs[f]) for f in folios_m8]
labels_voy   = [1 if folio_currier[f] == 'B' else 0 for f in folios_m8]
n_folio_a    = sum(1 for l in labels_voy if l == 0)
n_folio_b    = sum(1 for l in labels_voy if l == 1)
n_folios_voy = len(folios_m8)

# Average folio length in words (used to set synthetic chunk size)
avg_folio_len = int(np.mean([len(folio_docs[f]) for f in folios_m8]))

print(f'Voynich: {len(voy_words):,} tokens  |  vocab {len(set(voy_words)):,}')
print(f'M8 setup: {n_folios_voy} folios  ({n_folio_a} Currier-A, {n_folio_b} Currier-B)')
print(f'         avg folio length: {avg_folio_len} words')

# ---------------------------------------------------------------------------
# Reference Voynich values extracted from baseline_stats.json
# ---------------------------------------------------------------------------
VOY = {
    'M1_slope':  baseline['M1_zipf']['slope'],
    'M1_r2':     baseline['M1_zipf']['r_squared'],
    'M2_H1':     baseline['M2_char_entropy']['H1'],
    'M3_H1':     baseline['M3_word_entropy']['H1'],
    'M4_sttr':   baseline['M4_sttr']['mean'],
    'M6_npmi':   baseline['M6_npmi']['mean'],
    'M7_matrix': np.array(baseline['M7_js_sections']['matrix']),
    'M8_acc':    baseline['M8_currier']['cv_accuracy_mean'],
}

# Acceptance thresholds (also used to normalize profile_distance)
TOL = {
    'M1_slope': 0.10,
    'M1_r2':    0.05,
    'M2_H1':    0.10,
    'M3_H1':    0.10,
    'M4_sttr':  0.02,
    'M5_ks':    0.05,   # KS stat normalization (D < critical value implies p > 0.05)
    'M6_npmi':  0.02,
    'M7_mad':   0.05,
    'M8_delta': 0.05,
}

# ---------------------------------------------------------------------------
# Metric helper functions  (mirror baseline_stats.py implementations)
# ---------------------------------------------------------------------------

def zipf_fit(word_list):
    """Return (slope, r_squared) from log-rank vs log-freq regression."""
    freq = Counter(word_list)
    sorted_freq = sorted(freq.values(), reverse=True)
    if len(sorted_freq) < 2:
        return 0.0, 0.0
    ranks = np.arange(1, len(sorted_freq) + 1)
    slope, _, r, _, _ = stats.linregress(np.log(ranks), np.log(sorted_freq))
    return float(slope), float(r ** 2)


def conditional_entropy(seq, order=1):
    """H(x_n | x_{n-order}, ..., x_{n-1}) in bits."""
    ctx_counts = defaultdict(Counter)
    for i in range(order, len(seq)):
        ctx = tuple(seq[i - order: i])
        ctx_counts[ctx][seq[i]] += 1
    H = 0.0
    total = 0
    for ctx, counter in ctx_counts.items():
        n = sum(counter.values())
        total += n
        h_ctx = -sum((c / n) * math.log2(c / n) for c in counter.values())
        H += n * h_ctx
    return H / total if total > 0 else 0.0


def compute_sttr(word_list, window=1000):
    """Standardized TTR: mean TTR over overlapping 1000-token windows."""
    if len(word_list) < window:
        return len(set(word_list)) / len(word_list) if word_list else 0.0
    ttrs = []
    for i in range(0, len(word_list) - window, window // 2):
        chunk = word_list[i: i + window]
        ttrs.append(len(set(chunk)) / window)
    return float(np.mean(ttrs)) if ttrs else 0.0


def compute_npmi_mean(word_list, min_count=5):
    """Mean nPMI of word bigrams with count >= min_count."""
    unigram   = Counter(word_list)
    bigram    = Counter(zip(word_list[:-1], word_list[1:]))
    total_uni = len(word_list)
    total_bi  = max(len(word_list) - 1, 1)
    values = []
    for (w1, w2), cnt in bigram.items():
        if cnt < min_count:
            continue
        p_w1 = unigram[w1] / total_uni
        p_w2 = unigram[w2] / total_uni
        p_bi = cnt / total_bi
        if p_w1 * p_w2 <= 0 or p_bi <= 0:
            continue
        pmi  = math.log2(p_bi / (p_w1 * p_w2))
        npmi = pmi / (-math.log2(p_bi)) if p_bi < 1.0 else 0.0
        values.append(npmi)
    return float(np.mean(values)) if values else 0.0


def js_matrix_5sections(word_lists):
    """
    Compute 5x5 Jensen-Shannon divergence matrix from a list of 5 word lists.
    Uses the union vocabulary with Laplace smoothing to avoid zero-division.
    """
    n    = len(word_lists)
    vocab = sorted(set(w for wl in word_lists for w in wl))
    if not vocab:
        return np.zeros((n, n))

    def freq_vec(wl):
        c   = Counter(wl)
        tot = max(len(wl), 1)
        return np.array([c.get(w, 0) / tot for w in vocab], dtype=float) + 1e-10

    vecs = [freq_vec(wl) for wl in word_lists]
    mat  = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                mat[i][j] = float(jensenshannon(vecs[i], vecs[j]))
    return mat


def currier_cv_accuracy(texts, labels, n_splits=5):
    """
    TF-IDF (word unigrams+bigrams, max 2000 features) + logistic regression,
    5-fold cross-validated accuracy. Returns mean accuracy.
    """
    if len(set(labels)) < 2 or len(texts) < n_splits * 2:
        return 0.5   # degenerate: return chance level
    vec    = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), max_features=2000)
    X      = vec.fit_transform(texts)
    clf    = LogisticRegression(max_iter=1000, C=1.0)
    scores = cross_val_score(clf, X, labels, cv=n_splits, scoring='accuracy')
    return float(scores.mean())

# ---------------------------------------------------------------------------
# Load generated corpora
# ---------------------------------------------------------------------------
generated = {}

with open(GENERATED_L05, 'rb') as fh:
    generated.update(pickle.load(fh))
print(f'\nLoaded L0-L5: {list(generated.keys())}')

if GENERATED_L67.exists():
    with open(GENERATED_L67, 'rb') as fh:
        generated.update(pickle.load(fh))
    added = [k for k in generated if k not in
             list(pickle.load(open(GENERATED_L05, 'rb')).keys())]
    print(f'Loaded L6-L7: {added}')
else:
    print(f'L6/L7 file not found ({GENERATED_L67}), skipping neural models')

if GENERATED_L8.exists():
    with open(GENERATED_L8, 'rb') as fh:
        generated.update(pickle.load(fh))
    print(f'Loaded L8: {[k for k in generated if k.startswith("L8")]}')
else:
    print(f'L8 file not found ({GENERATED_L8}), skipping constrained models')

# ---------------------------------------------------------------------------
# Off-diagonal mask for M7 matrix comparison (excludes diagonal zeros)
# ---------------------------------------------------------------------------
OFFDIAG = ~np.eye(5, dtype=bool)

# ---------------------------------------------------------------------------
# Main battery loop
# ---------------------------------------------------------------------------
all_results = {}

for model_name, runs in generated.items():
    n_runs = len(runs)
    print(f'\n=== {model_name} ({n_runs} runs) ===')

    # Accumulators for each metric across 30 runs
    slope_vals   = []
    r2_vals      = []
    char_H1_vals = []
    word_H1_vals = []
    sttr_vals    = []
    ks_stat_vals = []
    ks_p_vals    = []
    npmi_vals    = []
    js_mad_vals  = []
    delta_acc_vals = []

    for run_i, run_words in enumerate(runs):

        # ── M1: Zipf's law ────────────────────────────────────────────────
        slope, r2 = zipf_fit(run_words)
        slope_vals.append(slope)
        r2_vals.append(r2)

        # ── M2: Character-level conditional entropy H1 ────────────────────
        # Build char sequence the same way as baseline (words joined by spaces)
        chars    = list(' '.join(run_words))
        char_H1  = conditional_entropy(chars, order=1)
        char_H1_vals.append(char_H1)

        # ── M3: Word-level conditional entropy H1 ────────────────────────
        word_H1 = conditional_entropy(run_words, order=1)
        word_H1_vals.append(word_H1)

        # ── M4: Standardized TTR ──────────────────────────────────────────
        sttr_vals.append(compute_sttr(run_words))

        # ── M5: Word length KS test against Voynich ───────────────────────
        syn_lengths = [len(w) for w in run_words]
        ks_res      = stats.ks_2samp(voy_lengths, syn_lengths)
        ks_stat_vals.append(float(ks_res.statistic))
        ks_p_vals.append(float(ks_res.pvalue))

        # ── M6: nPMI mean of significant bigrams ──────────────────────────
        npmi_vals.append(compute_npmi_mean(run_words, min_count=5))

        # ── M7: JS divergence matrix vs Voynich baseline ──────────────────
        # Split synthetic corpus into 5 equal sections (random assignment by
        # position -- no real section labels exist in synthetic text).
        n_total  = len(run_words)
        sec_size = n_total // 5
        # First 4 sections are equal-length; section 5 gets any remainder
        sections = [run_words[i * sec_size: (i + 1) * sec_size] for i in range(4)]
        sections.append(run_words[4 * sec_size:])
        syn_mat = js_matrix_5sections(sections)
        # Mean absolute deviation of every off-diagonal element from baseline
        mad = float(np.mean(np.abs(syn_mat[OFFDIAG] - VOY['M7_matrix'][OFFDIAG])))
        js_mad_vals.append(mad)

        # ── M8: Currier A/B classification accuracy ───────────────────────
        # Approach: split synthetic corpus into n_folios_voy equal chunks,
        # assign pseudo-labels matching Voynich A/B proportions, then run
        # 5-fold CV with TF-IDF + LR.  delta = baseline_acc - synthetic_acc.
        # A large delta means the classifier cannot find Voynich-like
        # dialect structure in the synthetic text.
        chunk_size = max(avg_folio_len, 1)
        n_chunks   = min(n_folios_voy, len(run_words) // chunk_size)
        chunks     = [run_words[i * chunk_size: (i + 1) * chunk_size]
                      for i in range(n_chunks)]
        syn_texts  = [' '.join(c) for c in chunks if len(c) >= 5]
        n_syn      = len(syn_texts)

        if n_syn >= 10:
            # Assign pseudo-labels proportional to Voynich A/B split
            n_syn_a      = round(n_syn * n_folio_a / n_folios_voy)
            n_syn_a      = max(1, min(n_syn - 1, n_syn_a))  # at least one of each class
            pseudo_labels = [0] * n_syn_a + [1] * (n_syn - n_syn_a)
            syn_acc      = currier_cv_accuracy(syn_texts, pseudo_labels)
        else:
            syn_acc = 0.5  # too few chunks -- treat as chance

        delta_acc_vals.append(float(VOY['M8_acc'] - syn_acc))

        if (run_i + 1) % 10 == 0:
            print(f'  run {run_i + 1}/{n_runs} done')

    # ── Aggregate across runs ─────────────────────────────────────────────
    def ms(arr):
        """Return (mean, std) as plain floats."""
        a = np.array(arr, dtype=float)
        return float(a.mean()), float(a.std())

    slope_m,    slope_s    = ms(slope_vals)
    r2_m,       r2_s       = ms(r2_vals)
    char_H1_m,  char_H1_s  = ms(char_H1_vals)
    word_H1_m,  word_H1_s  = ms(word_H1_vals)
    sttr_m,     sttr_s     = ms(sttr_vals)
    ks_stat_m,  ks_stat_s  = ms(ks_stat_vals)
    ks_p_m,     ks_p_s     = ms(ks_p_vals)
    npmi_m,     npmi_s     = ms(npmi_vals)
    js_mad_m,   js_mad_s   = ms(js_mad_vals)
    delta_m,    delta_s    = ms(delta_acc_vals)

    # ── Pass / fail per metric ────────────────────────────────────────────
    pass_M1 = bool(abs(slope_m - VOY['M1_slope']) < TOL['M1_slope'] and
                   abs(r2_m    - VOY['M1_r2'])    < TOL['M1_r2'])
    pass_M2 = bool(abs(char_H1_m - VOY['M2_H1']) < TOL['M2_H1'])
    pass_M3 = bool(abs(word_H1_m - VOY['M3_H1']) < TOL['M3_H1'])
    pass_M4 = bool(abs(sttr_m    - VOY['M4_sttr']) < TOL['M4_sttr'])
    pass_M5 = bool(ks_p_m > 0.05)
    pass_M6 = bool(abs(npmi_m - VOY['M6_npmi']) < TOL['M6_npmi'])
    pass_M7 = bool(js_mad_m < TOL['M7_mad'])
    pass_M8 = bool(delta_m  < TOL['M8_delta'])

    passes        = [pass_M1, pass_M2, pass_M3, pass_M4,
                     pass_M5, pass_M6, pass_M7, pass_M8]
    n_pass        = int(sum(passes))
    overall_pass  = bool(n_pass == 8)

    # ── Profile distance: mean of normalized |deviation| per sub-metric ──
    # Each term equals 1.0 when the synthetic value is exactly at the
    # acceptance boundary; values > 1 indicate the criterion is violated.
    sub_dists = [
        abs(slope_m   - VOY['M1_slope']) / TOL['M1_slope'],
        abs(r2_m      - VOY['M1_r2'])    / TOL['M1_r2'],
        abs(char_H1_m - VOY['M2_H1'])    / TOL['M2_H1'],
        abs(word_H1_m - VOY['M3_H1'])    / TOL['M3_H1'],
        abs(sttr_m    - VOY['M4_sttr'])  / TOL['M4_sttr'],
        ks_stat_m                        / TOL['M5_ks'],   # D=0 is ideal
        abs(npmi_m    - VOY['M6_npmi'])  / TOL['M6_npmi'],
        js_mad_m                         / TOL['M7_mad'],
        abs(delta_m)                     / TOL['M8_delta'],
    ]
    profile_dist = float(np.mean(sub_dists))

    # ── Store result dict ─────────────────────────────────────────────────
    model_result = {
        'n_runs': n_runs,
        'metrics': {
            'M1': {
                'slope_mean':    slope_m,   'slope_std':    slope_s,
                'r2_mean':       r2_m,      'r2_std':       r2_s,
                'voynich_slope': VOY['M1_slope'],
                'voynich_r2':    VOY['M1_r2'],
                'pass':          pass_M1,
            },
            'M2': {
                'H1_mean':    char_H1_m,  'H1_std':    char_H1_s,
                'voynich_H1': VOY['M2_H1'],
                'pass':       pass_M2,
            },
            'M3': {
                'H1_mean':    word_H1_m,  'H1_std':    word_H1_s,
                'voynich_H1': VOY['M3_H1'],
                'pass':       pass_M3,
            },
            'M4': {
                'sttr_mean':    sttr_m,  'sttr_std':    sttr_s,
                'voynich_sttr': VOY['M4_sttr'],
                'pass':         pass_M4,
            },
            'M5': {
                'ks_stat_mean': ks_stat_m,  'ks_stat_std': ks_stat_s,
                'ks_p_mean':    ks_p_m,     'ks_p_std':    ks_p_s,
                'pass':         pass_M5,
            },
            'M6': {
                'npmi_mean':    npmi_m,  'npmi_std':    npmi_s,
                'voynich_npmi': VOY['M6_npmi'],
                'pass':         pass_M6,
            },
            'M7': {
                'js_mad_mean': js_mad_m,  'js_mad_std': js_mad_s,
                'pass':        pass_M7,
            },
            'M8': {
                'delta_acc_mean': delta_m,  'delta_acc_std': delta_s,
                'voynich_acc':    VOY['M8_acc'],
                'pass':           pass_M8,
            },
        },
        'n_metrics_passed': n_pass,
        'overall_pass':     overall_pass,
        'profile_distance': profile_dist,
    }
    all_results[model_name] = model_result

    # ── Console summary for this model ───────────────────────────────────
    tag = 'PASS' if overall_pass else 'FAIL'
    print(f'  [{tag}] {n_pass}/8 metrics  profile_dist={profile_dist:.3f}')
    print(f'  M1  slope {slope_m:+.3f} (voy {VOY["M1_slope"]:+.3f})  '
          f'R2 {r2_m:.3f} (voy {VOY["M1_r2"]:.3f})  -> {"P" if pass_M1 else "F"}')
    print(f'  M2  char_H1 {char_H1_m:.3f} (voy {VOY["M2_H1"]:.3f})         '
          f'-> {"P" if pass_M2 else "F"}')
    print(f'  M3  word_H1 {word_H1_m:.3f} (voy {VOY["M3_H1"]:.3f})         '
          f'-> {"P" if pass_M3 else "F"}')
    print(f'  M4  STTR {sttr_m:.4f} (voy {VOY["M4_sttr"]:.4f})             '
          f'-> {"P" if pass_M4 else "F"}')
    print(f'  M5  KS_stat {ks_stat_m:.4f}  p={ks_p_m:.4f}                  '
          f'-> {"P" if pass_M5 else "F"}')
    print(f'  M6  nPMI {npmi_m:.4f} (voy {VOY["M6_npmi"]:.4f})             '
          f'-> {"P" if pass_M6 else "F"}')
    print(f'  M7  JS_MAD {js_mad_m:.4f}                                     '
          f'-> {"P" if pass_M7 else "F"}')
    print(f'  M8  delta_acc {delta_m:+.4f}                                  '
          f'-> {"P" if pass_M8 else "F"}')

# ---------------------------------------------------------------------------
# Save JSON results
# ---------------------------------------------------------------------------
json_path = RESULTS_DIR / 'stt_battery_results.json'
with open(json_path, 'w', encoding='utf-8') as fh:
    json.dump(all_results, fh, indent=2)
print(f'\nJSON results saved -> {json_path}')

# ---------------------------------------------------------------------------
# Save human-readable summary
# ---------------------------------------------------------------------------
txt_path = RESULTS_DIR / 'stt_battery_summary.txt'
with open(txt_path, 'w', encoding='utf-8') as fh:

    fh.write('STT Battery Results Summary\n')
    fh.write('=' * 72 + '\n\n')

    fh.write('Voynich IT baseline:\n')
    fh.write(f'  M1  Zipf slope    : {VOY["M1_slope"]:+.4f}   R2={VOY["M1_r2"]:.4f}\n')
    fh.write(f'  M2  char H1       : {VOY["M2_H1"]:.4f} bits\n')
    fh.write(f'  M3  word H1       : {VOY["M3_H1"]:.4f} bits\n')
    fh.write(f'  M4  STTR          : {VOY["M4_sttr"]:.4f}\n')
    fh.write(f'  M5  (KS test vs synthetic word lengths)\n')
    fh.write(f'  M6  nPMI mean     : {VOY["M6_npmi"]:.4f}\n')
    fh.write(f'  M7  JS matrix     : mean off-diag = '
             f'{float(VOY["M7_matrix"][OFFDIAG].mean()):.4f}\n')
    fh.write(f'  M8  Currier CV acc: {VOY["M8_acc"]:.4f}\n\n')

    fh.write('Acceptance criteria:\n')
    fh.write('  M1 : |slope_diff| < 0.10  AND  |R2_diff| < 0.05\n')
    fh.write('  M2 : |char_H1_diff| < 0.10\n')
    fh.write('  M3 : |word_H1_diff| < 0.10\n')
    fh.write('  M4 : |STTR_diff| < 0.02\n')
    fh.write('  M5 : KS p-value > 0.05\n')
    fh.write('  M6 : |nPMI_diff| < 0.02\n')
    fh.write('  M7 : JS matrix MAD < 0.05\n')
    fh.write('  M8 : accuracy drop (baseline - synthetic) < 0.05\n\n')

    # Table header
    col = '{:<30} {:>7}  {:>3} {:>3} {:>3} {:>3} {:>3} {:>3} {:>3} {:>3}  {:>6}\n'
    fh.write('-' * 72 + '\n')
    fh.write(col.format('Model', 'Dist', 'M1', 'M2', 'M3', 'M4',
                        'M5', 'M6', 'M7', 'M8', 'Result'))
    fh.write('-' * 72 + '\n')

    for mname, res in all_results.items():
        mx  = res['metrics']
        pf  = lambda k: 'P' if mx[k]['pass'] else 'F'
        tag = 'PASS' if res['overall_pass'] else 'FAIL'
        fh.write(col.format(
            mname, f'{res["profile_distance"]:.3f}',
            pf('M1'), pf('M2'), pf('M3'), pf('M4'),
            pf('M5'), pf('M6'), pf('M7'), pf('M8'),
            tag,
        ))

    fh.write('-' * 72 + '\n\n')

    # Per-model detail block
    fh.write('Per-model metric detail (mean +/- std across 30 runs):\n')
    fh.write('=' * 72 + '\n')
    for mname, res in all_results.items():
        mx = res['metrics']
        fh.write(f'\n{mname}  [{("PASS" if res["overall_pass"] else "FAIL")}]'
                 f'  profile_dist={res["profile_distance"]:.4f}\n')
        fh.write(f'  M1  slope {mx["M1"]["slope_mean"]:+.4f} +/- {mx["M1"]["slope_std"]:.4f}'
                 f'  R2 {mx["M1"]["r2_mean"]:.4f} +/- {mx["M1"]["r2_std"]:.4f}'
                 f'  [{("P" if mx["M1"]["pass"] else "F")}]\n')
        fh.write(f'  M2  char_H1 {mx["M2"]["H1_mean"]:.4f} +/- {mx["M2"]["H1_std"]:.4f}'
                 f'  [{("P" if mx["M2"]["pass"] else "F")}]\n')
        fh.write(f'  M3  word_H1 {mx["M3"]["H1_mean"]:.4f} +/- {mx["M3"]["H1_std"]:.4f}'
                 f'  [{("P" if mx["M3"]["pass"] else "F")}]\n')
        fh.write(f'  M4  STTR {mx["M4"]["sttr_mean"]:.4f} +/- {mx["M4"]["sttr_std"]:.4f}'
                 f'  [{("P" if mx["M4"]["pass"] else "F")}]\n')
        fh.write(f'  M5  KS_stat {mx["M5"]["ks_stat_mean"]:.4f} +/- {mx["M5"]["ks_stat_std"]:.4f}'
                 f'  p={mx["M5"]["ks_p_mean"]:.4f} +/- {mx["M5"]["ks_p_std"]:.4f}'
                 f'  [{("P" if mx["M5"]["pass"] else "F")}]\n')
        fh.write(f'  M6  nPMI {mx["M6"]["npmi_mean"]:.4f} +/- {mx["M6"]["npmi_std"]:.4f}'
                 f'  [{("P" if mx["M6"]["pass"] else "F")}]\n')
        fh.write(f'  M7  JS_MAD {mx["M7"]["js_mad_mean"]:.4f} +/- {mx["M7"]["js_mad_std"]:.4f}'
                 f'  [{("P" if mx["M7"]["pass"] else "F")}]\n')
        fh.write(f'  M8  delta_acc {mx["M8"]["delta_acc_mean"]:+.4f} +/- {mx["M8"]["delta_acc_std"]:.4f}'
                 f'  [{("P" if mx["M8"]["pass"] else "F")}]\n')

    # T* identification
    fh.write('\n' + '=' * 72 + '\n')
    first_pass = [m for m, r in all_results.items() if r['overall_pass']]
    if first_pass:
        fh.write(f'T* (first overall-passing model): {first_pass[0]}\n')
        fh.write(f'  n_metrics_passed: {all_results[first_pass[0]]["n_metrics_passed"]}/8\n')
        fh.write(f'  profile_distance: {all_results[first_pass[0]]["profile_distance"]:.4f}\n')
    else:
        n_models = len(all_results)
        best = min(all_results.items(), key=lambda x: x[1]['profile_distance'])
        fh.write('No model passed all 8 criteria in the tested range.\n')
        fh.write(f'Best model (lowest profile_dist): {best[0]}'
                 f'  ({best[1]["n_metrics_passed"]}/8 passed,'
                 f'  dist={best[1]["profile_distance"]:.4f})\n')

print(f'Summary saved -> {txt_path}')

# ---------------------------------------------------------------------------
# Final console summary
# ---------------------------------------------------------------------------
print('\n' + '=' * 60)
print('FINAL SUMMARY')
print('=' * 60)
total   = len(all_results)
n_full  = sum(1 for r in all_results.values() if r['overall_pass'])
print(f'Models evaluated : {total}')
print(f'Full STT pass    : {n_full}/{total}')

first_pass = [m for m, r in all_results.items() if r['overall_pass']]
if first_pass:
    print(f'T* candidate     : {first_pass[0]}')
else:
    best = min(all_results.items(), key=lambda x: x[1]['profile_distance'])
    print(f'Best (no full pass): {best[0]}  '
          f'{best[1]["n_metrics_passed"]}/8 metrics  '
          f'dist={best[1]["profile_distance"]:.3f}')
