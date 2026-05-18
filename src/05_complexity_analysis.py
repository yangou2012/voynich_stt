"""
Step 5: Minimum Complexity Analysis
Reads stt_battery_results.json and performs the minimum-complexity analysis:
  - Normalizes profile_distance for each model
  - Maps models to their parameter-count proxies
  - Identifies T* (lowest-complexity model passing all 8 STT criteria)
  - Produces complexity_curve.png (profile_distance vs log10 complexity)
  - Saves complexity_analysis.json and prints a narrative summary

Outputs:
  figures/complexity_curve.png
  results/complexity_analysis.json
"""

import sys, os, json, math, pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')             # non-interactive backend for server/script use
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'shared'))

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CORPUS_PKL   = Path('data/processed/corpus/IT.pkl')
BATTERY_JSON = Path('results/stt_battery_results.json')
FIGURES_DIR  = Path('figures')
RESULTS_DIR  = Path('results')
FIGURES_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Load STT battery results
# ---------------------------------------------------------------------------
if not BATTERY_JSON.exists():
    raise FileNotFoundError(
        f'Battery results not found: {BATTERY_JSON}\n'
        'Run 04_stt_battery.py first.'
    )

with open(BATTERY_JSON, 'r', encoding='utf-8') as fh:
    battery = json.load(fh)

print(f'Loaded battery results for {len(battery)} models.')

# ---------------------------------------------------------------------------
# Load corpus to get vocabulary size V (used in complexity formulas)
# ---------------------------------------------------------------------------
with open(CORPUS_PKL, 'rb') as fh:
    corpus = pickle.load(fh)

V = len(set(corpus['all_words']))
print(f'Voynich vocabulary size V = {V:,}')

# ---------------------------------------------------------------------------
# Tolerance values used to normalize deviations into profile_distance.
# These match the acceptance boundaries defined in the STT protocol.
# A sub-metric distance of 1.0 means the model is exactly at the threshold.
# ---------------------------------------------------------------------------
TOL = {
    'M1_slope': 0.10,   # |slope_syn - slope_voy| < 0.10
    'M1_r2':    0.05,   # |R2_syn    - R2_voy|    < 0.05
    'M2_H1':    0.10,   # |char_H1 diff|          < 0.10
    'M3_H1':    0.10,   # |word_H1 diff|          < 0.10
    'M4_sttr':  0.02,   # |STTR diff|             < 0.02
    'M5_ks':    0.05,   # KS stat / 0.05  (D=0 ideal; p>0.05 passes)
    'M6_npmi':  0.02,   # |nPMI diff|             < 0.02
    'M7_mad':   0.05,   # JS matrix MAD           < 0.05
    'M8_delta': 0.05,   # accuracy drop           < 0.05
}

# ---------------------------------------------------------------------------
# Profile-distance computation
# Formula: mean of (|metric_mean - voynich_value| / tolerance) across
# all 9 sub-metrics (M1 contributes two: slope and R2).
# A profile_distance < 1.0 does NOT imply overall pass (each criterion must
# individually be met); it is a continuous proximity measure.
# ---------------------------------------------------------------------------

def compute_profile_distance(model_res):
    """
    Compute the standardized profile distance from the stored battery results.

    Returns a float. All 9 sub-metric distances are averaged equally.
    """
    mx = model_res['metrics']

    d = [
        # M1 -- Zipf
        abs(mx['M1']['slope_mean'] - mx['M1']['voynich_slope']) / TOL['M1_slope'],
        abs(mx['M1']['r2_mean']    - mx['M1']['voynich_r2'])    / TOL['M1_r2'],
        # M2 -- char entropy
        abs(mx['M2']['H1_mean'] - mx['M2']['voynich_H1'])       / TOL['M2_H1'],
        # M3 -- word entropy
        abs(mx['M3']['H1_mean'] - mx['M3']['voynich_H1'])       / TOL['M3_H1'],
        # M4 -- STTR
        abs(mx['M4']['sttr_mean'] - mx['M4']['voynich_sttr'])   / TOL['M4_sttr'],
        # M5 -- KS stat (ideal = 0; normalised by threshold value)
        mx['M5']['ks_stat_mean']                                 / TOL['M5_ks'],
        # M6 -- nPMI
        abs(mx['M6']['npmi_mean'] - mx['M6']['voynich_npmi'])   / TOL['M6_npmi'],
        # M7 -- JS matrix MAD
        mx['M7']['js_mad_mean']                                  / TOL['M7_mad'],
        # M8 -- accuracy drop
        abs(mx['M8']['delta_acc_mean'])                          / TOL['M8_delta'],
    ]
    return float(np.mean(d))

# ---------------------------------------------------------------------------
# Model complexity (parameter-count proxies)
#
# L0  : trivial -- 1 free parameter (none, really)
# L1  : unigram -- V independent probability entries
# L2  : Cardan grille -- 200 fragment table entries
# L3  : char Markov order k -- V * 26^k  (V normalises for vocab-level
#       diversity; 26 = alphabet size used in the Voynich EVA encoding)
# L4  : word Markov order k -- V * V^k = V^(k+1)
# L5  : 2-state HMM -- 2*(V+2)  (V emission probs per state, 2 state probs,
#       and 2 initial probs; transitions are 2x2 = 4 extra, absorbed here)
# L6  : LSTM (single layer, hidden dim 256, vocab V):
#         input gate + forget gate + cell gate + output gate, each 256x256
#         (hidden->hidden) + 256xV (hidden->vocab) = 4*256*256 + 256*V
# L7  : GPT-2 small (124 M params, standard value)
#
# If L6/L7 use different architectures the config entry can be overridden.
# ---------------------------------------------------------------------------
COMPLEXITY = {
    'L0_uniform':           1,
    'L1_unigram':           V,
    'L2_cardan':            200,
    'L3_markov_char_O1':    V * (26 ** 1),
    'L3_markov_char_O2':    V * (26 ** 2),
    'L3_markov_char_O3':    V * (26 ** 3),
    'L3_markov_char_O4':    V * (26 ** 4),
    'L3_markov_char_O5':    V * (26 ** 5),
    'L4_markov_word_O1':    V ** 2,
    'L4_markov_word_O2':    V ** 3,
    'L4_markov_word_O3':    V ** 4,
    'L5_hmm':               2 * (V + 2),
    'L6_lstm':              4 * 256 * 256 + 256 * V,
    'L7_gpt2':              124_000_000,      # GPT-2 small default
}

# L8: Section-stratified bigram sampler — complexity = sum_s(V_s^2).
# Load from metadata written by 03d_generate_L8.py if available; otherwise
# compute directly from corpus records.
_l8_meta = Path('models/L8_meta.json')
if _l8_meta.exists():
    try:
        with open(_l8_meta, 'r', encoding='utf-8') as _fh:
            _meta = json.load(_fh)
        COMPLEXITY['L8_section_bigram']  = int(_meta['complexity'])
        COMPLEXITY['L8b_section_interp'] = int(_meta['complexity'])
        COMPLEXITY['L8c_equal_interp']   = int(_meta['complexity'])
        COMPLEXITY['L8d_interp_smooth']  = int(_meta['complexity'])
        print(f'L8/L8b/L8c/L8d complexity loaded: {COMPLEXITY["L8_section_bigram"]:,}')
    except Exception as _exc:
        print(f'Could not read L8 metadata ({_exc}), computing from corpus')
        _sw = defaultdict(list)
        for _rec in corpus['records']:
            _sw[_rec['section']].extend(_rec['words'])
        _c = sum(len(set(_sw[s])) ** 2 for s in _sw)
        COMPLEXITY['L8_section_bigram']  = _c
        COMPLEXITY['L8b_section_interp'] = _c
        COMPLEXITY['L8c_equal_interp']   = _c
        COMPLEXITY['L8d_interp_smooth']  = _c
        print(f'L8/L8b/L8c/L8d complexity computed: {_c:,}')
else:
    # Compute on the fly from corpus records
    _sw = defaultdict(list)
    for _rec in corpus['records']:
        _sw[_rec['section']].extend(_rec['words'])
    _c = sum(len(set(_sw[s])) ** 2 for s in _sw)
    COMPLEXITY['L8_section_bigram']  = _c
    COMPLEXITY['L8b_section_interp'] = _c
    COMPLEXITY['L8c_equal_interp']   = _c
    COMPLEXITY['L8d_interp_smooth']  = _c
    print(f'L8/L8b/L8c/L8d complexity computed: {_c:,}')

# ---------------------------------------------------------------------------
# Optional: override L7 complexity from a saved model config if present
# ---------------------------------------------------------------------------
_l7_config = Path('models/l7_gpt2_config.json')
if _l7_config.exists():
    try:
        with open(_l7_config, 'r', encoding='utf-8') as fh:
            cfg = json.load(fh)
        # Config may store 'n_params' directly, or we estimate from GPT-2 dimensions
        if 'n_params' in cfg:
            COMPLEXITY['L7_gpt2'] = int(cfg['n_params'])
            print(f'L7 complexity overridden from config: {COMPLEXITY["L7_gpt2"]:,}')
        elif all(k in cfg for k in ('n_layer', 'n_head', 'n_embd', 'vocab_size')):
            nl, nh, ne, nv = (cfg['n_layer'], cfg['n_head'],
                              cfg['n_embd'],  cfg['vocab_size'])
            # approximate: embedding + n_layer * (attn + ffn) + lm_head
            n_params = (nv * ne                         # token embedding
                        + nl * (4 * ne * ne + 4 * ne)   # attn (Q K V O projections)
                        + nl * (2 * 4 * ne * ne)         # FFN (2-layer MLP with 4x)
                        + nv * ne)                       # lm_head (weight tying)
            COMPLEXITY['L7_gpt2'] = n_params
            print(f'L7 complexity estimated from config: {n_params:,}')
    except Exception as exc:
        print(f'Could not read L7 config ({exc}), using default 124M')

# ---------------------------------------------------------------------------
# Compute per-model analysis
# ---------------------------------------------------------------------------
analysis      = {}
skipped       = []

print('\n' + '=' * 75)
print(f'{"Model":<30} {"log10(C)":>9}  {"profile_dist":>13}  {"n_pass":>7}  {"Result":>7}')
print('-' * 75)

for model_name, model_res in battery.items():
    # Look up complexity; try case-insensitive fallback
    complexity = COMPLEXITY.get(model_name)
    if complexity is None:
        # Attempt partial-match (e.g. 'L7_gpt2_small' -> 'L7_gpt2')
        matches = [k for k in COMPLEXITY if k.lower() in model_name.lower()
                   or model_name.lower() in k.lower()]
        if matches:
            complexity = COMPLEXITY[matches[0]]
            print(f'  NOTE: mapped "{model_name}" -> "{matches[0]}" for complexity')
        else:
            print(f'  WARNING: no complexity entry for "{model_name}", skipping')
            skipped.append(model_name)
            continue

    log10_c      = math.log10(max(complexity, 1))
    profile_dist = compute_profile_distance(model_res)
    n_pass       = model_res['n_metrics_passed']
    overall_pass = model_res['overall_pass']

    analysis[model_name] = {
        'complexity':          complexity,
        'log10_complexity':    round(log10_c, 6),
        'profile_distance':    round(profile_dist, 6),
        'n_metrics_passed':    n_pass,
        'overall_pass':        overall_pass,
        # Store per-metric pass flags for annotation
        'metric_passes': {
            m: model_res['metrics'][m]['pass']
            for m in model_res['metrics']
        },
    }

    status = 'PASS' if overall_pass else 'FAIL'
    print(f'{model_name:<30} {log10_c:>9.2f}  {profile_dist:>13.4f}  {n_pass:>7}  {status:>7}')

print('-' * 75)

if skipped:
    print(f'Skipped (no complexity mapping): {skipped}')

# ---------------------------------------------------------------------------
# Identify T* = lowest-complexity model that passes the full STT battery
# ---------------------------------------------------------------------------
sorted_models = sorted(analysis.items(), key=lambda x: x[1]['complexity'])

T_star      = None
T_star_data = None
for mname, data in sorted_models:
    if data['overall_pass']:
        T_star      = mname
        T_star_data = data
        break

# Also find the model with the lowest profile_distance regardless of pass
best_model = min(analysis.items(), key=lambda x: x[1]['profile_distance'])

print(f'\nT* (minimum-complexity full pass): '
      f'{T_star if T_star else "not found in tested range"}')
print(f'Most Voynich-like (min profile_dist): '
      f'{best_model[0]}  dist={best_model[1]["profile_distance"]:.4f}')

# ---------------------------------------------------------------------------
# Plot: profile_distance vs log10(complexity)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 7))

# Sort by complexity for a clean x-axis order (but plot as scatter, not line)
plot_order = sorted(analysis.items(), key=lambda x: x[1]['complexity'])

for mname, data in plot_order:
    x            = data['log10_complexity']
    y            = data['profile_distance']
    n_pass       = data['n_metrics_passed']
    overall      = data['overall_pass']

    color  = '#2ca02c' if overall else '#d62728'   # green / red
    size   = 80 + n_pass * 35     # larger circle = more metrics passed (max 8)
    zorder = 4 if overall else 3

    ax.scatter(x, y, c=color, s=size, alpha=0.80,
               edgecolors='black', linewidth=0.6, zorder=zorder)

    # Short label: strip repetitive prefixes for readability
    label = (mname
             .replace('_markov_char', '')
             .replace('_markov_word', '')
             .replace('_uniform', '')
             .replace('_unigram', '')
             .replace('_cardan', ''))
    ax.annotate(label, (x, y),
                textcoords='offset points', xytext=(7, 4),
                fontsize=7, color='#333333')

# Horizontal threshold line at profile_distance = 1.0
ax.axhline(y=1.0, color='steelblue', linestyle='--', linewidth=1.5,
           label='Acceptance threshold (profile_dist = 1.0)', zorder=2)

# Vertical line and star marker at T*
if T_star and T_star_data:
    tx = T_star_data['log10_complexity']
    ty = T_star_data['profile_distance']
    ax.axvline(x=tx, color='#2ca02c', linestyle=':', linewidth=1.5,
               label=f'T* = {T_star}  (log10_C = {tx:.1f})', zorder=2)
    ax.scatter(tx, ty, c='#2ca02c', s=350, marker='*',
               edgecolors='darkgreen', linewidth=1.2, zorder=5,
               label='_nolegend_')

# Legend
red_p   = mpatches.Patch(facecolor='#d62728', edgecolor='black', label='Fails full STT (>=1 metric fails)')
green_p = mpatches.Patch(facecolor='#2ca02c', edgecolor='black', label='Passes full STT (all 8 metrics)')
handles, labels = ax.get_legend_handles_labels()
handles = handles + [red_p, green_p]
labels  = labels  + [red_p.get_label(), green_p.get_label()]
ax.legend(handles=handles, labels=labels, loc='upper right', fontsize=8,
          framealpha=0.9)

# Size-legend note
ax.text(0.01, 0.02,
        'Circle size proportional to number of STT metrics passed (max 8)',
        transform=ax.transAxes, fontsize=7.5, color='gray')

ax.set_xlabel('log$_{10}$(Model Complexity)  [parameter-count proxy]', fontsize=11)
ax.set_ylabel('Profile Distance  [lower = more Voynich-like]',         fontsize=11)
ax.set_title(
    'Minimum Description Complexity Analysis\n'
    'Voynich Manuscript -- Statistical Turing Test Battery',
    fontsize=12,
)
ax.grid(True, alpha=0.30, linestyle='-')
ax.set_xlim(left=-0.5)

plt.tight_layout()
fig_path = FIGURES_DIR / 'complexity_curve.png'
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'\nFigure saved -> {fig_path}')

# ---------------------------------------------------------------------------
# Save analysis JSON
# ---------------------------------------------------------------------------
analysis_out = {
    'meta': {
        'V_vocab_size':       V,
        'n_models_evaluated': len(analysis),
        'n_models_skipped':   len(skipped),
        'skipped_models':     skipped,
        'tolerances':         TOL,
    },
    'T_star': {
        'model_name':       T_star,
        'complexity':       T_star_data['complexity']      if T_star_data else None,
        'log10_complexity': T_star_data['log10_complexity'] if T_star_data else None,
        'profile_distance': T_star_data['profile_distance'] if T_star_data else None,
    },
    'best_profile_model': {
        'model_name':       best_model[0],
        'profile_distance': best_model[1]['profile_distance'],
        'n_metrics_passed': best_model[1]['n_metrics_passed'],
    },
    'models': analysis,
}

json_path = RESULTS_DIR / 'complexity_analysis.json'
with open(json_path, 'w', encoding='utf-8') as fh:
    json.dump(analysis_out, fh, indent=2)
print(f'Analysis JSON saved -> {json_path}')

# ---------------------------------------------------------------------------
# Narrative summary
# ---------------------------------------------------------------------------
n_models      = len(analysis)
n_passed_full = sum(1 for d in analysis.values() if d['overall_pass'])
n_failed      = n_models - n_passed_full

print('\n' + '=' * 65)
print('NARRATIVE SUMMARY')
print('=' * 65)

print(f'\nModels evaluated   : {n_models}')
print(f'Full STT pass      : {n_passed_full}  ({n_failed} fail)')
print(f'Most Voynich-like  : {best_model[0]}'
      f'  (profile_dist = {best_model[1]["profile_distance"]:.4f},'
      f'  {best_model[1]["n_metrics_passed"]}/8 metrics passed)')

# Ordered list from simplest to most complex
print('\nModels by complexity (simplest first):')
for mname, data in sorted_models:
    tag  = 'PASS' if data['overall_pass'] else f'{data["n_metrics_passed"]}/8'
    print(f'  {mname:<30}  log10_C={data["log10_complexity"]:6.2f}'
          f'  dist={data["profile_distance"]:6.3f}  [{tag}]')

print()
if T_star and T_star_data:
    c   = T_star_data['complexity']
    l10 = T_star_data['log10_complexity']
    d   = T_star_data['profile_distance']
    print(f'T* = {T_star}')
    print(f'  Complexity proxy : {c:,} parameters  (log10 = {l10:.2f})')
    print(f'  Profile distance : {d:.4f}')
    print()
    print('Interpretation:')
    print(f'  A generative model requires at least ~{c:,} effective parameters')
    print(f'  ({l10:.1f} orders of magnitude) to produce text that is')
    print('  statistically indistinguishable from the Voynich Manuscript')
    print('  across all 8 STT criteria simultaneously.')
    print()
    # Comment on the nature of T*
    if 'L3' in T_star:
        print('  T* is a character-level Markov chain, suggesting that')
        print('  local character-transition statistics are the dominant')
        print('  structural constraint for Voynich-like text generation.')
    elif 'L4' in T_star:
        print('  T* is a word-level Markov chain, suggesting that')
        print('  word co-occurrence patterns (not just character transitions)')
        print('  are necessary to replicate all Voynich statistics.')
    elif 'L5' in T_star:
        print('  T* is the 2-state HMM, suggesting latent-state structure')
        print('  is required to satisfy the full STT battery.')
    elif 'L6' in T_star or 'L7' in T_star:
        print('  T* is a neural model, suggesting that Voynich statistics')
        print('  require deep sequence modelling beyond n-gram approximations.')
    elif 'L8' in T_star:
        print('  T* is the section-stratified constrained sampler, suggesting')
        print('  that explicit positional vocabulary structure — not deeper')
        print('  sequence modelling — is the key ingredient for Voynich-like text.')
else:
    print('T* not identified: no model in the tested range (L0-L7) passed')
    print('the full 8-metric STT battery.')
    print()
    print('Interpretation:')
    print('  The statistical properties of the Voynich Manuscript cannot be')
    print('  fully replicated by any of the model families tested here.')
    print('  This may indicate:')
    print('    (a) T* lies beyond the GPT-2 scale (~10^8 parameters), or')
    print('    (b) the generative mechanism underlying the manuscript is')
    print('        qualitatively different from the model families tested, or')
    print('    (c) one or more acceptance thresholds are too strict and should')
    print('        be revisited in the sensitivity analysis (ZL3b / RF1b).')

print()
print(f'Figure : {fig_path}')
print(f'JSON   : {json_path}')
print('=' * 65)
