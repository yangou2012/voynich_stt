"""
supplementary: sensitivity analysis comparison figure and
word-length distributions across models.
"""

import json, pickle
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS  = Path('results')
FIGURES  = Path('figures')
FIGURES.mkdir(exist_ok=True)

# ─── Figure 1: Sensitivity analysis bar chart ─────────────────────────────────

with open(RESULTS / 'sensitivity_analysis.json') as f:
    sens = json.load(f)

metrics = {
    'M1_slope':          'Zipf slope',
    'M1_r2':             'Zipf R²',
    'M2_char_H1':        'Char entropy H1',
    'M3_word_H1':        'Word entropy H1',
    'M4_sttr':           'STTR',
    'M6_npmi':           'nPMI mean',
    'M7_js_mean_offdiag':'JS divergence (mean)',
    'M8_currier_acc':    'Currier A/B acc.',
}

corpora = list(sens.keys())
colors  = ['#1f77b4', '#ff7f0e', '#2ca02c']
x       = np.arange(len(metrics))
width   = 0.25

fig, ax = plt.subplots(figsize=(14, 6))
for i, (corp, col) in enumerate(zip(corpora, colors)):
    vals = [sens[corp][m] for m in metrics]
    ax.bar(x + i*width, vals, width, label=corp, color=col, alpha=0.8, edgecolor='gray')

ax.set_xticks(x + width)
ax.set_xticklabels(list(metrics.values()), rotation=20, ha='right', fontsize=9)
ax.set_ylabel('Metric value', fontsize=10)
ax.set_title('Baseline STT Metrics Across Three EVA Transcription Versions\n'
             '(IT = Takahashi, ZL3b = Zandbergen, RF1b = Reference)', fontsize=11)
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
fig.savefig(FIGURES / 'sensitivity_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved sensitivity_comparison.png')

# ─── Figure 2: Word-length distribution for best L0-L5 models ─────────────────

with open('models/generated_L0_L5.pkl', 'rb') as f:
    gen_data = pickle.load(f)

with open('data/processed/corpus/IT.pkl', 'rb') as f:
    corpus = pickle.load(f)

voy_words = corpus['all_words']
max_len = 16

def len_dist(word_list, max_l=max_len):
    lengths = [len(w) for w in word_list]
    total = len(lengths)
    return [lengths.count(l) / total for l in range(1, max_l+1)]

voy_dist = len_dist(voy_words)

# Select representative models + best char Markov
models_to_plot = {
    'Voynich IT (target)': voy_words,
    'L0 Uniform (run 0)':  gen_data['L0_uniform'][0],
    'L1 Unigram (run 0)':  gen_data['L1_unigram'][0],
    'L3 CharMarkov-O4 (run 0)': gen_data['L3_markov_char_O4'][0],
    'L4 WordMarkov-O1 (run 0)': gen_data['L4_markov_word_O1'][0],
    'L5 HMM (run 0)':      gen_data['L5_hmm'][0],
}

fig, ax = plt.subplots(figsize=(12, 6))
styles = ['-', '--', ':', '-.', '-', '--']
colors2 = ['black', '#d62728', '#ff7f0e', '#2ca02c', '#1f77b4', '#9467bd']
xs = range(1, max_len+1)

for (label, words), ls, col in zip(models_to_plot.items(), styles, colors2):
    dist = len_dist(words)
    lw = 2.5 if 'Voynich' in label else 1.5
    ax.plot(xs, dist, ls=ls, color=col, lw=lw, label=label, marker='o', ms=4)

ax.set_xlabel('Word length (characters)', fontsize=11)
ax.set_ylabel('Proportion', fontsize=11)
ax.set_title('Word Length Distributions: Voynich vs. Generated Corpora', fontsize=12)
ax.legend(fontsize=9, loc='upper right')
ax.grid(alpha=0.3)
ax.set_xlim(1, max_len)
plt.tight_layout()
fig.savefig(FIGURES / 'word_length_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved word_length_distributions.png')

# ─── Figure 3: Profile distance trend across char Markov orders ───────────────

with open(RESULTS / 'stt_battery_results.json') as f:
    battery = json.load(f)

char_markov_models = ['L3_markov_char_O1', 'L3_markov_char_O2',
                      'L3_markov_char_O3', 'L3_markov_char_O4', 'L3_markov_char_O5']
orders = [1, 2, 3, 4, 5]
dists  = [battery[m]['profile_distance'] for m in char_markov_models]
n_pass = [battery[m]['n_metrics_passed'] for m in char_markov_models]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(orders, dists, 'o-', color='#1f77b4', lw=2, ms=8)
for o, d, n in zip(orders, dists, n_pass):
    ax.annotate(f'{n}/8', (o, d), textcoords='offset points', xytext=(8, 4),
                fontsize=9, color='#d62728' if n < 8 else '#2ca02c')
ax.axhline(y=1.0, color='steelblue', ls='--', lw=1.5, label='Acceptance threshold')
ax.set_xlabel('Character Markov order', fontsize=11)
ax.set_ylabel('Profile distance', fontsize=11)
ax.set_title('Profile Distance vs. Markov Order\nCharacter-level Markov chains', fontsize=11)
ax.set_xticks(orders)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(FIGURES / 'charmarkov_profile_trend.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved charmarkov_profile_trend.png')
