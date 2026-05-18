"""
Zipf law comparison figure — Voynich vs best generative models.
"""

import pickle, json
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

MODELS_DIR  = Path('models')
CORPUS_PKL  = Path('data/processed/corpus/IT.pkl')
FIGURES_DIR = Path('figures')
FIGURES_DIR.mkdir(exist_ok=True)

with open(CORPUS_PKL, 'rb') as f:
    corpus = pickle.load(f)
voy_words = corpus['all_words']

with open(MODELS_DIR / 'generated_L0_L5.pkl', 'rb') as f:
    gen_data = pickle.load(f)

def zipf_data(word_list):
    freq = Counter(word_list)
    sorted_freq = sorted(freq.values(), reverse=True)
    ranks = np.arange(1, len(sorted_freq) + 1)
    return np.log10(ranks), np.log10(sorted_freq)

# Models to compare
to_plot = {
    'Voynich IT': voy_words,
    'L0 Uniform (run 0)': gen_data['L0_uniform'][0],
    'L1 Unigram (run 0)': gen_data['L1_unigram'][0],
    'L3 Char-Markov O4 (run 0)': gen_data['L3_markov_char_O4'][0],
    'L4 Word-Markov O1 (run 0)': gen_data['L4_markov_word_O1'][0],
}

styles = [
    {'color': 'black',    'lw': 2.5, 'ls': '-',  'zorder': 5},
    {'color': '#d62728',  'lw': 1.5, 'ls': '--', 'zorder': 3},
    {'color': '#ff7f0e',  'lw': 1.5, 'ls': ':',  'zorder': 3},
    {'color': '#2ca02c',  'lw': 2.0, 'ls': '-.',  'zorder': 4},
    {'color': '#1f77b4',  'lw': 1.5, 'ls': '--', 'zorder': 3},
]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: log-log Zipf plot
ax = axes[0]
for (label, words), sty in zip(to_plot.items(), styles):
    log_ranks, log_freqs = zipf_data(words)
    ax.plot(log_ranks, log_freqs, label=label, **sty)

ax.set_xlabel('log₁₀(Rank)', fontsize=11)
ax.set_ylabel('log₁₀(Frequency)', fontsize=11)
ax.set_title("Zipf's Law — Voynich vs. Generated Corpora", fontsize=11)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Right: Zipf slope comparison
with open('results/stt_battery_results.json') as f:
    battery = json.load(f)

model_order = [
    'L0_uniform', 'L1_unigram', 'L2_cardan',
    'L3_markov_char_O1', 'L3_markov_char_O2', 'L3_markov_char_O3',
    'L3_markov_char_O4', 'L3_markov_char_O5',
    'L4_markov_word_O1', 'L4_markov_word_O2', 'L4_markov_word_O3',
    'L5_hmm',
]
models = [m for m in model_order if m in battery]

slopes = [battery[m]['metrics']['M1']['slope_mean'] for m in models]
slope_stds = [battery[m]['metrics']['M1']['slope_std'] for m in models]
voy_slope = battery[models[0]]['metrics']['M1']['voynich_slope']

short = lambda m: (m.replace('_markov_char_', '-ChMkv-O').replace('_markov_word_', '-WdMkv-O')
                    .replace('_uniform', '-Unif').replace('_unigram', '-Uni').replace('_cardan', '-Card')
                    .replace('_hmm', '-HMM').replace('L', 'L'))

ax2 = axes[1]
x = np.arange(len(models))
colors = ['#2ca02c' if abs(s - voy_slope) < 0.10 else '#d62728' for s in slopes]
ax2.bar(x, slopes, yerr=slope_stds, color=colors, edgecolor='gray',
        width=0.6, capsize=3, alpha=0.8)
ax2.axhline(voy_slope, color='black', lw=2, ls='--', label=f'Voynich slope = {voy_slope:.3f}')
ax2.axhline(voy_slope + 0.10, color='black', lw=1, ls=':', alpha=0.5)
ax2.axhline(voy_slope - 0.10, color='black', lw=1, ls=':', alpha=0.5, label='±0.10 tolerance')
ax2.set_xticks(x)
ax2.set_xticklabels([short(m) for m in models], rotation=40, ha='right', fontsize=7.5)
ax2.set_ylabel('Zipf slope (mean ± std over 30 runs)', fontsize=10)
ax2.set_title('M1: Zipf Slope per Model\n(green = within ±0.10 of Voynich)', fontsize=10)
ax2.legend(fontsize=8)
ax2.grid(axis='y', alpha=0.3)

plt.suptitle("Zipf Law Analysis", fontsize=12)
plt.tight_layout()
fig.savefig(FIGURES_DIR / 'zipf_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved zipf_comparison.png')
