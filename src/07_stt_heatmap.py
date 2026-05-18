"""
Generate STT battery heatmap: pass/fail per metric per model level.
"""

import json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BATTERY_JSON = Path('results/stt_battery_results.json')
FIGURES_DIR  = Path('figures')
FIGURES_DIR.mkdir(exist_ok=True)

with open(BATTERY_JSON) as f:
    battery = json.load(f)

# Ordered model list
MODEL_ORDER = [
    'L0_uniform', 'L1_unigram', 'L2_cardan',
    'L3_markov_char_O1', 'L3_markov_char_O2', 'L3_markov_char_O3',
    'L3_markov_char_O4', 'L3_markov_char_O5',
    'L4_markov_word_O1', 'L4_markov_word_O2', 'L4_markov_word_O3',
    'L5_hmm',
]
# Add L6/L7 if present
for k in ['L6_lstm', 'L7_gpt2']:
    if k in battery:
        MODEL_ORDER.append(k)

models = [m for m in MODEL_ORDER if m in battery]
metrics = ['M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8']
metric_labels = [
    'M1\nZipf', 'M2\nChar-H1', 'M3\nWord-H1', 'M4\nSTTR',
    'M5\nWord-len', 'M6\nnPMI', 'M7\nJS-sect', 'M8\nCurrier',
]

# Build pass matrix and profile_distance for each model
pass_matrix = np.zeros((len(models), len(metrics)))
dist_vals   = []
n_pass_vals = []
for i, m in enumerate(models):
    res = battery[m]
    for j, metric in enumerate(metrics):
        pass_matrix[i, j] = 1.0 if res['metrics'][metric]['pass'] else 0.0
    dist_vals.append(res['profile_distance'])
    n_pass_vals.append(res['n_metrics_passed'])

# Short display names
def short_name(m):
    return (m.replace('_markov_char_', ' Char-Markov O')
             .replace('_markov_word_', ' Word-Markov O')
             .replace('_uniform', '-Uniform')
             .replace('_unigram', '-Unigram')
             .replace('_cardan',  '-Cardan')
             .replace('_hmm', '-HMM')
             .replace('_lstm', '-LSTM')
             .replace('_gpt2', '-GPT2')
             .replace('L', 'L'))

model_labels = [short_name(m) for m in models]

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                               gridspec_kw={'width_ratios': [5, 1.2]})

# Left panel: heatmap
cmap = plt.cm.RdYlGn
im = ax.imshow(pass_matrix, cmap=cmap, aspect='auto', vmin=0, vmax=1)
ax.set_xticks(range(len(metrics)))
ax.set_xticklabels(metric_labels, fontsize=9)
ax.set_yticks(range(len(models)))
ax.set_yticklabels(model_labels, fontsize=8)
ax.set_xlabel('STT Metric', fontsize=10)
ax.set_ylabel('Generative Model', fontsize=10)
ax.set_title('Statistical Turing Test Battery\nPass (green) / Fail (red) per Model × Metric', fontsize=11)

# Annotate cells
for i in range(len(models)):
    for j in range(len(metrics)):
        sym = '✓' if pass_matrix[i, j] else '✗'
        color = 'white' if pass_matrix[i, j] == 0 else 'black'
        ax.text(j, i, sym, ha='center', va='center', fontsize=10, color=color)

# Right panel: profile distance bar chart
colors = ['#d62728' if p < 8 else '#2ca02c' for p in n_pass_vals]
ax2.barh(range(len(models)), dist_vals, color=colors, edgecolor='gray', linewidth=0.5)
ax2.axvline(x=1.0, color='steelblue', linestyle='--', linewidth=1.5, label='Threshold (1.0)')
ax2.set_yticks(range(len(models)))
ax2.set_yticklabels([])
ax2.set_xlabel('Profile Distance', fontsize=9)
ax2.set_title('Profile\nDistance', fontsize=10)
ax2.set_xlim(0, max(dist_vals) * 1.1)
ax2.legend(fontsize=7, loc='lower right')

# Annotate pass count
for i, (d, n) in enumerate(zip(dist_vals, n_pass_vals)):
    ax2.text(d + 0.05, i, f'{n}/8', va='center', fontsize=7.5)

plt.suptitle('Voynich Manuscript — STT Battery Results (L0–L5)', fontsize=12)
plt.tight_layout()
fig.savefig(FIGURES_DIR / 'stt_battery_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved -> {FIGURES_DIR}/stt_battery_heatmap.png')
