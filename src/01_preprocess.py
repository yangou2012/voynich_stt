"""
Step 1: Corpus Preprocessing
Parses EVA corpus, segments into sections, saves processed data.
"""

import sys, os, json, pickle
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'shared'))
from corpus_utils import parse_ivtff, records_to_wordlist

DATA_RAW  = Path('data/raw/eva_corpus')
DATA_PROC = Path('data/processed/corpus')
DATA_PROC.mkdir(parents=True, exist_ok=True)

CORPUS_FILE = DATA_RAW / 'IT2a_takahashi.txt'
ALT_FILES   = [DATA_RAW / 'ZL3b_zandbergen.txt', DATA_RAW / 'RF1b_reference_basic.txt']

def preprocess(filepath, label):
    print(f'\n=== Preprocessing: {label} ===')
    records = parse_ivtff(filepath)
    print(f'  Total line-records parsed: {len(records)}')

    all_words = records_to_wordlist(records)
    print(f'  Total word tokens: {len(all_words):,}')
    print(f'  Unique word types: {len(set(all_words)):,}')

    # Per-section stats
    sections = ['Herbal', 'Astronomical', 'Biological', 'Pharmaceutical', 'Recipes']
    section_words = {}
    for sec in sections:
        w = records_to_wordlist(records, section=sec)
        section_words[sec] = w
        print(f'  {sec}: {len(w):,} tokens, {len(set(w)):,} types')

    # Currier split
    currier_a = records_to_wordlist(records, currier='A')
    currier_b = records_to_wordlist(records, currier='B')
    print(f'  Currier A: {len(currier_a):,} tokens')
    print(f'  Currier B: {len(currier_b):,} tokens')

    # Save
    out = {
        'label':        label,
        'all_words':    all_words,
        'section_words': section_words,
        'currier_a':    currier_a,
        'currier_b':    currier_b,
        'records':      records,
    }
    out_path = DATA_PROC / f'{label}.pkl'
    with open(out_path, 'wb') as f:
        pickle.dump(out, f)

    # Also save plain word list as text
    txt_path = DATA_PROC / f'{label}_words.txt'
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_words))

    print(f'  Saved → {out_path}')
    return out

if __name__ == '__main__':
    results = {}

    # Primary corpus
    results['IT'] = preprocess(CORPUS_FILE, 'IT')

    # Alternative corpora for sensitivity analysis
    for alt in ALT_FILES:
        label = alt.stem.split('_')[0]
        results[label] = preprocess(alt, label)

    # Quick vocabulary overlap check across versions
    print('\n=== Cross-corpus vocabulary overlap ===')
    vocabs = {k: set(v['all_words']) for k, v in results.items()}
    keys = list(vocabs.keys())
    for i, k1 in enumerate(keys):
        for k2 in keys[i+1:]:
            shared = len(vocabs[k1] & vocabs[k2])
            total  = len(vocabs[k1] | vocabs[k2])
            print(f'  {k1} ∩ {k2}: {shared}/{total} ({100*shared/total:.1f}%)')

    print('\nDone. Processed corpora saved to:', DATA_PROC)
