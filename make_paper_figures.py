# Figures 3-8 of the paper, in the layout used in the manuscript (image2.jpeg ... image7.png).
# Uses the same data and duplicate removal as reproduce_all.py; makes no API calls and needs no review text.
import ast, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

DATA, OUT = 'data', 'outputs/paper_figures'; os.makedirs(OUT, exist_ok=True)
DUPLICATES = [580, 620, 660, 680, 750, 790, 840, 890, 910, 930]
LAB = ['Positive', 'Neutral', 'Negative']
EMOTIONS = ['Joy', 'Anger', 'Fear', 'Disgust', 'Sadness', 'Surprise', 'Trust', 'Frustration', 'Neutral', 'Other']
PROBLEMS10 = ['Aggressive_vendors', 'Navigation_difficulty', 'Getting_lost', 'Bad_smell', 'Overcrowding', 'Poor_condition', 'High_prices', 'Scam', 'Safety', 'Other']
NICE = {p: p.replace('_', ' ').capitalize() for p in PROBLEMS10}

def parse_list(v):
    if not isinstance(v, str) or v.strip() in ('', '[]', 'nan'): return []
    try:
        x = ast.literal_eval(v); return [str(y).strip() for y in x] if isinstance(x, list) else []
    except Exception: return [y.strip() for y in v.split(',') if y.strip()]
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h

df = pd.read_csv(f'{DATA}/corpus_llm_outputs.csv').merge(pd.read_csv(f'{DATA}/baselines.csv'), on='row_id')
df = df[~df.row_id.isin(DUPLICATES) & df.llm_sentiment.notna()].reset_index(drop=True)
df['stars'] = df.rating_raw.str.extract(r'(\d)')[0].astype(int)
df['star_label'] = np.where(df.stars >= 4, 'Positive', np.where(df.stars == 3, 'Neutral', 'Negative'))
df['llm_pred'] = df.llm_sentiment.where(df.llm_sentiment.isin(LAB), 'Neutral')
df['probs'] = df.llm_problems.apply(parse_list); df['year'] = pd.to_datetime(df.written_date).dt.year
N = len(df)

# Figure 3: confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
for ax, (title, col, cmap) in zip(axes, [('VADER', 'vader_full', 'Oranges'), ('BERT', 'bert_full', 'Blues'), ('LLM (Gemini 2.5 Flash)', 'llm_pred', 'Greens')]):
    cm = pd.crosstab(df.star_label, df[col]).reindex(index=LAB, columns=LAB, fill_value=0).values
    ax.imshow(cm, cmap=cmap, vmin=0)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=11, fontweight='bold' if i == j else 'normal',
                    color='white' if cm[i, j] > cm.max() * 0.6 else 'black')
    acc = (df[col] == df.star_label).mean()
    ax.set_title(f'{title}\n(Accuracy = {acc:.3f})'); ax.set_xticks(range(3)); ax.set_xticklabels(LAB); ax.set_yticks(range(3)); ax.set_yticklabels(LAB)
    ax.set_xlabel('Predicted')
axes[0].set_ylabel('Star-derived label')
plt.tight_layout(); plt.savefig(f'{OUT}/image2.jpeg', dpi=200, pil_kwargs={'quality': 95}); plt.close()

# Figure 4: emotions and problems
emo = df.llm_emotion.value_counts(); top8 = emo[emo.index.isin(EMOTIONS)].head(8)
cnt = pd.Series({p: df.probs.apply(lambda x, p=p: p in x).sum() for p in PROBLEMS10}).sort_values(ascending=False)
ecol = {'Joy': '#2ca25f', 'Neutral': '#fd8d3c', 'Frustration': '#969696', 'Surprise': '#9e9ac8', 'Trust': '#6baed6', 'Anger': '#e34a33', 'Disgust': '#d7301f', 'Fear': '#8c564b'}
pcol = ['#d62728', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#2ca02c', '#1f77b4']
fig, ax = plt.subplots(1, 2, figsize=(16, 5.6))
for a, (s, cols, title) in zip(ax, [(top8, [ecol.get(e, '#999999') for e in top8.index], '(a) Emotional tone'), (cnt, pcol, '(b) Top problems')]):
    labels = [NICE.get(i, i) for i in s.index]
    a.barh(labels[::-1], s.values[::-1], color=cols[::-1])
    for y, v in enumerate(s.values[::-1]): a.text(v + s.max() * 0.01, y, f'{v:,} ({v / N * 100:.1f}%)', va='center', fontsize=9)
    a.set_xlim(0, s.max() * 1.28); a.set_xlabel('Count'); a.set_title(title, fontweight='bold')
plt.tight_layout(); plt.savefig(f'{OUT}/image3.png', dpi=200); plt.close()

# Figure 5: keywords
kw = df.assign(k=df.llm_keywords.apply(parse_list)).explode('k').dropna(subset=['k']); kw['k'] = kw.k.str.lower().str.strip()
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6))
for a, (s, name, c) in zip(ax, [('medina', 'Medina', '#c0392b'), ('bahia', 'Bahia Palace', '#2e75c2')]):
    v = kw[kw.site == s].k.value_counts().head(15)
    a.barh(v.index[::-1], v.values[::-1], color=c); a.set_title(f'{name} — Top 15 keywords'); a.set_xlabel('Frequency')
plt.tight_layout(); plt.savefig(f'{OUT}/image4.png', dpi=200); plt.close()

# Figure 6: emotional tone by site
es = pd.crosstab(df.llm_emotion, df.site, normalize='columns') * 100
order = ['Joy', 'Frustration', 'Neutral', 'Surprise', 'Trust', 'Anger', 'Disgust', 'Fear', 'Sadness']
nm, nb = (df.site == 'medina').sum(), (df.site == 'bahia').sum()
x = np.arange(len(order)); w = 0.38
fig, ax = plt.subplots(figsize=(12, 5.8))
b1 = ax.bar(x - w / 2, es.loc[order, 'medina'], w, color='#c0392b', label=f'Medina (n={nm:,})')
b2 = ax.bar(x + w / 2, es.loc[order, 'bahia'], w, color='#2e75c2', label=f'Bahia Palace (n={nb:,})')
for bars in (b1, b2):
    for i, b in enumerate(bars[:4]): ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f'{b.get_height():.1f}', ha='center', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(order, rotation=35); ax.set_ylabel('Share of reviews (%)'); ax.legend()
ax.set_title('Emotional tone distribution: Medina vs Bahia Palace', fontsize=13)
plt.tight_layout(); plt.savefig(f'{OUT}/image5.png', dpi=200); plt.close()

# Figure 7: sentiment over time, with Wilson 95% bands and yearly n
yr = df[df.year >= 2011].groupby('year')
n = yr.size(); share = {l: yr.llm_pred.apply(lambda s, l=l: (s == l).mean()) * 100 for l in LAB}
fig, ax = plt.subplots(figsize=(12, 6.2))
for l, c in [('Positive', '#2e7d32'), ('Neutral', '#f5a623'), ('Negative', '#c62828')]:
    y = share[l]; ci = np.array([wilson(round(v / 100 * k), k) for v, k in zip(y, n)]) * 100
    ax.fill_between(y.index, ci[:, 0], ci[:, 1], color=c, alpha=0.15, linewidth=0)
    ax.plot(y.index, y.values, marker='o', color=c, label=l, linewidth=2)
ax.axvspan(2019.5, 2020.5, color='grey', alpha=0.25, label='2020')
neg = share['Negative']; ax.annotate(f'{neg.loc[2025]:.1f}%', (2025, neg.loc[2025]), xytext=(10, -4), textcoords='offset points', color='#c62828')
top = 78
for yy, k in n.items(): ax.text(yy, top, f'n={k:,}', ha='center', va='bottom', fontsize=7.5, rotation=90, color='#444444')
ax.set_ylim(0, top + 10); ax.set_xticks(list(n.index)); ax.set_xticklabels([f'{v}*' if v == 2026 else str(v) for v in n.index], rotation=45)
ax.set_xlabel('Year (* 2026: January–March only)'); ax.set_ylabel('Share of reviews (%)'); ax.grid(alpha=0.3)
ax.set_title('Sentiment distribution over time (2011–2026), with 95% Wilson bands', fontsize=13); ax.legend(loc='center left')
plt.tight_layout(); plt.savefig(f'{OUT}/image6.jpeg', dpi=200, pil_kwargs={'quality': 95}); plt.close()

# Figure 8: P(emotion | problem) heatmap (off-schema emotions stay in the denominator)
pairs = pd.DataFrame([(p, e) for x, e in zip(df.probs, df.llm_emotion) for p in dict.fromkeys(x) if p in PROBLEMS10], columns=['problem', 'emotion'])
cond = (pd.crosstab(pairs.problem, pairs.emotion, normalize='index') * 100).reindex(columns=EMOTIONS, fill_value=0).loc[PROBLEMS10]
fig, ax = plt.subplots(figsize=(12, 9))
im = ax.imshow(cond.values, cmap='YlGnBu', aspect='auto', vmin=0)
for i in range(cond.shape[0]):
    top2 = np.argsort(cond.values[i])[-2:]
    for j in range(cond.shape[1]):
        v = cond.values[i, j]
        ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=10, fontweight='bold' if j in top2 else 'normal', color='white' if v > 38 else 'black')
ax.set_xticks(range(len(EMOTIONS))); ax.set_xticklabels(EMOTIONS, rotation=40); ax.set_yticks(range(len(PROBLEMS10))); ax.set_yticklabels([NICE[p] for p in PROBLEMS10])
ax.set_xlabel('Emotional tone'); ax.set_ylabel('Reported problem'); fig.colorbar(im, label='P(emotion | problem)  [%]')
plt.tight_layout(); plt.savefig(f'{OUT}/image7.png', dpi=200); plt.close()
print('saved', sorted(os.listdir(OUT)))
