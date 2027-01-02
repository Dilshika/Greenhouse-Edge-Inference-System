from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'graphs'/'updated'
OUTPUT.mkdir(exist_ok=True)
HORIZON = 3
KEYS = ['Dataset', 'Model', 'Target']
MODELS = ['GRU', 'LSTM', 'TINYML', 'XGBOOST']
TARGETS = ['CO2', 'Humidity', 'Temperature']
EDITIONS = ['first_edition', 'second_edition']

seen = pd.read_csv(ROOT / f"seen_results_horizon_{HORIZON}"/'seen_results_summary.csv')
unseen = pd.read_csv(ROOT / 'unseen_results'/ f'unseen_results_summary_horizon_{HORIZON}.csv')
columns = KEYS + ['MAE_mean', 'R2_mean']
df = seen[columns].merge(unseen[columns], on=KEYS, suffixes=('_seen', '_unseen'), how='outer', validate='one_to_one', indicator=True)
if not df['_merge'].eq('both').all():
    raise ValueError('Seen and unseen evaluation keys do not match.')
df = df.drop(columns='_merge')
for metric in ['MAE', 'R2']:
    baseline = df[f'{metric}_mean_seen']
    df[f'{metric}_change'] = df[f'{metric}_mean_unseen'] - baseline
    df[f'{metric}_change_pct'] = 100 * df[f'{metric}_change'] / baseline.where(baseline != 0)

df.to_csv(OUTPUT / f'comparison_H{HORIZON}.csv', index=False)

def draw(ax, edition, metric):
    subset = df[df['Dataset'] == edition]
    for target, marker in zip(TARGETS, ['o', 's', '^']):
        values = subset[subset['Target'] == target].set_index('Model').reindex(MODELS)
        ax.plot(MODELS, values[f'{metric}_change_pct'], marker=marker, linewidth=1.8, label='CO₂' if target == 'CO2' else target)
    label = 'R²' if metric == 'R2' else 'MAE'
    ax.axhline(0, color='gray', linestyle='--', linewidth=1)
    ax.set_title(f'{edition.replace("_", " ").title()} – {label} (H = {HORIZON})')
    ax.set_xlabel('Model')
    ax.set_ylabel(f'Relative {label} change (%)')
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.grid(axis='y', alpha=0.25)
    ax.legend()
    values = df[f'{metric}_change_pct'].dropna()
    low, high = min(0, values.min()), max(0, values.max())
    pad = max((high-low)*0.1, 0.1)
    ax.set_ylim(low-pad, high+pad)

def save(fig, name):
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(OUTPUT / f'{name}.{ext}', dpi=300, bbox_inches='tight')

fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
for row, metric in enumerate(['R2', 'MAE']):
    for col, edition in enumerate(EDITIONS):
        draw(axes[row, col], edition, metric)
        single, ax = plt.subplots(figsize=(7, 4.5), layout='constrained')
        draw(ax, edition, metric)
        save(single, f'{edition}_{metric}_H{HORIZON}')
        plt.close(single)
save(fig, f'generalisation_H{HORIZON}')
plt.close(fig)
print(f'Graphs and comparison CSV saved to {OUTPUT}')
