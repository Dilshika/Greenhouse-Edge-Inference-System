from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent

OUTPUT = ROOT / 'graphs' / 'updated'/'unseen_h1_vs_h3'
OUTPUT.mkdir(parents=True, exist_ok=True)

KEYS = ['Dataset', 'Model', 'Target']
MODELS = ['GRU', 'LSTM', 'TINYML', 'XGBOOST']
TARGETS = ['CO2', 'Humidity', 'Temperature']
EDITIONS = ['first_edition', 'second_edition']

# ==========================================
# Load evaluation results
# ==========================================

unseenh1 = pd.read_csv(
    ROOT / 'unseen_results' /
    'unseen_results_summary_horizon_1.csv'
)

unseenh3 = pd.read_csv(
    ROOT / 'unseen_results' /
    'unseen_results_summary_horizon_3.csv'
)

columns = KEYS + ['MAE_mean', 'R2_mean']

# ==========================================
# Merge H=1 and H=3 results
# ==========================================

df = unseenh1[columns].merge(
    unseenh3[columns],
    on=KEYS,
    suffixes=('_h1', '_h3'),
    how='outer',
    validate='one_to_one',
    indicator=True
)

if not df['_merge'].eq('both').all():
    print(df[df['_merge'] != 'both'])

    raise ValueError(
        'H=1 and H=3 evaluation keys do not match.'
    )

df = df.drop(columns='_merge')

# ==========================================
# Calculate absolute and percentage changes
# ==========================================

for metric in ['MAE', 'R2']:

    baseline = df[f'{metric}_mean_h1']
    comparison = df[f'{metric}_mean_h3']

    df[f'{metric}_change'] = comparison - baseline

    df[f'{metric}_change_pct'] = (
        100 * df[f'{metric}_change']
        / baseline.where(baseline != 0)
    )

# ==========================================
# Export comparison results
# ==========================================

df.to_csv(
    OUTPUT / 'comparison_Unseen_H1_H3.csv',
    index=False
)

# ==========================================
# Draw line graphs
# ==========================================

def draw(ax, edition, metric):

    subset = df[df['Dataset'] == edition]

    for target, marker in zip(
        TARGETS, ['o', 's', '^']
    ):

        values = (
            subset[subset['Target'] == target]
            .set_index('Model')
            .reindex(MODELS)
        )

        ax.plot(
            MODELS,
            values[f'{metric}_change_pct'],
            marker=marker,
            linewidth=1.8,
            label='CO₂' if target == 'CO2' else target
        )

    label = 'R²' if metric == 'R2' else 'MAE'

    edition_name = edition.replace('_', ' ').title()

    ax.axhline(
        0,
        color='gray',
        linestyle='--',
        linewidth=1
    )

    ax.set_title(
        f'{edition_name} – {label} (H=1 vs H=3)'
    )

    ax.set_xlabel('Model')
    ax.set_ylabel(f'Relative {label} change (%)')

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

    ax.grid(axis='y', alpha=0.25)
    ax.legend()

    # Consistent Y-axis limits across editions
    values = df[f'{metric}_change_pct'].dropna()

    if not values.empty:
        low = min(0, values.min())
        high = max(0, values.max())

        pad = max((high - low) * 0.1, 0.1)

        ax.set_ylim(low - pad, high + pad)


# ==========================================
# Save figures
# ==========================================

def save(fig, name):

    for ext in ['png', 'svg', 'pdf']:

        fig.savefig(
            OUTPUT / f'{name}.{ext}',
            dpi=300,
            bbox_inches='tight'
        )


# ==========================================
# Generate combined and individual graphs
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9),
    layout='constrained'
)

for row, metric in enumerate(['R2', 'MAE']):

    for col, edition in enumerate(EDITIONS):

        draw(axes[row, col], edition, metric)

        single, ax = plt.subplots(
            figsize=(7, 4.5),
            layout='constrained'
        )

        draw(ax, edition, metric)

        save(
            single,
            f'{edition}_{metric}_H1_vs_H3'
        )

        plt.close(single)

fig.suptitle(
    'Impact of Forecasting Horizon on Unseen '
    'Compartment Performance',
    fontsize=15
)

save(fig, 'unseen_H1_vs_H3')

plt.close(fig)

print(f'Graphs and comparison CSV saved to {OUTPUT}')