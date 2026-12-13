#!/usr/bin/env python3
"""Figure 6. Annual fractions of tropical cyclones encountering SST extremes and MHWs."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
BASELINES = ('1982_2011', '1992_2021')


def load_storms():
    """Classify each storm by encounters within 30° of the equator before first LMI."""
    with np.load(ROOT / 'data' / 'tracks.npz') as data:
        names = data['name']
        wind = pd.Series(data['wind'])
        lmi = wind.groupby(names).max()
        storms = lmi.to_frame('lmi')
        at_peak = wind.eq(lmi.loc[names].to_numpy())
        before_peak = at_peak.groupby(names).cumsum().eq(0).to_numpy()
        eligible = before_peak & (np.abs(data['lat']) <= 30)
        encounter_names = names[eligible]
        sst = data['sst'][eligible]
        for baseline in BASELINES:
            exceeds = sst >= data[f'p90_{baseline}'][eligible]
            storms[f'extreme_{baseline}'] = storms.index.isin(encounter_names[exceeds[:, 4]])
            # Each five-day window in days −4…+4 contains the encounter day.
            windows = np.lib.stride_tricks.sliding_window_view(exceeds, 5, axis=1)
            mhw = windows.all(axis=2).any(axis=1)
            storms[f'mhw_{baseline}'] = storms.index.isin(encounter_names[mhw])
    return storms


def annual_ratios(storms, baseline):
    """Count MHW storms (M), SST-extreme storms (E) and all storms (N) by ID year."""
    # The annual series excludes 2024, as in Fig. 5.
    by_year = storms.groupby(storms.index.str[-4:].astype(int))
    total = by_year.size().reindex(range(1982, 2024), fill_value=0)
    extreme = by_year[f'extreme_{baseline}'].sum().reindex(total.index, fill_value=0)
    mhw = by_year[f'mhw_{baseline}'].sum().reindex(total.index, fill_value=0)
    return pd.DataFrame({'M/N': mhw / total, 'E/N': extreme / total, 'M/E': mhw / extreme})


def annotate(ax, ratios, trends, colors):
    """Show trend p-values and pairwise squared correlations with M/N."""
    def label(key):
        return TextArea(key, textprops={'color': colors[key]})

    def row(*items, space=0):
        return HPacker(children=items, align='baseline', pad=0, sep=space)

    p_rows = [
        row(label(key), TextArea(f': p = {trends[key].pvalue:.2e}'))
        for key in ('E/N', 'M/E', 'M/N')
    ]
    r_rows = []
    for key in ('E/N', 'M/E'):
        r_squared = ratios['M/N'].corr(ratios[key]) ** 2
        pair = row(label(key), TextArea('vs'), label('M/N'), space=2)
        r_rows.append(row(pair, TextArea(f': R² = {r_squared:.2f}')))

    columns = [
        VPacker(children=rows, align='left', pad=0, sep=4)
        for rows in (p_rows, r_rows)
    ]
    box = AnchoredOffsetbox(
        loc='upper right', child=HPacker(children=columns, align='top', pad=0, sep=8),
        pad=0.4, borderpad=0, bbox_to_anchor=(0.98, 0.96), bbox_transform=ax.transAxes,
    )
    box.patch.set(facecolor='white', edgecolor='0.8', alpha=0.85)
    ax.add_artist(box)


def plot_panel(ax, ratios, baseline, letter):
    colors = {'M/N': 'C1', 'E/N': 'C0', 'M/E': 'C2'}
    trends = {}
    years = ratios.index.to_numpy()
    for key, values in ratios.items():
        annual = values.dropna()
        trends[key] = stats.linregress(annual.index, annual)
        ax.plot(years, values, color=colors[key], marker='o', markersize=4, linewidth=1.5)
    for key, fit in trends.items():
        ax.plot(years, fit.slope * years + fit.intercept, color=colors[key],
                linestyle='--', linewidth=2, alpha=0.7)

    ax.set(xlabel='Year', ylabel='Fraction', ylim=(0, 1.2), yticks=np.linspace(0, 1.2, 7))
    ax.set_title(f"GL: MHW baseline {baseline.replace('_', '–')}")
    ax.grid(True, alpha=0.3)
    annotate(ax, ratios, trends, colors)
    ax.text(-0.20, 1.10, letter, transform=ax.transAxes,
            ha='right', va='bottom', fontweight='bold', clip_on=False)


def main():
    storms = load_storms()
    with plt.rc_context({'font.size': 7, 'axes.titlesize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 4.5))
        for ax, baseline, letter in zip(axes, BASELINES, 'ab', strict=True):
            plot_panel(ax, annual_ratios(storms, baseline), baseline, letter)
        fig.tight_layout()
        output = ROOT / 'figs' / 'Fig6.pdf'
        output.parent.mkdir(exist_ok=True)
        fig.savefig(output, metadata={'CreationDate': None})
        plt.close(fig)


if __name__ == '__main__':
    main()
