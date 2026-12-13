#!/usr/bin/env python3
"""Figure 7. Lifetime maximum intensity distributions by SST encounter type."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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


def plot_panel(ax, baseline, letter, first, second):
    """Plot both LMI densities and the two-sample Kolmogorov–Smirnov test."""
    grid = np.linspace(0, 200, 200)
    for sample, label, color, style in (first, second):
        density = stats.gaussian_kde(sample)
        ax.plot(grid, density(grid), linestyle=style, linewidth=2, alpha=0.8,
                color=color, label=label)
    ks = stats.ks_2samp(first[0], second[0])
    ax.set(xlabel='Lifetime maximum intensity (knots)', ylabel='Probability density')
    ax.set_title(f"GL: MHW baseline {baseline.replace('_', '–')}")
    ax.grid(True, alpha=0.3)
    ax.text(0.98, 0.95, f'D = {ks.statistic:#.2g}, p = {ks.pvalue:#.2g}',
            transform=ax.transAxes, ha='right', va='top')
    ax.text(-0.20, 1.10, letter, transform=ax.transAxes, ha='right', va='bottom',
            fontweight='bold', clip_on=False)


def plot_column(top, bottom, storms, baseline, letters):
    lmi = storms['lmi']
    extreme = storms[f'extreme_{baseline}']
    mhw = storms[f'mhw_{baseline}']
    # A spike-only storm never encounters an MHW at any eligible track point.
    spike = extreme & ~mhw
    plot_panel(
        top, baseline, letters[0],
        (lmi[extreme], 'With-SST-extreme', 'C1', '-'),
        (lmi[~extreme], 'No-SST-extreme', 'C0', '-'),
    )
    plot_panel(
        bottom, baseline, letters[1],
        (lmi[mhw], 'With-MHW', 'C1', '-'),
        (lmi[spike], 'With-SST-spike', 'C1', '--'),
    )
    lower, upper = bottom.get_ylim()
    bottom.set_ylim(lower, upper + 0.3 * (upper - lower))


def main():
    storms = load_storms()
    with plt.rc_context({'font.size': 7, 'axes.titlesize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.5))
        for column, baseline, letters in zip(axes.T, BASELINES, ('ac', 'bd'), strict=True):
            plot_column(*column, storms, baseline, letters)
        for ax in axes[:, 0]:
            ax.legend(loc='upper right', bbox_to_anchor=(1, 0.83))
        fig.tight_layout()
        output = ROOT / 'figs' / 'Fig7.pdf'
        output.parent.mkdir(exist_ok=True)
        fig.savefig(output, metadata={'CreationDate': None})
        plt.close(fig)


if __name__ == '__main__':
    main()
