#!/usr/bin/env python3
"""Figure 3. Global lifetime maximum intensity distributions by MHW exposure."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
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
        sst = data['sst'][eligible]
        for baseline in BASELINES:
            exceeds = sst >= data[f'p90_{baseline}'][eligible]
            # Each five-day window in days −4…+4 contains the encounter day.
            windows = np.lib.stride_tricks.sliding_window_view(exceeds, 5, axis=1)
            mhw = windows.all(axis=2).any(axis=1)
            storms[f'mhw_{baseline}'] = storms.index.isin(names[eligible][mhw])
    return storms


def plot_panel(axis, title, letter, curves, compare_baselines=False):
    grid = np.linspace(0, 200, 200)
    for sample, label, color, style in curves:
        density = stats.gaussian_kde(sample)
        axis.plot(grid, density(grid), style, linewidth=2, alpha=0.8,
                  color=color, label=label)
    ks = stats.ks_2samp(curves[0][0], curves[1][0])
    axis.set_xlabel('Lifetime maximum intensity (knots)')
    axis.set_ylabel('Probability density')
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    if compare_baselines:
        axis.set_xticks(range(0, 201, 25))
        lower, upper = axis.get_ylim()
        axis.set_ylim(lower, upper + 0.3 * (upper - lower))
        axis.legend(loc='upper right', fontsize=7)
    elif letter == 'a':
        axis.legend(loc='upper right', bbox_to_anchor=(1, 0.83), fontsize=7)
    axis.text(
        0.98, 0.75 if compare_baselines else 0.95,
        f'D = {ks.statistic:#.2g}, p = {ks.pvalue:#.2g}',
        transform=axis.transAxes, ha='right', va='top',
    )
    axis.text(
        -0.20, 1.10, letter, transform=axis.transAxes,
        ha='right', va='bottom', fontweight='bold', clip_on=False,
    )


def create_figure(storms):
    figure, axes = plt.subplots(2, 2, figsize=(6.5, 5.5))
    figure.delaxes(axes[1, 1])
    comparison = []
    for axis, baseline, label, style in zip(axes[0], BASELINES, 'ab', ('-', '--'), strict=True):
        exposed = storms[f'mhw_{baseline}']
        with_mhw = storms.loc[exposed, 'lmi']
        no_mhw = storms.loc[~exposed, 'lmi']
        title = f"MHW baseline {baseline.replace('_', '–')}"
        plot_panel(axis, f'GL: {title}', label, (
            (with_mhw, 'With-MHW', 'C1', '-'),
            (no_mhw, 'No-MHW', 'C0', '-'),
        ))
        comparison.append((with_mhw, title, 'C1', style))
    plot_panel(axes[1, 0], 'GL: With-MHW', 'c', comparison, compare_baselines=True)
    for text in figure.findobj(Text):
        text.set_fontsize(7)
    figure.tight_layout()
    return figure


def main():
    output = ROOT / 'figs' / 'Fig3.pdf'
    output.parent.mkdir(exist_ok=True)
    with plt.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
        figure = create_figure(load_storms())
        figure.savefig(output, metadata={'CreationDate': None})
        plt.close(figure)


if __name__ == '__main__':
    main()
