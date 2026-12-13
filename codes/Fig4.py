#!/usr/bin/env python3
"""Figure 4. Rapid intensification and during-storm SST by MHW exposure."""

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
GROUPS = ('No-MHW', 'With-MHW')
COLORS = plt.rcParams['axes.prop_cycle'].by_key()['color'][:2]


def has_rapid_intensification(wind):
    """Test for a 30-knot increase over any 24 hours of the storm's track."""
    six_hourly = wind.asfreq('6h').interpolate(method='linear')
    return six_hourly.diff(4).ge(30).any()


def load_storms():
    """Classify each storm by encounters within 30° of the equator before first LMI."""
    with np.load(ROOT / 'data' / 'tracks.npz') as data:
        names = data['name']
        wind = pd.Series(data['wind'], index=data['time'])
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

        # Only MHW classification uses the latitude cutoff. SST uses all pre-LMI fixes.
        mw_sst = pd.Series(data['mw_sst'][before_peak], dtype=float)
        storms['sst'] = mw_sst.groupby(names[before_peak]).mean() - 273.15
        storms['ri'] = wind.groupby(names).agg(has_rapid_intensification)
    return storms


def plot_ri(axis, groups):
    counts = np.array([np.bincount(group['ri'], minlength=2) for group in groups])
    percentages = 100 * counts / counts.sum(axis=1, keepdims=True)
    width = 0.36
    positions = np.arange(2)
    for i, label in enumerate(('Non-RI', 'RI')):
        bars = axis.bar(
            positions + (i - 0.5) * width, percentages[:, i], width=width,
            color=COLORS[i], alpha=0.7, edgecolor='black', linewidth=0.5, label=label,
        )
        for bar in bars:
            axis.text(
                bar.get_x() + width / 2, bar.get_height(), f'{bar.get_height():.1f}%',
                ha='center', va='bottom', fontweight='bold',
            )
    axis.set_xticks(positions, GROUPS)
    axis.set_ylabel('TCs (%)')
    axis.set_ylim(0, axis.get_ylim()[1] * 1.18)
    axis.grid(axis='y', alpha=0.3)
    axis.legend(frameon=False, loc='upper right', fontsize=7)
    return stats.chi2_contingency(counts, correction=False).pvalue


def plot_sst(axis, groups):
    samples = [group['sst'].dropna().to_numpy() for group in groups]
    artists = axis.boxplot(
        samples, positions=[0, 1], widths=0.4, patch_artist=True,
        showmeans=True, showfliers=False,
        meanprops={
            'marker': 'D', 'markerfacecolor': 'white', 'markeredgecolor': 'black',
            'markersize': 5, 'markeredgewidth': 0.8,
        },
        medianprops={'color': 'black', 'linewidth': 1.4},
        boxprops={'linewidth': 0.5, 'edgecolor': 'black', 'zorder': 1.9},
        whiskerprops={'linewidth': 0.8}, capprops={'linewidth': 0.8},
    )
    for box, color in zip(artists['boxes'], COLORS):
        box.set_facecolor(color)
        box.set_alpha(0.7)
    axis.set_xticks([0, 1], GROUPS)
    axis.set_ylabel('During-storm sea surface temperature (°C)')
    axis.grid(axis='y', alpha=0.3)
    ends = [cap.get_ydata()[0] for cap in artists['caps']]
    span = max(ends) - min(ends)
    axis.set_ylim(min(ends) - span * 0.06, max(ends) + span * 0.22)
    return stats.ttest_ind(*samples, equal_var=True, alternative='two-sided').pvalue


def create_figure(storms):
    figure, axes = plt.subplots(2, 2, figsize=(6.5, 9))
    for col, baseline in enumerate(BASELINES):
        with_mhw = storms[f'mhw_{baseline}']
        groups = (storms.loc[~with_mhw], storms.loc[with_mhw])
        for row, plot in enumerate((plot_ri, plot_sst)):
            axis = axes[row, col]
            p_value = plot(axis, groups)
            axis.set_title(f"GL: MHW baseline {baseline.replace('_', '–')}")
            axis.text(
                -0.12, 1.05, 'abcd'[2 * row + col], transform=axis.transAxes,
                ha='right', va='bottom', fontweight='bold', clip_on=False,
            )
            axis.text(
                0.02, 0.95, f'p = {p_value:.2e}', transform=axis.transAxes,
                ha='left', va='top',
            )
    for text in figure.findobj(Text):
        text.set_fontsize(7)
    figure.tight_layout()
    return figure


def main():
    output = ROOT / 'figs' / 'Fig4.pdf'
    output.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
        figure = create_figure(load_storms())
        figure.savefig(output, metadata={'CreationDate': None})
        plt.close(figure)


if __name__ == '__main__':
    main()
