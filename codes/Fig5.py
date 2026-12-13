#!/usr/bin/env python3
"""Figure 5. Global annual TC counts and trends by MHW exposure, 1982–2023."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker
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


def annual_counts(storms, baseline):
    """Use the storm identifier year and exclude 2024 from the trend fits."""
    by_year = storms.groupby(storms.index.str[-4:].astype(int))
    total = by_year.size().reindex(range(1982, 2024), fill_value=0)
    mhw = by_year[f'mhw_{baseline}'].sum().reindex(total.index, fill_value=0)
    return pd.DataFrame({'With-MHW': mhw, 'No-MHW': total - mhw})


def annotate(axis, trends, colors):
    rows = []
    for label, trend in trends.items():
        rows.append(HPacker(
            children=[
                TextArea(label, textprops={'color': colors[label], 'fontsize': 7}),
                TextArea(f': p = {trend.pvalue:.2e}', textprops={'fontsize': 7}),
            ],
            align='baseline', pad=0, sep=0,
        ))
    box = AnchoredOffsetbox(
        loc='upper right', child=VPacker(children=rows, align='left', pad=0, sep=4),
        pad=0.4, borderpad=0, prop={'size': 7},
        bbox_to_anchor=(0.98, 0.95), bbox_transform=axis.transAxes,
    )
    box.patch.set(facecolor='white', edgecolor='0.8', alpha=0.85)
    axis.add_artist(box)


def plot_panel(axis, counts, baseline, letter):
    colors = {'With-MHW': 'C1', 'No-MHW': 'C0'}
    years = counts.index.to_numpy()
    trends = {}
    for label, values in counts.items():
        trends[label] = stats.linregress(years, values)
        axis.plot(years, values, color=colors[label], marker='o', markersize=4, linewidth=1.5)
    for label, fit in trends.items():
        axis.plot(years, fit.slope * years + fit.intercept, color=colors[label],
                  linestyle='--', linewidth=2, alpha=0.7)
    axis.set_xlabel('Year')
    axis.set_ylabel('TC annual number')
    lower, upper = axis.get_ylim()
    axis.set_ylim(lower, upper + 0.22 * (upper - lower))
    annotate(axis, trends, colors)
    axis.grid(True, alpha=0.3)
    axis.set_title(f"GL: MHW baseline {baseline.replace('_', '–')}")
    axis.text(
        -0.20, 1.10, letter, transform=axis.transAxes,
        ha='right', va='bottom', fontweight='bold', clip_on=False,
    )


def main():
    storms = load_storms()
    output = ROOT / 'figs' / 'Fig5.pdf'
    output.parent.mkdir(exist_ok=True)
    with plt.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
        figure, axes = plt.subplots(1, 2, figsize=(6.5, 4.5))
        for axis, baseline, letter in zip(axes, BASELINES, 'ab', strict=True):
            plot_panel(axis, annual_counts(storms, baseline), baseline, letter)
        for text in figure.findobj(Text):
            text.set_fontsize(7)
        figure.tight_layout()
        figure.savefig(output, metadata={'CreationDate': None})
        plt.close(figure)


if __name__ == '__main__':
    main()
