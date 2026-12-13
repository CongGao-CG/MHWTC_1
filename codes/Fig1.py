#!/usr/bin/env python3
"""Plot wind and MHW threshold exceedance for Beryl and Milton in 2024."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ('AL022024', 'Hurricane Beryl (2024)', 25),
    ('AL142024', 'Hurricane Milton (2024)', 18),
)


def load_cases():
    with np.load(ROOT / 'data' / 'tracks.npz') as data:
        names = data['name']
        time, wind = data['time'], data['wind']
        sst, threshold = data['sst'], data['p90_1982_2011']
    for storm_id, title, count in CASES:
        rows = np.flatnonzero(names == storm_id)[:count]
        excess = sst[rows] - threshold[rows]
        # Each five-day window in days −4…+4 contains the encounter day.
        windows = np.lib.stride_tricks.sliding_window_view(excess >= 0, 5, axis=1)
        mhw = windows.all(axis=2).any(axis=1)
        yield title, time[rows], wind[rows], np.where(mhw, excess[:, 4], np.nan)


def plot_case(axis, label, title, time, wind, excess):
    axis.plot(time, wind, 'k.-', markersize=8, linewidth=1)
    axis.set_ylabel('TC Intensity (knots)')
    axis.set_title(title)
    axis.text(
        -0.12, 1.05, label, transform=axis.transAxes,
        ha='right', va='bottom', fontweight='bold', clip_on=False,
    )
    axis.grid(True, alpha=0.3)
    axis.xaxis.set_major_locator(mdates.DayLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))

    temperature = axis.twinx()
    temperature.set_zorder(0)
    axis.set_zorder(1)
    axis.patch.set_alpha(0)
    temperature.bar(time, excess, color='red', alpha=0.6, width=0.1)
    temperature.set_ylabel('Threshold exceedance (°C)', color='red')
    temperature.tick_params(axis='y', colors='red')
    temperature.spines['right'].set_color('red')


def main():
    output = ROOT / 'figs' / 'Fig1.pdf'
    output.parent.mkdir(exist_ok=True)
    with plt.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
        figure, axes = plt.subplots(2, 1, figsize=(4.5, 7))
        for axis, label, case in zip(axes, 'ab', load_cases(), strict=True):
            plot_case(axis, label, *case)
        for text in figure.findobj(Text):
            text.set_fontsize(7)
        figure.tight_layout()
        figure.savefig(output, metadata={'CreationDate': None})
        plt.close(figure)


if __name__ == '__main__':
    main()
