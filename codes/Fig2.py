#!/usr/bin/env python3
"""Figure 2. Global and basin fractions of TCs encountering marine heatwaves."""

from contextlib import closing
from pathlib import Path
import warnings

import cartopy.crs as ccrs
from cartopy.feature import ShapelyFeature
from cartopy.io import shapereader
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, Wedge
from matplotlib.text import Text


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


def add_basemap(axis):
    """Load both Natural Earth layers locally, including on a fresh Cartopy install."""
    folder = ROOT / 'data' / 'natural_earth'
    crs = ccrs.PlateCarree()
    extent = axis.get_extent(crs)
    layers = {
        'land': dict(facecolor='0.92', edgecolor='none', zorder=1),
        'coastline': dict(facecolor='none', edgecolor='0.5', linewidth=0.5, zorder=2),
    }
    for layer, style in layers.items():
        with closing(shapereader.Reader(folder / f'ne_110m_{layer}.shp')) as reader:
            feature = ShapelyFeature(reader.geometries(), crs)
            axis.add_geometries(feature.intersecting_geometries(extent), crs, **style)
    axis.add_patch(Rectangle(
        (0, 0), 1, 1, transform=axis.transAxes, facecolor='white', alpha=0.3, zorder=3,
    ))


def add_rings(axis, bounds, label, storms, colors):
    color_no, color_with = colors
    inset = axis.inset_axes(bounds, zorder=5 if label == 'GL' else 4)
    inset.set(xlim=(0, 1), ylim=(0, 1), aspect='equal', xticks=[], yticks=[], facecolor='none')
    inset.spines[:].set_visible(False)

    total = len(storms)
    spacing = 0.10 if label == 'GL' else 0.15
    for baseline, radius, height in zip(BASELINES, (0.34, 0.26), (0.93 + spacing, 0.93)):
        count = storms[f'mhw_{baseline}'].sum()
        fraction = count / total
        split = 90 - 360 * fraction
        for start, end, color in ((split, 90, color_with), (-270, split, color_no)):
            inset.add_patch(Wedge(
                (0.5, 0.5), radius, start, end, width=0.08,
                facecolor=color, edgecolor='k', linewidth=0.6,
            ))
        inset.text(
            0.5, height, f'{round(fraction * 100)}% ({count}/{total})',
            ha='center', va='bottom',
        )
    inset.text(0.5, 0.5, label, ha='center', va='center', fontweight='bold')


def create_figure(storms):
    width, padding = 6.5, 0.1
    projection = ccrs.EqualEarth()
    aspect = np.ptp(projection.y_limits) / np.ptp(projection.x_limits)
    height = (width - 2 * padding) * aspect + 2 * padding
    figure = plt.figure(figsize=(width, height))
    axis = figure.add_axes(
        [padding / width, padding / height, 1 - 2 * padding / width, 1 - 2 * padding / height],
        projection=projection,
    )
    axis.set_global()
    add_basemap(axis)

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color'][:2]
    axis.legend(
        handles=[
            Patch(facecolor=colors[1], edgecolor='k', linewidth=0.6, label='With-MHW'),
            Patch(facecolor=colors[0], edgecolor='k', linewidth=0.6, label='No-MHW'),
        ],
        bbox_to_anchor=(0.70, 0.90), loc='center', frameon=False, fontsize=9,
    )
    add_rings(axis, [0.38, 0.18, 0.18, 0.30], 'GL', storms, colors)
    basins = [
        ('NA', ('AL',), -60, 30),
        ('EP', ('EP', 'CP'), -110, 20),
        ('SH', ('SH',), 140, -22),
        ('IO', ('IO',), 75, 12),
        ('WP', ('WP',), 135, 25),
    ]
    for label, prefixes, lon, lat in basins:
        point = projection.transform_point(lon, lat, ccrs.PlateCarree())
        x, y = axis.transAxes.inverted().transform(axis.transData.transform(point))
        bounds = [np.clip(x - 0.075, 0, 0.85), np.clip(y - 0.11, 0, 0.78), 0.15, 0.22]
        add_rings(axis, bounds, label, storms[storms.index.str.startswith(prefixes)], colors)

    for ring, baseline, y in zip(('Outer', 'Inner'), BASELINES, (0.13, 0.07)):
        axis.text(
            0.16, y, f"{ring} ring: MHW baseline {baseline.replace('_', '–')}",
            transform=axis.transAxes, ha='left', va='top',
        )
    for text in figure.findobj(Text):
        text.set_fontsize(7)
    return figure


def main():
    output = ROOT / 'figs' / 'Fig2.pdf'
    output.parent.mkdir(exist_ok=True)
    storms = load_storms()
    with plt.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}), warnings.catch_warnings():
        # Cartopy constructs empty line collections while clipping the global map.
        warnings.filterwarnings(
            'ignore', 'invalid value encountered in create_collection',
            RuntimeWarning, r'shapely\.creation',
        )
        figure = create_figure(storms)
        try:
            figure.savefig(output, metadata={'CreationDate': None})
        finally:
            plt.close(figure)


if __name__ == '__main__':
    main()
