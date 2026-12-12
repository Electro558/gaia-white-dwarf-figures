from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.timeseries import LombScargle
import gaia_variability as gv
BANDS = ['G', 'BP', 'RP']
COLOR = {'G': '#257de0', 'BP': '#f47230', 'RP': '#00b894'}
MARKER = {'G': 'o', 'BP': 'D', 'RP': 's'}
INK, INK_2, GRID, FLOOR = ('#1f1f1f', '#5c5c5c', '#e6e6e6', '#d9d9d9')
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#bdbdbd', 'axes.labelcolor': INK, 'xtick.color': INK_2, 'ytick.color': INK_2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'figure.facecolor': 'white', 'lines.linewidth': 2})

def load(path: Path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if 'variability' not in data:
        raise SystemExit('Dataset has no variability analysis; run build_gaia_network.py first.')
    return data

def star_label(target: dict) -> str:
    name = target.get('context', {}).get('name')
    return f"{name}\n{target['source']}" if name else target['source']

def series(data, source, band):
    nodes = sorted((n for n in data['nodes'] if n['source'] == source and n['band'] == band), key=lambda n: n['time'])
    return (np.array([n['time'] for n in nodes]), 100 * (np.array([n['flux'] for n in nodes]) - 1), 100 * np.array([n['error'] for n in nodes]), nodes)

def fig_lightcurves(data, out):
    targets = data['variability']['targets']
    fig, axes = plt.subplots(len(targets), 3, figsize=(11, 2.1 * len(targets)), sharex=True, squeeze=False)
    for row, target in enumerate(targets):
        by_band = {s['band']: s for s in target['series']}
        for col, band in enumerate(BANDS):
            ax = axes[row, col]
            t, y, e, _ = series(data, target['source'], band)
            floor = by_band.get(band, {}).get('floor_pct')
            if floor:
                ax.axhspan(-floor, floor, color=FLOOR, alpha=0.6, lw=0, zorder=0)
            ax.errorbar(t, y, yerr=e, fmt=MARKER[band], ms=3.2, color=COLOR[band], ecolor=COLOR[band], elinewidth=0.8, mec='white', mew=0.4, zorder=2)
            ax.axhline(0, color=INK_2, lw=0.6, zorder=1)
            if row == 0:
                ax.set_title(f'{band} band', color=INK, fontsize=10, loc='left')
            if col == 0:
                ax.set_ylabel(star_label(target) + '\nΔ brightness [%]', fontsize=8)
            if row == len(targets) - 1:
                ax.set_xlabel('BJD(TCB) − 2455197.5 [d]')
    fig.suptitle("Gaia DR3 epoch photometry (relative to each band's median). Gray band: ±1× reference noise floor.", x=0.01, ha='left', color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)

def fig_noise_floor(data, out):
    targets = data['variability']['targets']
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    x = np.arange(len(targets))
    for ax, band in zip(axes, BANDS):
        for i, target in enumerate(targets):
            s = next((s for s in target['series'] if s['band'] == band), {})
            scatter, floor = (s.get('intrinsic_scatter_pct'), s.get('floor_pct'))
            refs = s.get('reference_scatter_pct') or []
            if refs:
                ax.vlines(i, min(refs), max(refs), color=FLOOR, lw=8, zorder=1)
            if floor is not None:
                ax.hlines(floor, i - 0.28, i + 0.28, color=INK_2, lw=1.6, zorder=2)
            if scatter is not None:
                filled = target.get('is_reference', True)
                ax.plot(i, scatter, MARKER[band], ms=9, color=COLOR[band], mfc=COLOR[band] if filled else 'white', mew=2, zorder=3)
        ax.set_xticks(x, [t.get('context', {}).get('name') or t['source'][-6:] for t in targets], rotation=35, ha='right')
        ax.set_title(f'{band} band', loc='left', color=INK, fontsize=10)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel('Scatter beyond quoted errors [%]')
    handles = [plt.Line2D([], [], marker='o', ls='', color=INK_2, ms=8, label='reference star'), plt.Line2D([], [], marker='o', ls='', color=INK_2, mfc='white', mew=2, ms=8, label='test star'), plt.Line2D([], [], color=INK_2, lw=1.6, label='noise floor (median of other references)'), plt.Line2D([], [], color=FLOOR, lw=8, label='range of other references')]
    fig.suptitle("Every star's scatter sits at the level of the reference stars", x=0.01, ha='left', color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0))
    fig.savefig(out)
    plt.close(fig)

def fig_teff_logg(data, out):
    targets = [t for t in data['variability']['targets'] if t.get('context', {}).get('teff_h')]
    if not targets:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    low, high = gv.ZZ_CETI_WINDOW_K
    ax.axvspan(low, high, color=FLOOR, alpha=0.7, lw=0)
    ax.set_ylim(8.85, 6.15)
    ax.text((low + high) / 2, 8.8, 'ZZ Ceti\nwindow', ha='center', va='bottom', color=INK_2, fontsize=8)
    for target in targets:
        c, ref = (target['context'], target.get('is_reference'))
        ax.errorbar(c['teff_h'], c['logg_h'], xerr=c.get('e_teff_h'), yerr=c.get('e_logg_h'), fmt='o' if ref else '*', ms=7 if ref else 13, color=COLOR['G'] if ref else COLOR['BP'], mec='white', mew=0.6, elinewidth=1)
        ax.annotate(c.get('name') or target['source'], (c['teff_h'], c['logg_h']), textcoords='offset points', xytext=(7, -3 if ref else 6), fontsize=8, color=INK)
    ax.invert_xaxis()
    ax.set_xlabel('Teff, pure-H fit [K]  (Gentile Fusillo et al. 2021)')
    ax.set_ylabel('log g [cgs]')
    handles = [plt.Line2D([], [], marker='o', ls='', color=COLOR['G'], ms=7, label='reference (expected constant)'), plt.Line2D([], [], marker='*', ls='', color=COLOR['BP'], ms=12, label='test star')]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc='upper left')
    ax.set_title('Where the targets sit among white dwarfs', loc='left', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return True

def fig_periodograms(data, out, band='G'):
    targets = data['variability']['targets']
    fig, axes = plt.subplots(len(targets), 1, figsize=(9, 1.7 * len(targets)), sharex=True, squeeze=False)
    for ax, target in zip(axes[:, 0], targets):
        t, y, _, _ = series(data, target['source'], band)
        baseline = np.ptp(t)
        fmin, fmax = (2.0 / baseline, 1.0 / gv.MIN_PERIOD_D)
        model = LombScargle(t, y)
        freq = model.autofrequency(samples_per_peak=10, minimum_frequency=fmin, maximum_frequency=fmax)
        power = model.power(freq)
        window = LombScargle(t, np.ones_like(t), fit_mean=False, center_data=False).power(freq)
        level = model.false_alarm_level(gv.FAP_THRESHOLD, method='bootstrap', minimum_frequency=fmin, maximum_frequency=fmax, samples_per_peak=10, method_kwds={'n_bootstraps': gv.N_BOOTSTRAPS, 'random_seed': gv.RANDOM_SEED})
        ax.fill_between(freq, 0, window * power.max(), color=FLOOR, lw=0, step='mid', label='spectral window (scaled)')
        ax.plot(freq, power, color=COLOR[band], lw=0.8, label=f'{band} Lomb–Scargle power')
        ax.axhline(level, color=INK, lw=1, ls='--', label=f'bootstrap FAP {gv.FAP_THRESHOLD:g}')
        for k in range(1, int(fmax // 4) + 1):
            ax.axvline(4 * k, color=INK_2, lw=0.6, ls=':')
        ax.set_ylabel(star_label(target).split('\n')[0], fontsize=8)
        ax.set_ylim(0, max(power.max(), level) * 1.15)
    axes[-1, 0].set_xlabel('Frequency [cycles/day]   (dotted: Gaia 6-h spin harmonics)')
    axes[0, 0].legend(frameon=False, fontsize=7, ncol=3, loc='upper right')
    fig.suptitle(f'{band}-band periodograms: no peak clears the 1% false-alarm level', x=0.01, ha='left', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)

def fig_crossband(data, out):
    targets = data['variability']['targets']
    fig, axes = plt.subplots(1, len(targets), figsize=(2.6 * len(targets), 2.9), squeeze=False)
    for ax, target in zip(axes[0], targets):
        g = {n['transit']: n for n in data['nodes'] if n['source'] == target['source'] and n['band'] == 'G'}
        bp = {n['transit']: n for n in data['nodes'] if n['source'] == target['source'] and n['band'] == 'BP'}
        shared = sorted(set(g) & set(bp))
        x = 100 * (np.array([g[k]['flux'] for k in shared]) - 1)
        y = 100 * (np.array([bp[k]['flux'] for k in shared]) - 1)
        ax.plot(x, y, 'o', ms=4, color=COLOR['G'], mec='white', mew=0.4)
        ax.axhline(0, color=INK_2, lw=0.6)
        ax.axvline(0, color=INK_2, lw=0.6)
        corr = next((c for c in target['band_correlations'] if c['bands'] == 'G-BP'), {})
        ref = corr.get('reference_rho') or []
        note = f"ρ = {corr.get('spearman_rho', float('nan')):+.2f}"
        if ref:
            note += f'\nrefs {min(ref):+.2f}…{max(ref):+.2f}'
        ax.text(0.03, 0.97, note, transform=ax.transAxes, va='top', fontsize=7.5, color=INK)
        ax.set_title(target.get('context', {}).get('name') or target['source'], fontsize=9, loc='left', color=INK)
        ax.set_xlabel('G change [%]')
    axes[0, 0].set_ylabel('BP change [%] (same transit)')
    fig.suptitle('G and BP move together in every star, references included: a shared, likely instrumental, signal', x=0.01, ha='left', color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
STAR_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
STAR_MARKERS = ['o', 'D', 's', '^', 'v']

def fig_common_mode(data, out):
    analysis = data['variability']
    cm = analysis.get('common_mode', {})
    if not cm.get('bands'):
        return False
    targets = analysis['targets']
    times = [n['time'] for n in data['nodes']]
    edges = np.arange(min(times), max(times) + cm['bin_days'], cm['bin_days'])
    centers = (edges[:-1] + edges[1:]) / 2
    bands = [b for b in BANDS if b in cm['bands']]
    fig, axes = plt.subplots(len(bands), 1, figsize=(10, 2.7 * len(bands)), sharex=True, squeeze=False)
    rows = {t['source']: [{'time': n['time'], 'band': n['band'], 'flux': n['flux']} for n in data['nodes'] if n['source'] == t['source']] for t in targets}
    for ax, band in zip(axes[:, 0], bands):
        binned = np.array([gv._binned_means(rows[t['source']], band, edges) for t in targets]) * 100
        for k, target in enumerate(targets):
            ok = np.isfinite(binned[k])
            ax.plot(centers[ok], binned[k][ok], marker=STAR_MARKERS[k % 5], ms=5, lw=0.8, alpha=0.85, color=STAR_COLORS[k % 5], label=target.get('context', {}).get('name') or target['source'])
        counts = np.sum(np.isfinite(binned), axis=0)
        mean = np.where(counts >= 3, np.nansum(np.nan_to_num(binned), axis=0) / np.maximum(counts, 1), np.nan)
        ax.plot(centers, mean, color=INK, lw=2.2, label='mean of all stars (≥3 per bin)')
        ax.axhline(0, color=INK_2, lw=0.6)
        b = cm['bands'][band]
        ax.set_title(f"{band} band — mean r with other stars {b['mean_r']:+.2f}, permutation p = {gv._fmt_p(b['p_value'])}", loc='left', fontsize=9.5, color=INK)
        ax.set_ylabel(f"{cm['bin_days']:g}-day mean Δ [%]")
    axes[-1, 0].set_xlabel('BJD(TCB) − 2455197.5 [d]')
    axes[0, 0].legend(frameon=False, fontsize=7.5, ncol=3, loc='lower right')
    fig.suptitle('Unrelated stars dim and brighten together in G and BP: an instrumental signal', x=0.01, ha='left', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)

def main(argv=None):
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=here / 'gaia_network.json')
    parser.add_argument('--outdir', type=Path, default=here / 'figures')
    args = parser.parse_args(argv)
    data = load(args.dataset)
    args.outdir.mkdir(parents=True, exist_ok=True)
    made = []
    for name, func in [('fig1_lightcurves.png', fig_lightcurves), ('fig2_noise_floor.png', fig_noise_floor), ('fig3_teff_logg.png', fig_teff_logg), ('fig4_periodograms.png', fig_periodograms), ('fig5_crossband.png', fig_crossband), ('fig6_shared_systematics.png', fig_common_mode)]:
        if func(data, args.outdir / name) is not False:
            made.append(name)
    print(f"Saved {len(made)} figures to {args.outdir}: {', '.join(made)}")
if __name__ == '__main__':
    main()
