from __future__ import annotations
import argparse
import csv
from itertools import combinations
from pathlib import Path
import numpy as np
from astropy.table import Table
from astropy.timeseries import LombScargle
from scipy import stats
BANDS = ['G', 'BP', 'RP']
CHI2_P_THRESHOLD = 0.001
OUTLIER_SIGMA = 5.0
CORRELATION_P_THRESHOLD = 0.01
FAP_THRESHOLD = 0.01
MIN_POINTS = 8
MIN_PERIOD_D = 0.2
GAIA_ARTIFACT_PERIODS_D = {'Gaia spin period (6 h)': 0.25, 'Gaia precession period (63 d)': 63.0}
SPIN_HARMONIC_TOLERANCE = 0.05
N_BOOTSTRAPS = 300
RANDOM_SEED = 20261130

def _chi2_constant(flux: np.ndarray, error: np.ndarray) -> tuple[float, int, float]:
    weights = 1.0 / error ** 2
    mean = np.sum(weights * flux) / np.sum(weights)
    chi2 = float(np.sum(((flux - mean) / error) ** 2))
    dof = len(flux) - 1
    return (chi2, dof, float(stats.chi2.sf(chi2, dof)))

def series_statistics(flux, error, noisy=None) -> dict:
    flux, error = (np.asarray(flux, float), np.asarray(error, float))
    n = len(flux)
    if n != len(error) or not (np.all(np.isfinite(flux)) and np.all(np.isfinite(error)) and np.all(error > 0)):
        raise ValueError('flux and error must be finite, equally long, with positive errors.')
    result = {'count': n, 'verdict': 'too few points'}
    if n < MIN_POINTS:
        return result
    median = float(np.median(flux))
    robust_sigma = float(1.4826 * np.median(np.abs(flux - median)))
    excess_variance = float(np.var(flux, ddof=1) - np.mean(error ** 2))
    chi2, dof, p_value = _chi2_constant(flux, error)
    z = (flux - median) / np.sqrt(error ** 2 + robust_sigma ** 2)
    outliers = np.abs(z) > OUTLIER_SIGMA
    result.update({'std_pct': float(100 * np.std(flux, ddof=1)), 'robust_sigma_pct': 100 * robust_sigma, 'median_error_pct': float(100 * np.median(error)), 'chi2': chi2, 'dof': dof, 'reduced_chi2': chi2 / dof, 'chi2_p': p_value, 'intrinsic_scatter_pct': float(100 * np.sqrt(excess_variance)) if excess_variance > 0 else 0.0, 'outlier_count': int(outliers.sum()), 'outlier_indices': [int(i) for i in np.flatnonzero(outliers)]})
    kept = ~outliers
    if kept.sum() >= MIN_POINTS:
        _, clipped_dof, clipped_p = _chi2_constant(flux[kept], error[kept])
        result['chi2_p_without_outliers'] = clipped_p
    if noisy is not None:
        noisy = np.asarray(noisy, bool)
        result['noisy_flag_count'] = int(noisy.sum())
        if noisy.any() and (~noisy).sum() >= MIN_POINTS:
            result['chi2_p_without_noisy_flag'] = _chi2_constant(flux[~noisy], error[~noisy])[2]
    if p_value >= CHI2_P_THRESHOLD:
        result['verdict'] = 'consistent with constant'
    elif result.get('chi2_p_without_outliers', 0.0) >= CHI2_P_THRESHOLD:
        result['verdict'] = 'excess scatter, driven by outliers'
    else:
        result['verdict'] = 'excess scatter'
    return result

def _local_maxima(values: np.ndarray) -> np.ndarray:
    inner = np.flatnonzero((values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:])) + 1
    return inner[np.argsort(values[inner])[::-1]]

def periodogram(time, flux, error) -> dict | None:
    time, flux, error = (np.asarray(a, float) for a in (time, flux, error))
    baseline = float(np.ptp(time)) if len(time) else 0.0
    if len(time) < 2 * MIN_POINTS or baseline <= 4 * MIN_PERIOD_D:
        return None
    fmin, fmax = (2.0 / baseline, 1.0 / MIN_PERIOD_D)
    model = LombScargle(time, flux)
    frequency = model.autofrequency(samples_per_peak=10, minimum_frequency=fmin, maximum_frequency=fmax)
    power = model.power(frequency)
    best = int(np.argmax(power))
    fap = float(model.false_alarm_probability(power[best], method='bootstrap', minimum_frequency=fmin, maximum_frequency=fmax, samples_per_peak=10, method_kwds={'n_bootstraps': N_BOOTSTRAPS, 'random_seed': RANDOM_SEED}))
    window = LombScargle(time, np.ones_like(time), fit_mean=False, center_data=False).power(frequency)
    window_peaks = [float(frequency[i]) for i in _local_maxima(window)[:5]]
    best_frequency, tolerance = (float(frequency[best]), 1.0 / baseline)
    artifact = None
    for name, period in GAIA_ARTIFACT_PERIODS_D.items():
        if abs(best_frequency - 1.0 / period) < tolerance:
            artifact = name
    harmonic = round(best_frequency / 4.0)
    if artifact is None and harmonic >= 1 and (abs(best_frequency - 4.0 * harmonic) < SPIN_HARMONIC_TOLERANCE):
        artifact = f'near Gaia spin harmonic ({4 * harmonic} cycles/day)'
    if artifact is None and any((abs(best_frequency - f) < tolerance for f in window_peaks)):
        artifact = "coincides with a spectral-window peak of Gaia's sampling"
    return {'best_period_d': 1.0 / best_frequency, 'power': float(power[best]), 'fap': fap, 'window_peak_periods_d': [1.0 / f for f in window_peaks], 'likely_artifact': artifact, 'significant': fap < FAP_THRESHOLD and artifact is None}

def band_correlations(rows: list[dict]) -> list[dict]:
    by_band = {band: {r['transit']: r for r in rows if r['band'] == band} for band in BANDS}
    results = []
    for a, b in combinations(BANDS, 2):
        shared = sorted(set(by_band[a]) & set(by_band[b]))
        entry = {'bands': f'{a}-{b}', 'shared_transits': len(shared)}
        if len(shared) >= MIN_POINTS:
            x = np.array([by_band[a][t]['flux'] - 1 for t in shared])
            y = np.array([by_band[b][t]['flux'] - 1 for t in shared])
            rho, rho_p = stats.spearmanr(x, y)
            r, r_p = stats.pearsonr(x, y)
            entry.update({'spearman_rho': float(rho), 'spearman_p': float(rho_p), 'pearson_r': float(r), 'pearson_p': float(r_p), 'coherent': bool(rho > 0 and rho_p < CORRELATION_P_THRESHOLD)})
        results.append(entry)
    return results

def empirical_sigma(rows: list[dict], row: dict) -> float:
    flux = np.array([r['flux'] for r in rows if r['band'] == row['band']])
    median = np.median(flux)
    robust = 1.4826 * np.median(np.abs(flux - median))
    return float((row['flux'] - median) / np.hypot(row['error'], robust))

def corroboration(rows: list[dict], row: dict) -> list[dict]:
    out = []
    for other in rows:
        if other['transit'] == row['transit'] and other['band'] != row['band']:
            out.append({'band': other['band'], 'change_pct': 100 * (other['flux'] - 1), 'sigma_quoted': (other['flux'] - 1) / other['error'], 'sigma': empirical_sigma(rows, other)})
    return sorted(out, key=lambda item: BANDS.index(item['band']))

def load_rows(path: Path) -> tuple[str, list[dict]]:
    table = Table.read(path, format='ascii.ecsv')
    ids = {int(v) for v in table['source_id']}
    if len(ids) != 1:
        raise ValueError(f'Expected exactly one source in {path}.')
    noisy = table['photometry_flag_noisy_data'] if 'photometry_flag_noisy_data' in table.colnames else None
    rows = []
    for i, row in enumerate(table):
        if str(row['band']) not in BANDS:
            continue
        rows.append({'transit': str(int(row['transit_id'])), 'band': str(row['band']), 'time': float(row['time']), 'flux': float(row['relative_flux']), 'error': float(row['relative_flux_error']), 'noisy': bool(noisy[i]) if noisy is not None and (not np.ma.is_masked(noisy[i])) else False})
    return (str(next(iter(ids))), rows)

def analyze_target(source: str, rows: list[dict]) -> dict:
    series = []
    for band in BANDS:
        group = sorted((r for r in rows if r['band'] == band), key=lambda r: r['time'])
        if not group:
            continue
        flux = [r['flux'] for r in group]
        error = [r['error'] for r in group]
        entry = {'source': source, 'band': band, **series_statistics(flux, error, [r['noisy'] for r in group])}
        entry['outlier_times'] = [group[i]['time'] for i in entry.pop('outlier_indices', [])]
        entry['periodogram'] = periodogram([r['time'] for r in group], flux, error)
        series.append(entry)
    correlations = band_correlations(rows)
    excess = [s['band'] for s in series if s['verdict'] == 'excess scatter']
    coherent = [c['bands'] for c in correlations if c.get('coherent')]
    periods = [s for s in series if s['periodogram'] and s['periodogram']['significant']]
    if len(excess) >= 2 and coherent:
        verdict = 'variability candidate'
        reason = f"excess scatter in {', '.join(excess)} and correlated changes across {', '.join(coherent)}"
    elif excess or coherent:
        verdict = 'weak evidence'
        if not coherent:
            reason = f"excess scatter in {', '.join(excess)}, but no significant correlation between bands"
        else:
            reason = f"correlated changes across {', '.join(coherent)}, but excess scatter in {len(excess)} band{('s' if len(excess) != 1 else '')} only"
    else:
        verdict = 'no significant variability'
        reason = 'scatter is consistent with the quoted errors or explained by isolated outliers'
    return {'source': source, 'verdict': verdict, 'reason': reason, 'excess_bands': excess, 'coherent_pairs': coherent, 'series': series, 'band_correlations': correlations, 'significant_periods': [{'band': s['band'], **s['periodogram']} for s in periods]}
ZZ_CETI_WINDOW_K = (10000.0, 13000.0)
MIN_REFERENCE_PWD = 0.99
MIN_REFERENCE_LOGG = 7.5
MIN_REFERENCES = 2

def _num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None

def load_context(directory) -> dict[str, dict]:
    directory = Path(directory) if directory else None
    if directory is None or not directory.is_dir():
        return {}
    context: dict[str, dict] = {}

    def rows(name):
        path = directory / name
        if not path.exists():
            return []
        with path.open(encoding='utf-8') as handle:
            return list(csv.DictReader(handle))
    for r in rows('simbad.csv'):
        sid = r['id'].replace('Gaia DR3', '').strip()
        context.setdefault(sid, {}).update(name=r.get('main_id'), otype=r.get('otype'), sp_type=r.get('sp_type') or None, sp_bibcode=r.get('sp_bibcode') or None)
    for r in rows('gentile_fusillo_2021.csv'):
        context.setdefault(r['GaiaEDR3'].strip(), {}).update(wdj_name=r.get('WDJname'), pwd=_num(r.get('Pwd')), abs_g=_num(r.get('GMAG')), teff_h=_num(r.get('TeffH')), e_teff_h=_num(r.get('e_TeffH')), logg_h=_num(r.get('loggH')), e_logg_h=_num(r.get('e_loggH')), mass_h=_num(r.get('MassH')), e_mass_h=_num(r.get('e_MassH')))
    for r in rows('gaia_vari_classifier.csv'):
        context.setdefault(r['source_id'].strip(), {}).update(gaia_class=r.get('best_class_name'), gaia_class_score=_num(r.get('best_class_score')))
    for r in rows('gaia_source_extra.csv'):
        context.setdefault(r['source_id'].strip(), {}).update(phot_variable_flag=r.get('phot_variable_flag'))
    for r in rows('gaia_vari_summary.csv'):
        context.setdefault(r['source_id'].strip(), {}).update(gaia_std_mag={'G': _num(r.get('std_dev_mag_g_fov')), 'BP': _num(r.get('std_dev_mag_bp')), 'RP': _num(r.get('std_dev_mag_rp'))})
    return context

def reference_role(ctx: dict | None) -> tuple[bool, str]:
    if not ctx or None in (ctx.get('pwd'), ctx.get('teff_h'), ctx.get('logg_h')):
        return (False, 'no catalogue parameters')
    reasons = []
    if ctx['pwd'] < MIN_REFERENCE_PWD:
        reasons.append(f"white-dwarf probability {ctx['pwd']:.2f} is below {MIN_REFERENCE_PWD}")
    if ctx['logg_h'] < MIN_REFERENCE_LOGG:
        mass = f", {ctx['mass_h']:.2f} M☉" if ctx.get('mass_h') is not None else ''
        reasons.append(f"low surface gravity (log g {ctx['logg_h']:.2f}{mass}) suggests a low-mass white dwarf or an unresolved binary")
    low, high = ZZ_CETI_WINDOW_K
    if low <= ctx['teff_h'] <= high:
        reasons.append(f"Teff {ctx['teff_h']:,.0f} K lies near the ZZ Ceti instability strip")
    if reasons:
        return (False, '; '.join(reasons))
    return (True, f"normal-mass DA white dwarf at {ctx['teff_h']:,.0f} K, outside the ZZ Ceti strip")

def calibrate(targets: list[dict], all_rows: dict[str, list[dict]], context: dict[str, dict]) -> str:
    roles = {t['source']: reference_role(context.get(t['source'])) for t in targets}
    use_context = sum((role[0] for role in roles.values())) >= MIN_REFERENCES
    basis = 'expected-constant white dwarfs from catalogue context' if use_context else 'all other targets (no usable catalogue context)'
    for t in targets:
        sid = t['source']
        t['context'] = context.get(sid, {})
        t['is_reference'], t['reference_reason'] = roles[sid] if use_context else (True, 'ensemble member')
        references = [o for o in targets if o['source'] != sid and (roles[o['source']][0] or not use_context)]
        t['reference_sources'] = [o['source'] for o in references]
        t['internal_verdict'], t['internal_reason'] = (t['verdict'], t['reason'])
        excess, evaluated = ([], 0)
        for s in t['series']:
            reference_scatter = [x['intrinsic_scatter_pct'] for o in references for x in o['series'] if x['band'] == s['band'] and 'intrinsic_scatter_pct' in x]
            if len(reference_scatter) < MIN_REFERENCES or 'chi2' not in s:
                s['floor_pct'] = None
                continue
            evaluated += 1
            floor = float(np.median(reference_scatter))
            group = [r for r in all_rows[sid] if r['band'] == s['band']]
            flux = np.array([r['flux'] for r in group])
            error = np.hypot([r['error'] for r in group], floor / 100)
            chi2, dof, p_value = _chi2_constant(flux, error)
            s.update(floor_pct=floor, reference_scatter_pct=reference_scatter, reduced_chi2_floor=chi2 / dof, chi2_p_floor=p_value, excess_over_floor_pct=float(np.sqrt(max(0.0, s['intrinsic_scatter_pct'] ** 2 - floor ** 2))))
            if p_value < CHI2_P_THRESHOLD:
                excess.append(s['band'])
        for c in t['band_correlations']:
            reference_rho = [x['spearman_rho'] for o in references for x in o['band_correlations'] if x['bands'] == c['bands'] and 'spearman_rho' in x]
            c['reference_rho'] = reference_rho
            c['exceeds_references'] = bool(reference_rho) and 'spearman_rho' in c and (c['spearman_rho'] > max(reference_rho))
        t['floor_excess_bands'] = excess
        if not evaluated:
            continue
        coherent = [c['bands'] for c in t['band_correlations'] if c.get('coherent') and c.get('exceeds_references')]
        floors = ', '.join((f"{s['band']} {s['floor_pct']:.2f}%" for s in t['series'] if s.get('floor_pct') is not None))
        if len(excess) >= 2 and coherent:
            t['verdict'] = 'variable beyond the Gaia noise floor'
            t['reason'] = f"scatter exceeds the reference floor in {', '.join(excess)} and cross-band correlation ({', '.join(coherent)}) is stronger than in every reference star"
        elif excess:
            t['verdict'] = 'marginal'
            t['reason'] = f"scatter exceeds the reference floor in {', '.join(excess)}" + ('' if coherent else ', without cross-band correlation beyond the references')
        else:
            t['verdict'] = 'consistent with the Gaia noise floor'
            t['reason'] = f"scatter in every band is within the floor measured on {len(references)} reference star{('s' if len(references) != 1 else '')} ({floors})"
    return basis
COMMON_MODE_BIN_D = 30.0
COMMON_MODE_SHIFTS = 2000
MIN_STARS_COMMON_MODE = 3

def _binned_means(rows: list[dict], band: str, edges: np.ndarray) -> np.ndarray:
    means = np.full(len(edges) - 1, np.nan)
    times = np.array([r['time'] for r in rows if r['band'] == band])
    values = np.array([r['flux'] - 1 for r in rows if r['band'] == band])
    if not len(times):
        return means
    index = np.clip(np.digitize(times, edges) - 1, 0, len(means) - 1)
    for i in np.unique(index):
        means[i] = values[index == i].mean()
    return means

def _loo_trend(binned: np.ndarray) -> np.ndarray:
    trend = np.full_like(binned, np.nan)
    for k in range(len(binned)):
        others = np.delete(binned, k, axis=0)
        counts = np.sum(np.isfinite(others), axis=0)
        total = np.nansum(np.where(np.isfinite(others), others, 0.0), axis=0)
        trend[k] = np.where(counts >= 2, total / np.maximum(counts, 1), np.nan)
    return trend

def _mean_correlation(binned: np.ndarray) -> tuple[float, list[float]]:
    trend = _loo_trend(binned)
    rs = []
    for star, other in zip(binned, trend):
        ok = np.isfinite(star) & np.isfinite(other)
        rs.append(float(np.corrcoef(star[ok], other[ok])[0, 1]) if ok.sum() >= 5 else np.nan)
    return (float(np.nanmean(rs)) if np.any(np.isfinite(rs)) else np.nan, rs)

def common_mode(all_rows: dict[str, list[dict]], bin_days: float=COMMON_MODE_BIN_D, shifts: int=COMMON_MODE_SHIFTS, seed: int=RANDOM_SEED) -> dict:
    sources = sorted(all_rows)
    times = [r['time'] for rows in all_rows.values() for r in rows]
    result = {'bin_days': bin_days, 'shifts': shifts, 'bands': {}}
    if len(sources) < MIN_STARS_COMMON_MODE or not times:
        result['skipped'] = f'needs at least {MIN_STARS_COMMON_MODE} stars'
        return result
    edges = np.arange(min(times), max(times) + bin_days, bin_days)
    rng = np.random.default_rng(seed)
    for band in BANDS:
        binned = np.array([_binned_means(all_rows[s], band, edges) for s in sources])
        observed, rs = _mean_correlation(binned)
        if not np.isfinite(observed):
            continue
        null = np.empty(shifts)
        n_bins = binned.shape[1]
        for i in range(shifts):
            shifted = np.array([np.roll(row, rng.integers(1, n_bins)) for row in binned])
            null[i] = _mean_correlation(shifted)[0]
        p_value = float((1 + np.sum(null >= observed)) / (1 + shifts))
        trend = _loo_trend(binned)
        per_star = []
        for k, source in enumerate(sources):
            rows = [r for r in all_rows[source] if r['band'] == band]
            if len(rows) < MIN_POINTS:
                continue
            index = np.clip(np.digitize([r['time'] for r in rows], edges) - 1, 0, n_bins - 1)
            correction = trend[k][index]
            usable = np.isfinite(correction)
            flux = np.array([r['flux'] for r in rows])
            error = np.array([r['error'] for r in rows])
            before = series_statistics(flux[usable], error[usable]) if usable.sum() >= MIN_POINTS else {}
            after = series_statistics(flux[usable] - correction[usable], error[usable]) if usable.sum() >= MIN_POINTS else {}
            per_star.append({'source': source, 'r': rs[k], 'points_corrected': int(usable.sum()), 'scatter_before_pct': before.get('intrinsic_scatter_pct'), 'scatter_after_pct': after.get('intrinsic_scatter_pct')})
        result['bands'][band] = {'mean_r': observed, 'p_value': p_value, 'null_mean_r': float(np.mean(null)), 'per_star': per_star}
    return result

def analyze_paths(paths: list[Path], context_dir=None) -> dict:
    targets, all_rows = ([], {})
    for path in sorted(paths):
        source, rows = load_rows(path)
        all_rows[source] = rows
        targets.append(analyze_target(source, rows))
    reference_basis = calibrate(targets, all_rows, load_context(context_dir))
    flat = [(s, r) for s, rows in all_rows.items() for r in rows]
    if not flat:
        raise ValueError('No measurements found.')
    peak_source, peak = max(flat, key=lambda item: item[1]['flux'])
    dip_source, dip = min(flat, key=lambda item: item[1]['flux'])

    def excursion(source, row):
        return {'source': source, 'band': row['band'], 'time': row['time'], 'transit': row['transit'], 'change_pct': 100 * (row['flux'] - 1), 'sigma_quoted': (row['flux'] - 1) / row['error'], 'sigma': empirical_sigma(all_rows[source], row), 'noisy_flag': row['noisy'], 'other_bands': corroboration(all_rows[source], row)}
    return {'method': {'chi2_p_threshold': CHI2_P_THRESHOLD, 'outlier_sigma': OUTLIER_SIGMA, 'correlation_p_threshold': CORRELATION_P_THRESHOLD, 'fap_threshold': FAP_THRESHOLD, 'min_period_d': MIN_PERIOD_D, 'artifact_periods_d': GAIA_ARTIFACT_PERIODS_D, 'spin_harmonic_tolerance_per_d': SPIN_HARMONIC_TOLERANCE, 'n_bootstraps': N_BOOTSTRAPS, 'random_seed': RANDOM_SEED, 'excursion_sigma': 'deviation / sqrt(error^2 + robust band scatter^2)', 'fap_method': 'bootstrap, unweighted Lomb-Scargle', 'zz_ceti_window_k': ZZ_CETI_WINDOW_K, 'min_reference_pwd': MIN_REFERENCE_PWD, 'min_reference_logg': MIN_REFERENCE_LOGG, 'noise_floor': 'leave-one-out median intrinsic scatter of reference stars, per band', 'common_mode': 'binned leave-one-out ensemble correlation, cyclic-shift permutation test'}, 'reference_basis': reference_basis, 'common_mode': common_mode(all_rows), 'targets': targets, 'peak': excursion(peak_source, peak), 'dip': excursion(dip_source, dip)}

def _fmt_p(p: float) -> str:
    return '<1e-15' if p < 1e-15 else f'{p:.1e}' if p < 0.001 else f'{p:.3f}'

def _describe_excursion(label: str, e: dict) -> str:
    others = ', '.join((f"{o['band']} {o['change_pct']:+.2f}% ({o['sigma']:+.1f}σ)" for o in e['other_bands']))
    agree = [o for o in e['other_bands'] if np.sign(o['sigma']) == np.sign(e['sigma']) and abs(o['sigma']) >= 3]
    agreeing = {o['band'] for o in agree}
    if not agree:
        note = 'not reproduced at ≥3σ by the other bands in the same transit, so it may be instrumental'
    elif 'RP' in agreeing or e['band'] == 'RP':
        note = 'matched in the same transit by ' + ', '.join(sorted(agreeing))
    else:
        note = 'matched in the same transit by ' + ', '.join(sorted(agreeing)) + ' but not RP; G and BP share instrumental systematics, so this alone does not establish a stellar origin'
    flag = ' Gaia flagged this measurement as noisy.' if e['noisy_flag'] else ''
    return f"- **{label}:** {e['change_pct']:+.2f}% ({e['sigma']:+.1f}σ; {e['sigma_quoted']:+.0f}σ by quoted error) in {e['band']}, source `{e['source']}`; other bands: {others or 'none in this transit'} → {note}.{flag}"

def _cell(value, fmt, default='—'):
    return default if value is None else format(value, fmt)

def findings_section(analysis: dict) -> str:
    targets = analysis['targets']
    lines = ['## Variability tests', '']
    if any((t.get('context') for t in targets)):
        lines += ['### Who the targets are', '', 'Literature identifications from SIMBAD, and photometric parameters from the Gentile Fusillo et al. (2021) Gaia EDR3 white dwarf catalogue (pure-hydrogen fits). Raw responses are in `catalog_context/`.', '', '| Source | Name | Spectral type | Teff (K) | log g | Mass (M☉) | P(WD) | Gaia DR3 class (score) | Role |', '|---|---|---|---|---|---|---|---|---|']
        for t in targets:
            c = t.get('context', {})
            teff = f"{c['teff_h']:,.0f} ± {c['e_teff_h']:.0f}" if c.get('teff_h') is not None and c.get('e_teff_h') is not None else _cell(c.get('teff_h'), ',.0f')
            gaia_class = f"{c['gaia_class']} ({c['gaia_class_score']:.2f})" if c.get('gaia_class') and c.get('gaia_class_score') is not None else '—'
            lines.append(f"| `{t['source']}` | {c.get('name') or '—'} | {c.get('sp_type') or '—'} | {teff} | {_cell(c.get('logg_h'), '.2f')} | {_cell(c.get('mass_h'), '.2f')} | {_cell(c.get('pwd'), '.3f')} | {gaia_class} | {('reference' if t.get('is_reference') else '**test**')} |")
        others = [t for t in targets if not t.get('is_reference')]
        lines += ['', "**Reference** stars are normal-mass DA white dwarfs outside the ZZ Ceti instability strip, which are expected to be photometrically constant, so their measured scatter shows Gaia's noise floor." + (' Not used as references: ' + '; '.join((f"`{t['source']}`, {t['reference_reason']}" for t in others)) + '.' if others else ''), '']
    lines += ['### Calibrated verdict', '', f"Reference basis: {analysis.get('reference_basis', 'not available')}. For each target and band, the noise floor is the median intrinsic scatter of the *other* reference stars (leave-one-out). χ² is recomputed with that floor added in quadrature to the quoted errors; p < {CHI2_P_THRESHOLD:g} means scatter beyond the floor. **Variable beyond the Gaia noise floor** also needs a significant cross-band correlation stronger than in every reference star.", '', '| Source | Verdict | Intrinsic scatter G/BP/RP | Noise floor G/BP/RP | p vs floor G/BP/RP | Best cross-band ρ (references) |', '|---|---|---|---|---|---|']
    for t in targets:
        by_band = {s['band']: s for s in t['series']}
        scatter = '/'.join((_cell(by_band.get(b, {}).get('intrinsic_scatter_pct'), '.2f') for b in BANDS)) + '%'
        floor = '/'.join((_cell(by_band.get(b, {}).get('floor_pct'), '.2f') for b in BANDS)) + '%'
        p_floor = '/'.join((_fmt_p(by_band[b]['chi2_p_floor']) if by_band.get(b, {}).get('chi2_p_floor') is not None else '—' for b in BANDS))
        rhos = [c for c in t['band_correlations'] if 'spearman_rho' in c]
        best = max(rhos, key=lambda c: c['spearman_rho']) if rhos else None
        rho = '—'
        if best:
            ref = best.get('reference_rho') or []
            ref_text = f' ({min(ref):+.2f} to {max(ref):+.2f})' if ref else ''
            rho = f"{best['spearman_rho']:+.2f} {best['bands']}{ref_text}"
        lines.append(f"| `{t['source']}` | **{t['verdict']}** | {scatter} | {floor} | {p_floor} | {rho} |")
    lines += ['', '**Why:**'] + [f"- `{t['source']}`: {t['reason']}." for t in targets]
    lines += ['', '### Internal tests (quoted errors only)', '', f"These treat Gaia's quoted errors as complete: χ² against a constant star (p < {CHI2_P_THRESHOLD:g}), re-tested without robust {OUTLIER_SIGMA:g}σ outliers, plus rank correlation between bands at shared transits (Spearman p < {CORRELATION_P_THRESHOLD:g}). They are kept for transparency; the calibrated verdict above supersedes them.", '', '| Source | Internal verdict | G χ²/dof | BP χ²/dof | RP χ²/dof | Best cross-band ρ |', '|---|---|---|---|---|---|']
    for t in targets:
        by_band = {s['band']: s for s in t['series']}
        red = [_cell(by_band.get(b, {}).get('reduced_chi2'), '.2f') for b in BANDS]
        rhos = [c for c in t['band_correlations'] if 'spearman_rho' in c]
        best = max(rhos, key=lambda c: c['spearman_rho']) if rhos else None
        rho = f"{best['spearman_rho']:+.2f} {best['bands']} (p {_fmt_p(best['spearman_p'])})" if best else '—'
        lines.append(f"| `{t['source']}` | {t.get('internal_verdict', t['verdict'])} | {red[0]} | {red[1]} | {red[2]} | {rho} |")
    cm = analysis.get('common_mode', {})
    if cm.get('bands'):
        names = {t['source']: t.get('context', {}).get('name') or t['source'] for t in targets}
        lines += ['', '### Shared systematics across stars', '', f"Stars in different parts of the sky cannot vary in step, so brightness changes shared between them point to the instrument. Each star's {cm['bin_days']:g}-day binned brightness is correlated with the mean of the *other* stars; significance comes from randomly time-shifting every star's series independently ({cm['shifts']} draws). Scatter is then recomputed after subtracting the other stars' trend.", '', '| Band | Mean r with other stars | Permutation p | Scatter before → after correction |', '|---|---|---|---|']
        for band, b in cm['bands'].items():
            change = '; '.join((f"{names[x['source']]} {x['scatter_before_pct']:.2f}→{x['scatter_after_pct']:.2f}%" for x in b['per_star'] if x.get('scatter_before_pct') is not None and x.get('scatter_after_pct') is not None))
            lines.append(f"| {band} | {b['mean_r']:+.2f} | {_fmt_p(b['p_value'])} | {change} |")
        shared = [band for band, b in cm['bands'].items() if b['p_value'] < CORRELATION_P_THRESHOLD and b['mean_r'] > 0]
        lines += ['', f"A significant shared signal is present in {', '.join(shared)}. This explains why every star, including the references, shows the same excess scatter and the same G–BP correlation." if shared else 'No significant shared signal between stars.']
    lines += ['', '### Extreme points, checked against the other bands', '', "σ uses each band's empirical scatter, so it does not rely on the quoted errors.", '', _describe_excursion('Largest rise', analysis['peak']), _describe_excursion('Largest dip', analysis['dip']), '', '### Periodicity', '']
    periods = [(t['source'], p) for t in targets for p in t['significant_periods']]
    artifacts = [(t['source'], s['band'], s['periodogram']) for t in targets for s in t['series'] if s['periodogram'] and s['periodogram']['fap'] < FAP_THRESHOLD and s['periodogram']['likely_artifact']]
    if periods:
        lines.append('Candidate periods: ' + '; '.join((f"`{s}` {p['band']} {p['best_period_d']:.4f} d (bootstrap FAP {_fmt_p(p['fap'])})" for s, p in periods)) + '. Treat as tentative until confirmed with denser photometry.')
    else:
        lines.append(f'No unweighted Lomb–Scargle peak between {MIN_PERIOD_D:g} d and half the baseline passes bootstrap FAP < {FAP_THRESHOLD:g} ({N_BOOTSTRAPS} resamples) once Gaia sampling artifacts are excluded.')
    if artifacts:
        lines.append('Rejected as sampling artifacts: ' + '; '.join((f"`{s}` {b} {p['best_period_d']:.3f} d ({p['likely_artifact']})" for s, b, p in artifacts)) + '.')
    lines += ['', '### Limits', '', '- The reference set is small and assumes hot, normal-mass DA white dwarfs are constant. A larger sample of constant stars at the same magnitude would pin down the floor more precisely.', '- Gaia DR3 published epoch photometry mainly for sources its own pipeline flagged as variable, so the sample is pre-selected; scatter shared by every target is more likely instrumental than astrophysical.', '- Correlated changes across bands support, but do not prove, a stellar origin: some instrumental effects are shared within a transit.', "- Gaia's sparse sampling cannot resolve the minute-scale pulsations of ZZ Ceti stars; it can only raise their apparent scatter."]
    return '\n'.join(lines) + '\n'

def write_csv(analysis: dict, path: Path) -> None:
    fields = ['source', 'name', 'band', 'count', 'target_verdict', 'role', 'internal_verdict', 'intrinsic_scatter_pct', 'floor_pct', 'excess_over_floor_pct', 'chi2_p_floor', 'reduced_chi2_floor', 'reduced_chi2', 'chi2_p', 'chi2_p_without_outliers', 'chi2_p_without_noisy_flag', 'noisy_flag_count', 'std_pct', 'robust_sigma_pct', 'median_error_pct', 'outlier_count', 'best_period_d', 'period_fap', 'period_artifact']
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for t in analysis['targets']:
            for s in t['series']:
                p = s['periodogram'] or {}
                writer.writerow({**s, 'name': t.get('context', {}).get('name'), 'target_verdict': t['verdict'], 'role': 'reference' if t.get('is_reference') else 'test', 'internal_verdict': t.get('internal_verdict', t['verdict']), 'best_period_d': p.get('best_period_d'), 'period_fap': p.get('fap'), 'period_artifact': p.get('likely_artifact')})

def main(argv=None):
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=here / 'aip_known_targets')
    parser.add_argument('--context-dir', type=Path, default=here / 'catalog_context', help='Folder written by fetch_catalog_context.py (optional).')
    parser.add_argument('--csv', type=Path, default=here / 'variability_summary.csv')
    args = parser.parse_args(argv)
    analysis = analyze_paths(list(args.data_dir.glob('*_clean.ecsv')), args.context_dir)
    write_csv(analysis, args.csv)
    print(findings_section(analysis))
    print(f'Saved {args.csv}')
if __name__ == '__main__':
    main()
