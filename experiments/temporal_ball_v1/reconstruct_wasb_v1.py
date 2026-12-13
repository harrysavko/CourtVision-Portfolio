"""Phase 13.8: annotation-free, offline WASB reconstruction experiment.

Run from CourtVision root. Existing inputs and source are immutable.
No detector/model execution, annotation reads, or evaluation in this module.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import time

import numpy as np
import pandas as pd

CONFIG = Path('configs/wasb_reconstruction_experimental_v1.json')
CONFIG_SHA = 'a5961bfc7f35f440a6eea45f27b6207747e5f4be4f315f3a5b432cbff09db230'
INPUT = Path('output/independent_validation/wasb_context_combination_round_001/combined_predictions.csv')
OUT = Path('output/independent_validation/wasb_reconstruction_round_001')
COLUMNS = ['rally', 'frame', 'method', 'threshold', 'context_count',
           'detected', 'x', 'y', 'score', 'peak_probability', 'candidate_count']
XY = ['ball_x', 'ball_y']
EXPECTED = {'maximum_050': 337, 'maximum_030': 347, 'original_030': 325}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def git_snapshot():
    return tuple(hashlib.sha256(subprocess.check_output(
        ['git', *args])).hexdigest() for args in (
        ['diff', '--cached', '--binary'], ['diff', '--binary']))


def verify_config():
    require(sha256(CONFIG) == CONFIG_SHA, 'Frozen reconstruction config changed')
    cfg = json.loads(CONFIG.read_text())
    p = cfg['provenance']
    expected_git = (p['git_staged_diff_sha256'], p['git_unstaged_diff_sha256'])
    require(git_snapshot() == expected_git, 'Git fingerprint mismatch')
    for path, expected in {**p['input_sha256'], **p['source_sha256']}.items():
        require(sha256(path) == expected, f'Fingerprint mismatch: {path}')
    require(not cfg['production_enabled'], 'Experimental only')
    return cfg, expected_git


def present(xy):
    return np.isfinite(xy).all(axis=1)


def validate_xy(xy):
    require((present(xy) | np.isnan(xy).all(axis=1)).all(), 'Partial or infinite coordinates')


def in_image(xy, cfg):
    return bool((present(xy) & (xy[:, 0] >= 0) &
                 (xy[:, 0] < cfg['image_width']) & (xy[:, 1] >= 0) &
                 (xy[:, 1] < cfg['image_height'])).all())


def missing_runs(mask):
    ids = np.flatnonzero(mask)
    return [g for g in np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1) if len(g)]


def fit_motion(frames, xy, indices, target):
    t = frames[indices].astype(float) - frames[target[0]]
    a = np.column_stack([np.ones(len(t)), t])
    beta = np.linalg.lstsq(a, xy[indices], rcond=None)[0]
    residual = np.linalg.norm(a @ beta - xy[indices], axis=1).max()
    q = frames[target].astype(float) - frames[target[0]]
    return np.column_stack([np.ones(len(q)), q]) @ beta, float(residual)


def reconstruct_track(df, cfg, detector_id):
    # Imports occur only after caller verifies frozen source fingerprints.
    from src.outliers_v2 import remove_ball_outliers_v2
    from src.hybrid_v2 import hybrid_reconstruction_v2, estimate_noise, motion_change

    started = time.perf_counter()
    df = df.sort_values('frame').reset_index(drop=True).copy(deep=True)
    require(len(df) > 0 and df['rally'].nunique() == 1, 'Expected one nonempty rally')
    frames = df['frame'].to_numpy(dtype=float)
    require(np.isfinite(frames).all() and (frames >= 0).all() and
            (frames % 1 == 0).all() and (np.diff(frames) == 1).all(), 'Invalid frame indices')
    frames = frames.astype(int)
    raw = df[['x', 'y']].to_numpy(dtype=float, copy=True)
    validate_xy(raw)
    observed = present(raw)
    detected = df['detected'].astype(str).str.strip().str.lower()
    require(detected.isin(['true', 'false', '0', '1']).all(), 'Invalid detected field')
    require(np.array_equal(observed, detected.isin(['true', '1']).to_numpy()), 'Detected/xy mismatch')
    require(np.array_equal(observed, df['candidate_count'].to_numpy() > 0), 'Candidate count mismatch')
    require(in_image(raw[observed], cfg), 'Raw coordinate outside image')
    peak = df['peak_probability'].to_numpy(dtype=float)
    require(np.isfinite(peak[observed]).all() and (peak[observed] <= 1).all() and
            (peak[observed] > df['threshold'].to_numpy(dtype=float)[observed]).all(), 'Invalid observed heatmap peak')
    track = pd.DataFrame({'match_id': df['rally'], 'frame': frames,
                          'ball_x': raw[:, 0], 'ball_y': raw[:, 1], 'detected': observed})
    p, r = cfg['preprocessing'], cfg['reconstruction']
    clean = remove_ball_outliers_v2(track.copy(deep=True), **{
        key: p[key] for key in ('max_burst', 'max_bridge', 'min_deviation',
                                'agreement_px', 'uncertainty_multiplier')})
    np.testing.assert_array_equal(clean['frame'].to_numpy(), frames)
    filtered = clean[XY].to_numpy(dtype=float, copy=True)
    validate_xy(filtered)
    retained = present(filtered)
    rejected = observed & ~retained
    require(not (retained & ~observed).any(), 'Filter added a position')
    np.testing.assert_array_equal(filtered[retained], raw[retained])
    np.testing.assert_array_equal(clean['outlier'].to_numpy(dtype=bool), rejected)
    first = clean['outlier_first_pass'].to_numpy(dtype=bool)
    second = clean['outlier_gap_aware'].to_numpy(dtype=bool)
    require(np.array_equal(first | second, rejected) and not (first & second).any(), 'Rejection provenance mismatch')

    # Generate candidates only from retained observations. Apply stricter frozen
    # acceptance gates to complete gaps; no candidate is ever reused as an anchor.
    hybrid = hybrid_reconstruction_v2(clean.copy(deep=True), max_gap=r['max_gap'],
                                     motion_gate=r['motion_gate'])
    np.testing.assert_array_equal(hybrid['frame'].to_numpy(), frames)
    proposed = hybrid[XY].to_numpy(dtype=float, copy=True)
    validate_xy(proposed)
    np.testing.assert_array_equal(proposed[retained], filtered[retained])
    np.testing.assert_array_equal(hybrid['interpolated'].to_numpy(dtype=bool), present(proposed) & ~retained)

    n = len(df)
    reconstructed = np.full((n, 2), np.nan)
    reason = np.where(retained, 'original_observation', 'not_evaluated').astype(object)
    accepted_method = np.full(n, '', dtype=object)
    gap_id = np.full(n, '', dtype=object)
    gap_length = np.zeros(n, dtype=int)
    left_frames = np.full(n, '', dtype=object)
    right_frames = np.full(n, '', dtype=object)
    audit = []
    k = r['minimum_contiguous_anchors_per_side']

    for gap in missing_runs(~retained):
        start, end = int(gap[0]), int(gap[-1]) + 1
        gid = f'{detector_id}:{df.rally.iloc[0]}:{frames[start]}-{frames[end-1]}'
        row = {'detector_id': detector_id, 'rally': df.rally.iloc[0], 'gap_id': gid,
               'start_frame': int(frames[start]), 'end_frame': int(frames[end-1]),
               'gap_length': len(gap), 'contains_rejected': bool(rejected[gap].any()),
               'left_anchor_frames': '', 'right_anchor_frames': '',
               'minimum_anchor_peak': np.nan, 'anchor_fit_residual_px': np.nan,
               'directional_disagreement_px': np.nan, 'estimated_noise_px': np.nan,
               'motion_change_px_per_frame': np.nan, 'hybrid_disagreement_px': np.nan,
               'distance_from_left_fit_px': np.nan, 'distance_from_right_fit_px': np.nan,
               'hybrid_reason': '|'.join(sorted(set(hybrid.loc[gap, 'reconstruction_reason']))),
               'hybrid_method': '|'.join(sorted(set(hybrid.loc[gap, 'reconstruction_method']))),
               'accepted': False, 'reason': ''}
        li, ri = np.arange(start-k, start), np.arange(end, end+k)
        support = start >= k and end+k <= n and retained[li].all() and retained[ri].all()
        if support:
            row['left_anchor_frames'] = json.dumps(frames[li].tolist(), separators=(',', ':'))
            row['right_anchor_frames'] = json.dumps(frames[ri].tolist(), separators=(',', ':'))
            row['minimum_anchor_peak'] = float(peak[np.r_[li, ri]].min())
            left, lr = fit_motion(frames, filtered, li, gap)
            right, rr = fit_motion(frames, filtered, ri, gap)
            row['anchor_fit_residual_px'] = max(lr, rr)
            row['directional_disagreement_px'] = float(np.linalg.norm(left-right, axis=1).max())
            row['estimated_noise_px'] = estimate_noise(clean, start, end)
            row['motion_change_px_per_frame'] = motion_change(filtered, start, end, anchors=k)
            if present(proposed[gap]).all():
                row['distance_from_left_fit_px'] = float(np.linalg.norm(proposed[gap]-left, axis=1).max())
                row['distance_from_right_fit_px'] = float(np.linalg.norm(proposed[gap]-right, axis=1).max())
                disagreement = hybrid.loc[gap, 'hybrid_disagreement_px'].to_numpy(dtype=float)
                if np.isfinite(disagreement).all():
                    row['hybrid_disagreement_px'] = float(disagreement.max())

        # First failed gate is the recorded abstention reason.
        if row['contains_rejected']:
            decision = 'gap_contains_rejected_observation'
        elif start == 0 or end == n:
            decision = 'boundary_gap'
        elif len(gap) > r['max_gap']:
            decision = 'gap_too_long'
        elif not support:
            decision = 'insufficient_contiguous_anchors'
        elif not row['minimum_anchor_peak'] >= r['minimum_anchor_peak_probability']:
            decision = 'weak_anchor_peak'
        elif not row['anchor_fit_residual_px'] <= r['maximum_anchor_fit_residual_px']:
            decision = 'inconsistent_anchor_fit'
        elif not row['directional_disagreement_px'] <= r['maximum_directional_disagreement_px']:
            decision = 'directional_disagreement'
        elif not 0 <= row['estimated_noise_px'] < r['maximum_noise_px_exclusive']:
            decision = 'unknown_or_high_noise'
        elif not 0 <= row['motion_change_px_per_frame'] <= r['maximum_velocity_change_px_per_frame']:
            decision = 'unknown_or_abrupt_motion'
        elif not present(proposed[gap]).all():
            decision = 'hybrid_abstained'
        elif not 0 <= row['hybrid_disagreement_px'] <= r['maximum_hybrid_disagreement_px']:
            decision = 'hybrid_disagreement'
        elif not (row['distance_from_left_fit_px'] <= r['maximum_distance_from_each_directional_fit_px'] and
                  row['distance_from_right_fit_px'] <= r['maximum_distance_from_each_directional_fit_px']):
            decision = 'candidate_outside_directional_gate'
        elif not in_image(proposed[gap], cfg):
            decision = 'candidate_outside_image'
        else:
            decision = 'accepted'
            reconstructed[gap] = proposed[gap]
            accepted_method[gap] = hybrid.loc[gap, 'reconstruction_method'].to_numpy()
            row['accepted'] = True
        row['reason'] = decision
        reason[gap] = decision
        gap_id[gap], gap_length[gap] = gid, len(gap)
        left_frames[gap], right_frames[gap] = row['left_anchor_frames'], row['right_anchor_frames']
        audit.append(row)

    added = present(reconstructed)
    require(not (added & observed).any(), 'Reconstruction replaced a raw observation')
    final = filtered.copy()
    final[added] = reconstructed[added]
    validate_xy(final)
    np.testing.assert_array_equal(final[retained], raw[retained])
    require(not present(final[rejected]).any(), 'Rejected observation restored')
    state = np.select([retained, added, rejected], ['observed', 'reconstructed', 'rejected'], default='missing')
    out = df.copy(deep=True)  # preserve every original detector field
    out['detector_id'] = detector_id
    for prefix, values in [('raw', raw), ('filtered', filtered), ('reconstructed', reconstructed), ('final', final)]:
        out[f'{prefix}_x'], out[f'{prefix}_y'] = values[:, 0], values[:, 1]
    out['position_state'] = state
    out['raw_observed'], out['retained_observation'] = observed, retained
    out['rejected_observation'], out['reconstructed_position'] = rejected, added
    out['outlier_first_pass'], out['outlier_gap_aware'] = first, second
    out['outlier_evidence_ratio'] = clean['outlier_evidence_ratio'].to_numpy()
    out['rejection_reason'] = np.select([first, second], ['inherited_burst_filter', 'gap_aware_burst_filter'], default='')
    out['reconstruction_reason'], out['reconstruction_method'] = reason, accepted_method
    out['gap_id'], out['gap_length'] = gap_id, gap_length
    out['left_anchor_frames'], out['right_anchor_frames'] = left_frames, right_frames
    require(int(retained.sum()+added.sum()+rejected.sum()+(state=='missing').sum()) == n, 'State partition error')
    require(sum(a['gap_length'] for a in audit if a['accepted']) == int(added.sum()), 'Gap audit mismatch')
    summary = {'detector_id': detector_id, 'rally': df.rally.iloc[0], 'frames': n,
               'raw_observed': int(observed.sum()), 'filtered_observed': int(retained.sum()),
               'rejected': int(rejected.sum()), 'reconstructed': int(added.sum()),
               'final_positions': int(present(final).sum()), 'unresolved': int((~present(final)).sum()),
               'elapsed_seconds': time.perf_counter()-started}
    return out, audit, summary


def run(cfg, expected_git):
    require(not OUT.exists(), f'Output already exists: {OUT}')
    started = time.perf_counter()
    pred = pd.read_csv(INPUT, float_precision='round_trip')
    require(list(pred.columns) == COLUMNS and len(pred) == 10200, 'Unexpected cached prediction schema/count')
    require(not pred.duplicated(['rally','frame','method','threshold']).any(), 'Duplicate cached prediction key')
    intervals = cfg['diagnostic_intervals']
    require(set(pred.rally) == set(intervals), 'Unexpected rally IDs')
    tables, audits, summaries = [], [], []
    for d in cfg['detectors']:
        subset = pred.loc[pred.method.eq(d['method']) & np.isclose(pred.threshold, d['threshold'], rtol=0, atol=1e-12)]
        require(len(subset) == 408, 'Unexpected detector frame count')
        count = 0
        for rally, (first, last) in intervals.items():
            df = subset.loc[subset.rally.eq(rally)].sort_values('frame').reset_index(drop=True)
            np.testing.assert_array_equal(df.frame.to_numpy(), np.arange(first, last+1))
            out, audit, summary = reconstruct_track(df, cfg, d['id'])
            tables.append(out); audits.extend(audit); summaries.append(summary)
            count += summary['raw_observed']
        require(count == EXPECTED[d['id']], f'Raw count mismatch: {d["id"]}')
    positions = pd.concat(tables, ignore_index=True)
    require(len(positions) == 1224 and not positions.duplicated(['detector_id','rally','frame']).any(), 'Unexpected output keys')
    gap_table, summary_table = pd.DataFrame(audits), pd.DataFrame(summaries)
    # Confirm immutable inputs again before writing new outputs.
    verify_config()
    require(git_snapshot() == expected_git, 'Git changed during experiment')
    OUT.mkdir(parents=False, exist_ok=False)
    outputs = {'predictions.csv': positions, 'gap_audit.csv': gap_table, 'summary.csv': summary_table}
    for name, table in outputs.items():
        table.to_csv(OUT / name, index=False, mode='x')
    manifest = {'algorithm_id': cfg['algorithm_id'], 'config_sha256': CONFIG_SHA,
                'runner_sha256': sha256(__file__), 'input_sha256': cfg['provenance']['input_sha256'],
                'source_sha256': cfg['provenance']['source_sha256'],
                'git_diff_sha256': list(expected_git), 'numpy_version': np.__version__,
                'pandas_version': pd.__version__, 'elapsed_seconds_before_manifest': time.perf_counter()-started,
                'annotation_access': False, 'neural_inference': False, 'production_enabled': False,
                'outputs': {name: {'sha256': sha256(OUT/name), 'rows': len(table)} for name, table in outputs.items()}}
    with (OUT/'manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2, allow_nan=False); f.write('\n')
    with (OUT/'fingerprints.sha256').open('x') as f:
        for name in sorted([*outputs, 'manifest.json']):
            f.write(f'{sha256(OUT/name)}  {name}\n')
    subprocess.run(['shasum','-a','256','-c','fingerprints.sha256'], cwd=OUT, check=True)
    verify_config()
    print('\n=== RECONSTRUCTION STAGES (NOT ACCURACY METRICS) ===')
    print(summary_table.round(4).to_string(index=False))
    print('\n=== GAP DECISIONS ===')
    print(gap_table.groupby(['detector_id','reason']).agg(gaps=('gap_id','size'), frames=('gap_length','sum')).to_string())
    print('\nManifest SHA-256:', sha256(OUT/'manifest.json'))
    print('Output:', OUT)
    print('No annotation access or neural inference. No production changes.')
    print('=== PHASE 13.8E PREDICTIONS FROZEN ===')


def self_test(cfg):
    """Synthetic smoke checks; no cached predictions or annotations loaded."""
    t = np.arange(60, dtype=float)
    base = pd.DataFrame({'rally':'synthetic', 'frame':t.astype(int)+100, 'method':'maximum',
                         'threshold':0.5, 'context_count':3, 'detected':True,
                         'x':100+5*t, 'y':200+2*t+0.02*t*t, 'score':2.0,
                         'peak_probability':0.9, 'candidate_count':1})
    def hide(df, start, end):
        df.loc[start:end-1, ['x','y','score','peak_probability']] = np.nan
        df.loc[start:end-1, 'detected'] = False
        df.loc[start:end-1, 'candidate_count'] = 0
    def call(df):
        before = df.copy(deep=True)
        out, audit, summary = reconstruct_track(df, cfg, 'synthetic')
        pd.testing.assert_frame_equal(df, before)
        pd.testing.assert_frame_equal(out[COLUMNS], before[COLUMNS])
        return out, audit, summary
    df = base.copy(); hide(df, 25, 28)
    out, audit, _ = call(df)
    require(out.loc[25:27,'position_state'].eq('reconstructed').all(), 'Smooth gap not filled')
    error = np.linalg.norm(out.loc[25:27,['final_x','final_y']].to_numpy()-base.loc[25:27,['x','y']].to_numpy(), axis=1)
    require(error.max() < 1, 'Synthetic smooth gap error >= 1 px')
    print('PASS: smooth gap, raw field preservation, nonzero frame offset')
    df = base.copy(); hide(df, 0, 2); hide(df, 25, 29); hide(df, 58, 60)
    out, _, _ = call(df)
    require(out.loc[[0,1,25,26,27,28,58,59],'position_state'].eq('missing').all(), 'Boundary or long gap filled')
    print('PASS: boundary and long gaps remain unresolved')
    df = base.copy(); df['x'] += 800; hide(df, 25, 27); df.loc[27:, 'x'] -= 30*(t[27:]-25)
    out, _, _ = call(df)
    require(out.loc[25:26,'position_state'].eq('missing').all(), 'Abrupt motion gap filled')
    print('PASS: abrupt motion abstention')
    df = base.copy(); hide(df, 25, 27); df.loc[27:29,['x','y','score','peak_probability']] = np.nan
    df.loc[27:29,'detected'] = False; df.loc[27:29,'candidate_count'] = 0
    out, _, _ = call(df)
    require(out.loc[25:29,'position_state'].eq('missing').all(), 'Combined long gap filled')
    print('PASS: contiguous gaps are not partially filled')
    df = base.copy(); df.loc[25:26,'x'] += 200
    out, _, _ = call(df)
    require(out.loc[25:26,'position_state'].eq('rejected').all(), 'Synthetic outlier burst not rejected')
    require(out.loc[25:26,['final_x','final_y']].isna().all().all(), 'Rejected burst reconstructed')
    print('PASS: rejected burst retained in raw fields and never reconstructed')
    df = base.copy(); hide(df, 25, 26); hide(df, 28, 29)
    out, _, _ = call(df)
    require(out.loc[[25,28],'position_state'].eq('missing').all(), 'Insufficient anchors or recursive fill')
    print('PASS: insufficient contiguous anchors; no recursive repair')
    df = base.copy(); df['threshold'] = 0.3; hide(df, 25, 27); df.loc[24,'peak_probability'] = 0.4
    out, audit, _ = call(df)
    require(out.loc[25:26,'position_state'].eq('missing').all() and audit[0]['reason'] == 'weak_anchor_peak', 'Weak anchor accepted')
    print('PASS: weak anchor abstention on lower-threshold detector')
    out, audit, _ = call(base.copy())
    require(not audit and out.position_state.eq('observed').all(), 'Complete track changed')
    print('PASS: complete track remains unchanged')
    print('=== PHASE 13.8D SYNTHETIC SMOKE CHECKS PASSED ===')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['self-test','infer'])
    args = parser.parse_args()
    cfg, expected_git = verify_config()
    if args.mode == 'self-test':
        self_test(cfg)
        verify_config()
        print('Frozen source/input and Git fingerprints unchanged.')
    else:
        run(cfg, expected_git)


if __name__ == '__main__':
    main()
