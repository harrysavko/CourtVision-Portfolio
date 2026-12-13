"""Evaluate frozen CourtVision predictions; never rerun inference or change inputs."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path('output/independent_validation')
CONFIG = Path('configs/tracking_v1_frozen.json')
XY = ['ball_x', 'ball_y']


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def aligned(df, n):
    require(df['frame'].tolist() == list(range(n)), 'Frame alignment mismatch')
    xy = df[XY].to_numpy(float)
    require((np.isfinite(xy).all(1) | np.isnan(xy).all(1)).all(), 'Invalid coordinates')
    return xy


def pct(a, b):
    return 100 * a / b if b else np.nan


def metrics(pred, truth, status):
    present = np.isfinite(pred).all(1)
    visible = status == 'visible'
    invisible = status == 'not_visible'
    uncertain = status == 'uncertain'
    scored = present & visible
    error = np.linalg.norm(pred - truth, axis=1)
    errors = error[scored]
    fp_invisible = int((present & invisible).sum())
    result = dict(frames=len(status), visible=int(visible.sum()), predictions=int(present.sum()),
                  coverage_pct=pct(present.sum(), len(status)), visible_predictions=int(scored.sum()),
                  rmse_px=float(np.sqrt(np.mean(errors**2))) if errors.size else np.nan,
                  max_error_px=float(errors.max()) if errors.size else np.nan,
                  missing_visible=int((visible & ~present).sum()),
                  invisible_predictions=fp_invisible,
                  uncertain_predictions=int((present & uncertain).sum()))
    for t in (5, 10):
        correct = int((scored & (error <= t)).sum())
        bad = int((scored & (error > t)).sum())
        result.update({f'correct_{t}': correct, f'incorrect_visible_{t}': bad,
                       f'false_predictions_{t}': bad + fp_invisible,
                       f'precision_{t}_pct': pct(correct, scored.sum()),
                       f'confirmed_precision_{t}_pct': pct(correct, scored.sum() + fp_invisible),
                       f'recall_{t}_pct': pct(correct, visible.sum())})
    return result


def main():
    from src.extract import extract_tracking_data
    from src.transform import transform_ball_detections, remove_ball_outliers, interpolate_ball_gaps

    out = ROOT / 'evaluation_v1'
    require(not out.exists(), f'Output exists: {out}. Nothing overwritten.')
    registry_path = ROOT / 'footage_manifest.json'
    registry = read_json(registry_path)
    cfg = read_json(CONFIG)
    require(sha(CONFIG) == registry['configuration_sha256'], 'Configuration changed')
    require(sha('src/transform.py') == cfg['provenance']['pre_refactor_source_sha256']['src/transform.py'], 'Original transform changed')
    # Confirm the original ETL ball-coordinate stage on the saved development data.
    dev = extract_tracking_data('data/sample_tracking.json')
    dev_actual = interpolate_ball_gaps(remove_ball_outliers(transform_ball_detections(dev)))
    dev_expected = pd.read_csv('output/original/ball_tracking.csv')
    np.testing.assert_allclose(aligned(dev_actual, len(dev_expected)), aligned(dev_expected, len(dev_expected)), atol=0.001, rtol=0, equal_nan=True)
    print('Original ETL coordinate parity: PASSED')
    loaded = {}
    # Generate ALL original ETL comparison positions before loading any annotations.
    for rally, spec in sorted(registry['rallies'].items()):
        directory = ROOT / rally / 'predictions_v1'
        meta = read_json(directory / 'prediction_manifest.json')
        require(meta['video'] == spec and meta['rally'] == rally, 'Rally metadata mismatch')
        require(meta['registry_sha256'] == sha(registry_path) and meta['configuration_sha256'] == sha(CONFIG), 'Manifest mismatch')
        require(meta['ground_truth_accessed'] is False, 'Inference not isolated')
        for file, digest in meta['prediction_artifact_sha256'].items():
            require(sha(directory / file) == digest, f'Changed prediction: {file}')
        n = spec['validation_frames']
        fmap = pd.read_csv(directory / 'frame_map.csv')
        require(fmap['frame'].tolist() == list(range(n)) and fmap['original_frame'].tolist() == list(range(spec['start_frame'], spec['end_frame'] + 1)), 'Frame map mismatch')
        paths = {'original_ai':'baseline_raw.csv', 'primary':'primary640.csv', 'fused':'tracking_input.csv', 'gap_aware':'tracking_clean.csv', 'tracking_v1':'tracking_final.csv'}
        pred = {name: aligned(pd.read_csv(directory / path), n) for name, path in paths.items()}
        # Recreate the original tracker last-returned boxes; let production ETL validate them.
        boxes = pd.read_csv(directory / 'detections/baseline_640_c015/all_candidates.csv')
        last = boxes.sort_values(['frame','returned_order']).drop_duplicates('frame', keep='last')
        raw_boxes = [{} for _ in range(n)]
        for row in last.itertuples(index=False):
            require(0 <= int(row.frame) < n, 'Invalid box frame')
            raw_boxes[int(row.frame)] = {'1':[float(row.x1),float(row.y1),float(row.x2),float(row.y2)]}
        start = perf_counter()
        raw_df = transform_ball_detections(dict(match_id=rally, fps=spec['fps'], width=spec['width'], height=spec['height'], ball_detections=raw_boxes))
        raw_valid = aligned(raw_df, n)
        valid = np.isfinite(raw_valid).all(1)
        np.testing.assert_allclose(raw_valid[valid], pred['original_ai'][valid], atol=0.001, rtol=0)
        original_etl = interpolate_ball_gaps(remove_ball_outliers(raw_df))
        etl_sec = perf_counter() - start
        pred['original_etl'] = aligned(original_etl, n)
        kept = np.isfinite(pred['gap_aware']).all(1)
        observed = np.isfinite(pred['fused']).all(1)
        require(not (kept & ~observed).any(), 'Unexpected preprocessing fill')
        np.testing.assert_array_equal(pred['fused'][kept], pred['gap_aware'][kept])
        np.testing.assert_array_equal(pred['gap_aware'][kept], pred['tracking_v1'][kept])
        loaded[rally] = (spec, meta, pred, original_etl, etl_sec)
    print('All comparison predictions prepared before reading annotations.')
    rows, recon_rows, runtime_rows, details, pools, records = [], [], [], [], {}, {}
    order = ['original_ai','original_etl','primary','fused','gap_aware','tracking_v1']
    for rally, (spec, meta, pred, original_etl, etl_sec) in loaded.items():
        ann_path = ROOT / rally / 'annotations.csv'
        ann = pd.read_csv(ann_path)
        n = spec['validation_frames']
        truth = aligned(ann, n)
        status = ann['status'].to_numpy()
        require(ann['video_sha256'].eq(spec['sha256']).all(), 'Annotation hash mismatch')
        require(np.isin(status, ['visible','not_visible','uncertain']).all(), 'Unknown annotation status')
        vis = status == 'visible'
        require(np.isfinite(truth[vis]).all() and np.isnan(truth[~vis]).all(), 'Annotation coordinate/status mismatch')
        require(((truth[vis] >= 0) & (truth[vis] < [spec['width'],spec['height']])).all(), 'Annotation out of bounds')
        for name in order:
            positions = pred[name]
            rows.append(dict(rally=rally, method=name, **metrics(positions, truth, status)))
            pools.setdefault(name, []).append((positions, truth, status))
            errors = np.linalg.norm(positions - truth, axis=1)
            details.append(pd.DataFrame(dict(rally=rally, method=name, frame=range(n), original_frame=np.arange(n)+spec['start_frame'], status=status, truth_x=truth[:,0], truth_y=truth[:,1], prediction_x=positions[:,0], prediction_y=positions[:,1], error_px=errors)))
        clean = np.isfinite(pred['gap_aware']).all(1)
        fused = np.isfinite(pred['fused']).all(1)
        final = np.isfinite(pred['tracking_v1']).all(1)
        repaired = ~clean & final
        rejected = fused & ~clean
        errors = np.linalg.norm(pred['fused'] - truth, axis=1)
        repaired_pred = np.where(repaired[:,None], pred['tracking_v1'], np.nan)
        recon_rows.append(dict(rally=rally, rejected_observations=int(rejected.sum()), rejected_correct_10=int((rejected & vis & (errors<=10)).sum()), repaired_positions=int(repaired.sum()), **metrics(repaired_pred, truth, status)))
        passes = meta['per_pass_seconds']
        runtime_rows.append(dict(rally=rally, frames=n, baseline_detection_seconds=passes['baseline'], original_etl_ball_transform_seconds=etl_sec, candidate_detection_pass_seconds=sum(v for k,v in passes.items() if k!='baseline'), fusion_seconds=meta['fusion_seconds'], reconstruction_seconds=meta['reconstruction_seconds'], total_measured_run_seconds=meta['wall_seconds']))
        records[rally] = dict(annotation_sha256=sha(ann_path), prediction_manifest_sha256=sha(ROOT/rally/'predictions_v1/prediction_manifest.json'))
    for name in order:
        p,t,s = (np.concatenate(items, axis=0) for items in zip(*pools[name]))
        rows.append(dict(rally='combined', method=name, **metrics(p,t,s)))
    summary = pd.DataFrame(rows)
    reconstruction = pd.DataFrame(recon_rows)
    runtime = pd.DataFrame(runtime_rows)
    out.mkdir(parents=True, exist_ok=False)
    for rally, (_,_,_,original_etl,_) in loaded.items():
        original_etl.to_csv(out/f'{rally}_original_etl.csv', index=False, mode='x')
    for name, df in [('comparison',summary),('reconstruction_only',reconstruction),('runtime',runtime),('frame_errors',pd.concat(details,ignore_index=True))]:
        df.to_csv(out/f'{name}.csv', index=False, mode='x')
    manifest = dict(configuration_sha256=sha(CONFIG), registry_sha256=sha(registry_path), evaluator_sha256=sha(Path(__file__)), inputs=records, outputs={p.name:sha(p) for p in out.iterdir() if p.is_file()}, metrics='Precision visible-only; confirmed precision includes not_visible predictions as false; uncertain excluded from accuracy; recall denominator all visible frames; pooled frame-level RMSE.')
    with (out/'evaluation_manifest.json').open('x') as f:
        json.dump(manifest,f,indent=2)
    columns=['rally','method','predictions','coverage_pct','rmse_px','max_error_px','precision_5_pct','recall_5_pct','precision_10_pct','recall_10_pct','confirmed_precision_10_pct','false_predictions_10','uncertain_predictions']
    print('\n=== INDEPENDENT COMPARISON ===')
    print(summary[columns].round(3).to_string(index=False))
    print('\n=== RECONSTRUCTION ONLY ===')
    print(reconstruction[['rally','rejected_observations','rejected_correct_10','repaired_positions','visible_predictions','rmse_px','max_error_px','false_predictions_10','uncertain_predictions']].round(3).to_string(index=False))
    print('\n=== RUNTIME ===')
    print(runtime.round(3).to_string(index=False))
    print('\nEVALUATION COMPLETE:',out)


if __name__ == '__main__':
    main()
