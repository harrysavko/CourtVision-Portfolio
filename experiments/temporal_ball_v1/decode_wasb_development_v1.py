"""Phase 13.8E.6: decode frozen original-video WASB heatmaps only."""
from pathlib import Path
from functools import lru_cache
import argparse
import json
import subprocess
import time
import math

import numpy as np
import pandas as pd

BASE = Path('experiments/temporal_ball_v1')
DATA = Path('output/independent_validation')
CAP = DATA / 'wasb_development_001_capture_round_001'
OUT = DATA / 'wasb_development_001_combination_round_001'
CAP_SHA = '641c5472202c228ddf3ce2c7df971e440ca2e2a032567f0f02d4e5989c15bace'
INV_SHA = '0e6bc9fc6d7573dae74c6b28620764dbd291ddaed44ed248ad8a7686b28e8978'
CAP_RUNNER_SHA = '9d8d9a580f6850d63b53331110291e79075c28b8fd02e2d91e85c72f1f21219c'
RALLY = 'development_001'
N = 214
WIDTH, HEIGHT = 1920, 1080
CONFIGS = [('maximum', .50), ('maximum', .30), ('original', .30)]
PRED_FIELDS = ['rally','frame','method','threshold','context_count','detected','x','y','score','peak_probability','candidate_count']
CAND_FIELDS = ['rally','frame','method','threshold','candidate_rank','selected','x','y','heatmap_mass','peak_probability','component_pixels','model_x','model_y']


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def decode_frame(frame, contexts, original_channel, inverse, combine, decoder):
    combined = combine(contexts, original_channel)
    predictions, candidates = [], []
    for method, threshold in CONFIGS:
        found = decoder(combined[method], inverse, WIDTH, HEIGHT, threshold)
        key = dict(rally=RALLY, frame=frame, method=method, threshold=threshold)
        for rank, cand in enumerate(found, 1):
            require(0 <= cand['x'] < WIDTH and 0 <= cand['y'] < HEIGHT, 'Candidate outside image')
            require(threshold < cand['peak_probability'] <= 1, 'Invalid candidate peak')
            candidates.append(dict(**key, candidate_rank=rank, selected=rank == 1, **cand))
        best = found[0] if found else None
        predictions.append(dict(**key, context_count=len(contexts), detected=best is not None,
                                x=best['x'] if best else math.nan, y=best['y'] if best else math.nan,
                                score=best['heatmap_mass'] if best else math.nan,
                                peak_probability=best['peak_probability'] if best else math.nan,
                                candidate_count=len(found)))
    return predictions, candidates


def synthetic_test(combine, decoder):
    a = np.zeros((288,512), dtype=np.float32)
    b = a.copy(); a[10,20] = .4; b[10,20] = .8
    inverse = np.array([[1.,0.,0.],[0.,1.,0.]])
    p, c = decode_frame(213, {0:a,2:b}, 2, inverse, combine, decoder)
    require([r['detected'] for r in p] == [True,True,True], 'Detection failed')
    require(all(r['x']==20 and r['y']==10 for r in p), 'Coordinate failed')
    require(all(r['peak_probability'] > .79 for r in p), 'Tail original channel failed')
    p, c = decode_frame(5, {0:a,2:b}, 0, inverse, combine, decoder)
    require(p[2]['peak_probability'] < .41 and p[0]['peak_probability'] > .79, 'Original vs maximum failed')
    p, c = decode_frame(0, {0:a}, 0, inverse, combine, decoder)
    require([r['detected'] for r in p] == [False,True,True], 'Single context or threshold failed')
    p, c = decode_frame(0, {0:np.zeros_like(a)}, 0, inverse, combine, decoder)
    require(not c and all(not r['detected'] and math.isnan(r['x']) for r in p), 'Missing output failed')
    print('Synthetic decoder checks: PASS')


def run(mode):
    # Verify the capture runner before importing it or its dependencies.
    import hashlib
    require(hashlib.sha256((BASE/'capture_wasb_development_v1.py').read_bytes()).hexdigest()==CAP_RUNNER_SHA, 'Capture runner changed')
    from . import capture_wasb_development_v1 as capture
    require(not OUT.exists() and not OUT.is_symlink(), 'Preserve existing output directory')
    expected = capture.immutable_inputs()
    expected.update({str(CAP/'capture_manifest.json'):CAP_SHA, str(CAP/'fingerprints.sha256'):INV_SHA,
                     str(Path(__file__).resolve()):capture.sha256(__file__)})
    capture.check_hashes(expected)
    manifest = json.loads((CAP/'capture_manifest.json').read_text())
    require(manifest['rally']==RALLY and manifest['dataset_role']=='original_development_diagnostic', 'Capture identity mismatch')
    require(all(manifest[k] is False for k in ('annotation_access','ground_truth_access','accuracy_evaluated','production_promotion')), 'Invalid capture provenance')
    require(manifest['video']==dict(path=str(capture.VIDEO),sha256=capture.VIDEO_SHA,width=WIDTH,height=HEIGHT,fps=30.,reported_total_frames=N,decoded_frames=N,start_frame=0,end_frame=N-1), 'Video metadata mismatch')
    require(manifest['forward_passes']==212 and manifest['context_maps']==636, 'Capture counts mismatch')
    capture.check_hashes(manifest['source_fingerprints'])
    expected.update(manifest['source_fingerprints'])
    from . import run_wasb_v1 as original
    from . import run_wasb_overlapping_v1 as overlap
    from . import combine_wasb_contexts_v1 as combination
    from .adapter_v2 import affine_matrices, decode_heatmap
    import cv2
    require(overlap.environment()==manifest['environment'], 'Runtime changed')
    require(manifest['settings']==dict(device='cpu',torch_threads=4,torch_interop_threads=1,opencv_threads=1,seed=0,window_length=3,stride=1,boundary_padding=False,preprocessing='upstream centered affine'), 'Capture settings changed')
    cv2.setNumThreads(1)
    windows, original_windows, mapping, counts = capture.plan(N, original.plan_windows, overlap.make_windows)
    require(manifest['original_windows']==original_windows and manifest['original_frame_mapping']=={str(f):v for f,v in mapping.items()} and manifest['context_counts']==counts, 'Window plan mismatch')
    records = manifest['windows']
    require(len(records)==len(windows)==212, 'Incomplete record list')
    journal = [json.loads(line) for line in (CAP/'capture_journal.jsonl').read_text().splitlines()]
    require(journal==records, 'Journal mismatch')
    inventory = {}
    for line in (CAP/'fingerprints.sha256').read_text().splitlines():
        digest, name = line.split('  ',1)
        require(name not in inventory and Path(name).name==name, 'Invalid inventory entry')
        inventory[name] = digest
    required = {'capture_manifest.json':CAP_SHA, 'capture_journal.jsonl':capture.sha256(CAP/'capture_journal.jsonl')}
    for i, row in enumerate(records):
        name = f'{RALLY}_window_{i:06d}.npz'
        require(row['rally']==RALLY and row['file']==name and row['input_frames']==list(range(i,i+3)), 'Window record mismatch')
        required[name] = row['sha256']
    require(inventory==required, 'Capture inventory mismatch')
    expected.update({str(CAP/name):digest for name,digest in inventory.items()})
    capture.check_hashes(expected)
    combination.self_test()
    synthetic_test(combination.combine, decode_heatmap)
    print('Frozen capture and window mapping: PASS')
    if mode=='preflight':
        print('=== PHASE 13.8E.6 PREFLIGHT PASSED ===')
        return
    started = time.perf_counter()
    _, inverse_expected = affine_matrices(WIDTH, HEIGHT)
    loaded = set()
    @lru_cache(maxsize=3)
    def get_window(first):
        row = records[first]
        path = CAP/row['file']
        require(capture.sha256(path)==row['sha256'], 'Window hash changed')
        with np.load(path, allow_pickle=False) as cache:
            require(cache['input_frames'].tolist()==row['input_frames'], 'Window indices changed')
            maps = cache['probabilities']
            inverse = cache['inverse_affine']
        combination.validate_maps(maps,(3,288,512))
        require(inverse.shape==(2,3) and np.allclose(inverse,inverse_expected,rtol=0,atol=1e-12), 'Affine mismatch')
        require([float(m.max()) for m in maps]==row['channel_peak_probabilities'], 'Peak provenance mismatch')
        loaded.add(first)
        return maps
    predictions, candidates, contexts_inventory = [], [], []
    for frame in range(N):
        contexts = {frame-first:get_window(first)[frame-first] for first in range(max(0,frame-2),min(frame,N-3)+1)}
        channel = mapping[frame]['channel']
        require(mapping[frame]['window_start']==frame-channel and channel in contexts and len(contexts)==counts[frame], 'Context mapping failed')
        p,c = decode_frame(frame,contexts,channel,inverse_expected,combination.combine,decode_heatmap)
        predictions.extend(p); candidates.extend(c)
        contexts_inventory.append(dict(rally=RALLY,frame=frame,context_count=len(contexts),original_channel=channel,
             channel_0_available=0 in contexts,channel_1_available=1 in contexts,channel_2_available=2 in contexts))
        if (frame+1)%50==0 or frame==N-1:
            print(f'Decoded {frame+1}/{N} frames',flush=True)
    get_window.cache_clear()
    require(loaded==set(range(212)), 'Incomplete cache use')
    pred = pd.DataFrame(predictions,columns=PRED_FIELDS)
    cand = pd.DataFrame(candidates,columns=CAND_FIELDS)
    ctx = pd.DataFrame(contexts_inventory)
    keys = ['rally','frame','method','threshold']
    require(len(pred)==642 and not pred.duplicated(keys).any(), 'Prediction keys mismatch')
    require(not cand.duplicated(keys+['candidate_rank']).any(), 'Candidate keys mismatch')
    require(len(ctx)==214 and int(ctx.context_count.sum())==636, 'Context inventory mismatch')
    require(np.array_equal(pred.detected.to_numpy(),pred.candidate_count.gt(0).to_numpy()), 'Detection flags mismatch')
    require(int(pred.candidate_count.sum())==len(cand), 'Candidate counts mismatch')
    for method, threshold in CONFIGS:
        track = pred.loc[pred.method.eq(method)&pred.threshold.eq(threshold)]
        np.testing.assert_array_equal(track.frame.to_numpy(),np.arange(N))
    if len(cand):
        counts_actual = cand.groupby(keys).size().rename('actual_count').reset_index()
        check = pred.merge(counts_actual,on=keys,how='left',validate='one_to_one')
        require(check.actual_count.fillna(0).eq(check.candidate_count).all(),'Per-frame candidate counts mismatch')
        selected = cand.loc[cand.selected].sort_values(keys).reset_index(drop=True)
        observed = pred.loc[pred.detected].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(selected[keys+['x','y','peak_probability']], observed[keys+['x','y','peak_probability']],check_dtype=False)
        np.testing.assert_array_equal(selected.heatmap_mass,observed.score)
    summary = pred.groupby(['method','threshold']).agg(frames=('frame','size'),observations=('detected','sum'),candidate_records=('candidate_count','sum')).reset_index()
    summary['coverage_pct']=100*summary.observations/summary.frames
    capture.check_hashes(expected)
    require(capture.snapshot()==capture.EXPECTED_GIT,'Git changed')
    OUT.mkdir(parents=False,exist_ok=False)
    tables = {'combined_predictions.csv':pred,'combined_candidates.csv':cand,'context_inventory.csv':ctx,'combination_summary.csv':summary}
    for name, table in tables.items():
        table.to_csv(OUT/name,index=False,mode='x')
    result = dict(phase='13.8E.6',rally=RALLY,dataset_role='original_development_diagnostic',video=manifest['video'],
        annotation_access=False,ground_truth_access=False,accuracy_evaluated=False,neural_inference_executed=False,production_promotion=False,
        capture_manifest_sha256=CAP_SHA,capture_inventory_sha256=INV_SHA,decoder_sha256=capture.sha256(__file__),
        configurations=[dict(method=m,threshold=t) for m,t in CONFIGS],threshold_operator='>',selection='maximum heatmap mass',
        original_tail_policy='overlapping final real triplet',frames=N,context_maps=636,processing_seconds=time.perf_counter()-started,
        source_fingerprints=expected,git_diff_sha256=list(capture.EXPECTED_GIT),
        outputs={name:{'sha256':capture.sha256(OUT/name),'rows':len(table)} for name,table in tables.items()})
    original.write_json(OUT/'combination_manifest.json',result)
    original.write_fingerprints(OUT,'fingerprints.sha256',[*tables,'combination_manifest.json'])
    subprocess.run(['shasum','-a','256','-c','fingerprints.sha256'],cwd=OUT,check=True)
    capture.check_hashes(expected)
    require(capture.snapshot()==capture.EXPECTED_GIT,'Git changed after decoding')
    print('\n=== ORIGINAL VIDEO DETECTOR COVERAGE (NOT ACCURACY) ===')
    print(summary.round(3).to_string(index=False))
    print('Prediction records:',len(pred),'| Candidate records:',len(cand))
    print('Original final-frame source:',mapping[213])
    print('Manifest SHA-256:',capture.sha256(OUT/'combination_manifest.json'))
    print('Prediction SHA-256:',capture.sha256(OUT/'combined_predictions.csv'))
    print('Inventory SHA-256:',capture.sha256(OUT/'fingerprints.sha256'))
    print('No annotations accessed. No neural inference. Git unchanged.')
    print('Output:',OUT)
    print('=== PHASE 13.8E.6 DETECTOR PREDICTIONS FROZEN ===')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['preflight','decode'])
    run(parser.parse_args().mode)
