"""Phase 13.8E.5: capture the original development video's real WASB windows.
Run from CourtVision root. No annotation or accuracy data is read.
Only a new, exclusive capture directory is written in capture mode.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time

BASE = Path('experiments/temporal_ball_v1')
DATA = Path('output/independent_validation')
OUT = DATA / 'wasb_development_001_capture_round_001'
VIDEO = Path('reference_ai/input_videos/input_video.mp4')
VIDEO_SHA = '5f2584a2010864d5d8624c325d7f0571d48bd0756164657ef603dc8a97bab22d'
RALLY = 'development_001'
N = 214
EXPECTED_GIT = (
    'c6f0c481d8cc58473ff18195642ebaeef8cfd172edfdeccc67c82dc6bc11ef2a',
    'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
)
SOURCES = {
    'run_wasb_v1.py': '854e9d5217247c4806ce6941aae7b1b953cbccfb7a9e90ea032bcd9895d3c922',
    'run_wasb_overlapping_v1.py': 'c8c8daa707acf9115699b428d1be6ecb2017c3405e59a6a4e3514b84c3f6f2ed',
    'run_wasb_overlapping_full_v1.py': '80d28944e512d747a240b31e1075b6024fd1190038b560e864fcbecbefbc5adf',
    'combine_wasb_contexts_v1.py': 'e9b95def2b2bb7aef7938456cbb14f24f1e8ea49b488446bfb76b6a0be1bcf36',
    'reconstruct_wasb_v1.py': '3a9a9e6607df18c2a3fea51054840b182193033d42ea5bac8d5a893b8f7fd5c6',
    'adapter_v2.py': '2d5a2b89e8787eee02e25533c4d65ce13f19d52c3b712deb2eaac230fa9ac85e',
    'wasb_config.json': 'aaf97df05402604b9d3989f74383a2565a0a1feb38ff8a1c00e922e7404b4761',
    'source_manifest.json': 'c0d72717ccf793c4b6feda4d635bfb2c4a35dc7ef95219650e12c0305df8dfe7',
}
WEIGHTS = Path.home() / 'Library/Application Support/CourtVision/weights/wasb/wasb_tennis_best.pth.tar'
WEIGHTS_SHA = '9d391239ab10c733f8e5bfadf16ab72838e7a8ebc88e8ae2038501c03d42b4bb'
PRIOR = DATA / 'wasb_reconstruction_round_001'
COMBINATION = DATA / 'wasb_context_combination_round_001'
PRIOR_SMOKE = DATA / 'wasb_overlapping_smoke_round_001/capture_manifest.json'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def snapshot():
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    return tuple(hashlib.sha256(subprocess.check_output(['git', *args], env=env)).hexdigest()
                 for args in (['diff', '--cached', '--binary'], ['diff', '--binary']))


def check_hashes(expected):
    for path, digest in expected.items():
        require(sha256(path) == digest, f'Fingerprint mismatch: {path}')


def immutable_inputs():
    require(snapshot() == EXPECTED_GIT, 'Git fingerprints changed')
    expected = {str(BASE / name): digest for name, digest in SOURCES.items()}
    expected.update({
        str(VIDEO): VIDEO_SHA, str(WEIGHTS): WEIGHTS_SHA,
        'configs/tracking_v1_frozen.json': 'e170666084d1d6823427b2a4918edd8a032e707cca08e73a1fe7c248371e3fa2',
        'configs/wasb_overlapping_experimental_v1.json': '6a496dc8bf3a1254f7b804ba84389ba0fdeb209e224ed0a3d1ff44147acbf486',
        'configs/wasb_reconstruction_experimental_v1.json': 'a5961bfc7f35f440a6eea45f27b6207747e5f4be4f315f3a5b432cbff09db230',
        str(PRIOR / 'manifest.json'): 'bad8946fd78afe04850ecfb4d5c8d066bf497bab2ced264e8c1427f2125b851b',
        str(PRIOR / 'predictions.csv'): 'bf4b7859b0bd24c64966320a1adb9390d6d46c15e9f624da3472d0ea501000d0',
        str(PRIOR / 'gap_audit.csv'): 'f5565ced807cebfa60349be24a6bfbce0d76d651e0ed49ed6ba3b304397f6ddc',
        str(PRIOR / 'summary.csv'): '4f9b2a012ead9a97c8b9dc7a1bda57310ad405abc9a5000f85680cd166819110',
        str(PRIOR / 'fingerprints.sha256'): 'f6a8577e97395d1d0274f29c4090445a64b2a687def001781fe043e7d3585a7d',
        str(COMBINATION / 'combination_manifest.json'): '2d8c6f1f66f8ebd385a5f8912aabca9c64160ac7bd25e752b0077199b3bc18f3',
        str(PRIOR_SMOKE): '080af84ff223dd355d22bac688edc106ebd948755fa3e1935fa513d927c44147',
        str(Path(__file__).resolve()): sha256(__file__),
    })
    check_hashes(expected)
    source_manifest = json.loads((BASE/'source_manifest.json').read_text())
    require(source_manifest['commit'] == '923462cacdeb3353b84ddebdedb3f4b7a8553b0f', 'Upstream revision mismatch')
    for entry in source_manifest['files']:
        expected[str(BASE / entry['local_path'])] = entry['sha256']
    cfg = json.loads(Path('configs/wasb_reconstruction_experimental_v1.json').read_text())
    expected.update(cfg['provenance']['input_sha256'])
    expected.update(cfg['provenance']['source_sha256'])
    check_hashes(expected)
    return expected


def plan(n, original_planner, overlapping_planner):
    starts = list(range(n-2))
    windows = overlapping_planner(starts)
    require([w['input_frames'] for w in windows] == [list(range(i,i+3)) for i in starts], 'Overlapping window plan mismatch')
    original = original_planner(0, n-1, n)
    mapping = {}
    for window in original:
        indices = window['input_frames']
        require(indices[0] in starts and indices == list(range(indices[0], indices[0]+3)), 'Original window not reusable')
        for f in window['retained_frames']:
            require(f not in mapping, 'Duplicate original frame')
            mapping[f] = {'window_start': indices[0], 'channel': indices.index(f)}
    require(list(mapping) == list(range(n)), 'Original frame alignment failed')
    counts = [sum(s <= f <= s+2 for s in starts) for f in range(n)]
    require(counts == [1,2]+[3]*(n-4)+[2,1], 'Context counts mismatch')
    return windows, original, mapping, counts


def preflight():
    require(not OUT.exists() and not OUT.is_symlink(), f'Preserve existing output: {OUT}')
    expected = immutable_inputs()
    # Only inspect inference/capture manifests in WASB directories, not evaluations.
    matches = []
    for name in ('capture_manifest.json', 'inference_manifest.json'):
        for path in Path('output').rglob(name):
            if 'wasb' in str(path).lower() and VIDEO_SHA.encode() in path.read_bytes():
                matches.append(str(path))
    require(not matches, f'Existing matching WASB capture(s); inspect for reuse before inference: {matches}')
    free = shutil.disk_usage(DATA).free
    require(free >= 2*1024**3, f'Less than 2 GiB free: {free/1024**3:.3f} GiB')
    import cv2
    import numpy as np
    from . import run_wasb_v1 as original
    from . import run_wasb_overlapping_v1 as overlap
    require(overlap.environment() == json.loads(PRIOR_SMOKE.read_text())['environment'], 'Runtime differs from frozen WASB smoke environment')
    expected.update(original.verify_sources(VIDEO.resolve(), VIDEO_SHA))
    windows, original_windows, mapping, counts = plan(N, original.plan_windows, overlap.make_windows)
    require(len(windows) == 212 and len(original_windows) == 72, 'Unexpected window count')
    require(mapping[213] == {'window_start':211,'channel':2}, 'Final original tail mismatch')
    require(mapping[212] == {'window_start':210,'channel':2}, 'Penultimate original mapping mismatch')
    cap = cv2.VideoCapture(str(VIDEO))
    try:
        require(cap.isOpened(), 'Video could not be opened')
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        require(width > 0 and height > 0 and math.isfinite(fps) and fps > 0, 'Invalid video metadata')
        require(reported == N, f'Expected exactly {N} frames; reported {reported}. Verify interval before capture.')
        decoded = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            require(frame is not None and frame.shape == (height,width,3) and frame.dtype == np.uint8, 'Unexpected video frame')
            decoded += 1
            require(decoded <= N, 'More frames than expected')
        require(decoded == N, f'Decoded {decoded} frames, expected {N}')
    finally:
        cap.release()
    check_hashes(expected)
    require(snapshot() == EXPECTED_GIT, 'Git changed during preflight')
    meta = {'path': str(VIDEO), 'sha256': VIDEO_SHA, 'width': width, 'height': height,
            'fps': fps, 'reported_total_frames': reported, 'decoded_frames': decoded, 'start_frame':0, 'end_frame':N-1}
    print('\n=== DEVELOPMENT CAPTURE PREFLIGHT ===')
    print(json.dumps(meta, indent=2))
    print(f'Free disk space: {free/1024**3:.3f} GiB')
    print('Unique windows:', len(windows), '| Original control windows:', len(original_windows))
    print('Original tail:', original_windows[-1])
    print('Context counts:', {k:counts.count(k) for k in (1,2,3)})
    print('Existing fingerprints and WASB runtime verified. No matching WASB captures found.')
    return expected, meta, windows, original_windows, mapping, counts


def capture():
    expected, meta, windows, original_windows, mapping, counts = preflight()
    import cv2
    import numpy as np
    from . import run_wasb_overlapping_v1 as overlap
    overlap.configure_runtime()
    model = overlap.load_wasb(overlap.CHECKPOINT, overlap.CHECKPOINT_HASH)
    require(sum(p.numel() for p in model.parameters()) == 1481427, 'Parameter count mismatch')
    require(not model.training and all(p.device.type == 'cpu' for p in model.parameters()), 'Unexpected model mode/device')
    check_hashes(expected)
    OUT.mkdir(parents=False, exist_ok=False)
    records = []
    reference_inverse = None
    started = time.perf_counter()
    cap = cv2.VideoCapture(str(VIDEO))
    try:
        overlap.check_video(cap, {'video':meta})
        with (OUT/'capture_journal.jsonl').open('x') as journal:
            for w, frames, decode_seconds in overlap.decode_windows(cap, windows, meta['width'], meta['height']):
                indices = w['input_frames']
                require(indices[0] == len(records), 'Window order mismatch')
                begin = time.perf_counter()
                raw, maps, inverse = overlap.infer_window(model, frames)
                elapsed = time.perf_counter()-begin
                if reference_inverse is None:
                    reference_inverse = inverse.copy()
                require(np.allclose(inverse, reference_inverse, atol=1e-12, rtol=0), 'Inverse affine changed')
                name, digest = overlap.save_window(OUT, RALLY, indices, raw, maps, inverse)
                row = {'rally':RALLY, 'input_frames':indices, 'file':name, 'sha256':digest,
                       'decode_seconds':decode_seconds, 'inference_seconds':elapsed,
                       'channel_peak_probabilities':[float(m.max()) for m in maps]}
                journal.write(json.dumps(row, allow_nan=False)+'\n'); journal.flush()
                records.append(row)
                if len(records) == 1 or len(records)%10 == 0 or len(records)==len(windows):
                    print(f'{len(records)}/{len(windows)} | {indices} | {elapsed:.3f}s', flush=True)
    finally:
        cap.release()
    require([r['input_frames'][0] for r in records] == list(range(N-2)), 'Incomplete capture')
    check_hashes({str(OUT/r['file']):r['sha256'] for r in records})
    check_hashes(expected)
    require(snapshot() == EXPECTED_GIT, 'Git changed during capture')
    manifest = {'phase':'13.8E.5', 'rally':RALLY, 'dataset_role':'original_development_diagnostic',
                'video':meta, 'model':'WASB tennis HRNet', 'model_parameters':1481427,
                'upstream_commit':overlap.UPSTREAM_COMMIT, 'checkpoint_usage':'local academic evaluation only',
                'annotation_access':False, 'ground_truth_access':False, 'accuracy_evaluated':False,
                'production_promotion':False, 'environment':overlap.environment(),
                'settings':{'device':'cpu','torch_threads':4,'torch_interop_threads':1,'opencv_threads':1,
                            'seed':0,'window_length':3,'stride':1,'boundary_padding':False,
                            'preprocessing':'upstream centered affine'},
                'forward_passes':len(records),'context_maps':3*len(records), 'original_windows':original_windows,
                'original_frame_mapping':{str(f):v for f,v in mapping.items()},
                'context_counts':counts, 'windows':records,
                'inference_seconds':sum(r['inference_seconds'] for r in records),
                'wall_seconds':time.perf_counter()-started, 'source_fingerprints':expected,
                'git_diff_sha256':list(EXPECTED_GIT)}
    overlap.write_json(OUT/'capture_manifest.json', manifest)
    overlap.write_fingerprints(OUT,'fingerprints.sha256', [r['file'] for r in records]+['capture_journal.jsonl','capture_manifest.json'])
    subprocess.run(['shasum','-a','256','-c','fingerprints.sha256'], cwd=OUT, check=True, stdout=subprocess.DEVNULL)
    check_hashes(expected)
    require(snapshot()==EXPECTED_GIT, 'Git changed after capture')
    print('\n=== ORIGINAL DEVELOPMENT CAPTURE FROZEN ===')
    print('Forward passes:',len(records),'| Context maps:',3*len(records))
    print('Manifest SHA-256:',sha256(OUT/'capture_manifest.json'))
    print('Fingerprint inventory SHA-256:',sha256(OUT/'fingerprints.sha256'))
    print('Capture storage MiB:',round(sum(p.stat().st_size for p in OUT.iterdir())/1024**2,2))
    print('All capture fingerprints: PASS')
    print('No annotations accessed. No accuracy evaluation. No prior files overwritten.')
    print('Output:',OUT)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['preflight','capture'])
    args=parser.parse_args()
    if args.mode=='preflight':
        preflight()
        print('=== PHASE 13.8E.5 PREFLIGHT PASSED ===')
    else:
        capture()


if __name__=='__main__':
    main()
