"""Phase 13.8E.7: apply the frozen reconstruction rules to development_001.
No annotations, evaluation data, model inference, or existing-file writes.
"""
from pathlib import Path
import copy
import hashlib
import json
import subprocess
import time

import numpy as np
import pandas as pd

DATA = Path('output/independent_validation')
BASE = Path('experiments/temporal_ball_v1')
COMB = DATA / 'wasb_development_001_combination_round_001'
PREVIOUS = DATA / 'wasb_reconstruction_round_001'
OUT = DATA / 'wasb_development_001_reconstruction_round_001'
EXPECTED = {
    BASE/'reconstruct_wasb_v1.py': '3a9a9e6607df18c2a3fea51054840b182193033d42ea5bac8d5a893b8f7fd5c6',
    BASE/'decode_wasb_development_v1.py': 'fde935b6a0a26d2af8ad8f7c60ad7b6a8ef3179c86f2b492cdcb018485eba1ab',
    COMB/'combination_manifest.json': '3bc3a4f39d94f6b85b6fa525141045908d758d534b9855bc0089148ece480562',
    COMB/'combined_predictions.csv': '84ebb6618f8676c6842a4c9d6936934f3d8abb1b35542f9d848a90f80a7f04ee',
    COMB/'fingerprints.sha256': 'bd7acc634ca181a7c33952b49e72db7780a9025bd91a2d698422e3c12de3e01d',
    PREVIOUS/'manifest.json': 'bad8946fd78afe04850ecfb4d5c8d066bf497bab2ced264e8c1427f2125b851b',
    PREVIOUS/'fingerprints.sha256': 'f6a8577e97395d1d0274f29c4090445a64b2a687def001781fe043e7d3585a7d',
    DATA/'wasb_development_001_capture_round_001/capture_manifest.json': '641c5472202c228ddf3ce2c7df971e440ca2e2a032567f0f02d4e5989c15bace',
    Path('reference_ai/input_videos/input_video.mp4'): '5f2584a2010864d5d8624c325d7f0571d48bd0756164657ef603dc8a97bab22d',
}
COUNTS = {'maximum_050':209, 'maximum_030':210, 'original_030':208}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(hashes):
    for path, digest in hashes.items():
        require(sha(path) == digest, f'Fingerprint changed: {path}')


def run():
    started = time.perf_counter()
    require(not OUT.exists() and not OUT.is_symlink(), f'Output already exists: {OUT}')
    verify(EXPECTED)
    from . import reconstruct_wasb_v1 as recon
    cfg, git_before = recon.verify_config()
    manifest = json.loads((COMB/'combination_manifest.json').read_text())
    previous = json.loads((PREVIOUS/'manifest.json').read_text())
    require(manifest['annotation_access'] is False and manifest['ground_truth_access'] is False and manifest['accuracy_evaluated'] is False, 'Unexpected detector provenance')
    require(manifest['capture_manifest_sha256'] == EXPECTED[DATA/'wasb_development_001_capture_round_001/capture_manifest.json'], 'Capture provenance mismatch')
    require(manifest['decoder_sha256'] == EXPECTED[BASE/'decode_wasb_development_v1.py'], 'Decoder provenance mismatch')
    require(manifest['rally']=='development_001' and manifest['frames']==214, 'Unexpected dataset')
    video = manifest['video']
    require((video['width'],video['height'],video['start_frame'],video['end_frame'])==(1920,1080,0,213), 'Unexpected geometry or interval')
    require(video['sha256']==EXPECTED[Path('reference_ai/input_videos/input_video.mp4')], 'Video provenance mismatch')
    require(previous['config_sha256']==recon.CONFIG_SHA and previous['runner_sha256']==EXPECTED[BASE/'reconstruct_wasb_v1.py'], 'Previous reconstruction provenance mismatch')
    require(previous['annotation_access'] is False, 'Unexpected previous annotation access')
    require(set(manifest['outputs'])=={'combined_predictions.csv','combined_candidates.csv','context_inventory.csv','combination_summary.csv'}, 'Unexpected detector outputs')
    require(set(previous['outputs'])=={'predictions.csv','gap_audit.csv','summary.csv'}, 'Unexpected previous outputs')
    hashes = dict(EXPECTED)
    for root, record in [(COMB,manifest),(PREVIOUS,previous)]:
        for name, info in record['outputs'].items():
            path = root/name
            if path in hashes:
                require(hashes[path]==info['sha256'], 'Conflicting output fingerprints')
            hashes[path]=info['sha256']
        subprocess.run(['shasum','-a','256','-c','fingerprints.sha256'],cwd=root,check=True)
    script_hash = sha(__file__)
    verify(hashes)
    # Only image bounds differ. Keep all numerical filtering and reconstruction rules.
    effective = copy.deepcopy(cfg)
    effective['image_width'],effective['image_height']=video['width'],video['height']
    require({k:v for k,v in effective.items() if k not in ('image_width','image_height')}=={k:v for k,v in cfg.items() if k not in ('image_width','image_height')}, 'Algorithm rules changed')
    pred = pd.read_csv(COMB/'combined_predictions.csv',float_precision='round_trip')
    keys = ['rally','frame','method','threshold']
    require(list(pred.columns)==recon.COLUMNS and len(pred)==642 and not pred.duplicated(keys).any(), 'Prediction schema/keys mismatch')
    require(set(pred.rally)=={'development_001'}, 'Unexpected rally')
    tables,audits,summaries=[],[],[]
    for d in cfg['detectors']:
        track=pred.loc[pred.method.eq(d['method']) & pred.threshold.eq(d['threshold'])].sort_values('frame').reset_index(drop=True)
        np.testing.assert_array_equal(track.frame.to_numpy(),np.arange(214))
        before=track.copy(deep=True)
        result,audit,summary=recon.reconstruct_track(track,effective,d['id'])
        pd.testing.assert_frame_equal(track,before,check_exact=True)
        pd.testing.assert_frame_equal(result[recon.COLUMNS],before,check_exact=True)
        require(summary['raw_observed']==COUNTS[d['id']], 'Raw count changed')
        tables.append(result); audits.extend(audit); summaries.append(summary)
    positions=pd.concat(tables,ignore_index=True)
    gap_table=pd.DataFrame(audits)
    summary_table=pd.DataFrame(summaries)
    require(len(positions)==642 and not positions.duplicated(keys).any(),'Output keys mismatch')
    pd.testing.assert_frame_equal(positions[recon.COLUMNS].sort_values(keys).reset_index(drop=True),pred.sort_values(keys).reset_index(drop=True),check_exact=True)
    def xy(prefix):
        return positions[[prefix+'_x',prefix+'_y']].to_numpy(dtype=float)
    raw,filtered,added,final=[xy(p) for p in ('raw','filtered','reconstructed','final')]
    for a in (raw,filtered,added,final):
        recon.validate_xy(a)
        require(recon.in_image(a[recon.present(a)],effective),'Coordinate outside native image')
    obs,keep,fill,usable=map(recon.present,(raw,filtered,added,final))
    rejected=obs & ~keep
    require(not (keep & ~obs).any() and not (fill & obs).any() and not usable[rejected].any(),'Invalid stage transition')
    np.testing.assert_array_equal(raw,positions[['x','y']].to_numpy(dtype=float))
    np.testing.assert_array_equal(raw[keep],filtered[keep])
    np.testing.assert_array_equal(raw[keep],final[keep])
    np.testing.assert_array_equal(added[fill],final[fill])
    np.testing.assert_array_equal(usable,keep|fill)
    np.testing.assert_array_equal(positions.position_state.to_numpy(),np.select([keep,fill,rejected],['observed','reconstructed','rejected'],default='missing'))
    r=cfg['reconstruction']
    accepted=gap_table.loc[gap_table.accepted]
    require(int(accepted.gap_length.sum())==int(fill.sum()),'Accepted gap count mismatch')
    for row in accepted.to_dict('records'):
        require(not row['contains_rejected'] and 1<=row['gap_length']<=r['max_gap'],'Invalid gap acceptance')
        require(row['minimum_anchor_peak']>=r['minimum_anchor_peak_probability'],'Weak anchor')
        require(0<=row['estimated_noise_px']<r['maximum_noise_px_exclusive'],'Invalid noise')
        for field,limit in [('anchor_fit_residual_px','maximum_anchor_fit_residual_px'),('directional_disagreement_px','maximum_directional_disagreement_px'),('motion_change_px_per_frame','maximum_velocity_change_px_per_frame'),('hybrid_disagreement_px','maximum_hybrid_disagreement_px'),('distance_from_left_fit_px','maximum_distance_from_each_directional_fit_px'),('distance_from_right_fit_px','maximum_distance_from_each_directional_fit_px')]:
            require(0<=row[field]<=r[limit],f'Accepted gap violates {field}')
        k=r['minimum_contiguous_anchors_per_side']
        left=list(range(row['start_frame']-k,row['start_frame']))
        right=list(range(row['end_frame']+1,row['end_frame']+k+1))
        require(json.loads(row['left_anchor_frames'])==left and json.loads(row['right_anchor_frames'])==right,'Anchor indices mismatch')
        track=positions.loc[positions.detector_id.eq(row['detector_id'])].set_index('frame')
        require(track.loc[left+right,'position_state'].eq('observed').all(),'Invalid anchor state')
        require(track.loc[row['start_frame']:row['end_frame'],'position_state'].eq('reconstructed').all(),'Partial gap acceptance')
    recon.verify_config(); verify(hashes)
    require(sha(__file__)==script_hash and recon.git_snapshot()==git_before,'Source or Git changed')
    OUT.mkdir(parents=False,exist_ok=False)
    outputs={'predictions.csv':positions,'gap_audit.csv':gap_table,'summary.csv':summary_table}
    for name, table in outputs.items():
        table.to_csv(OUT/name,index=False,mode='x')
    saved=pd.read_csv(OUT/'predictions.csv',float_precision='round_trip')
    for prefix in ['raw','filtered','reconstructed','final']:
        np.testing.assert_array_equal(saved[[prefix+'_x',prefix+'_y']].to_numpy(dtype=float),xy(prefix))
    pd.testing.assert_frame_equal(saved[recon.COLUMNS],positions[recon.COLUMNS],check_dtype=False,check_exact=True)
    result=dict(phase='13.8E.7',dataset_role='original_development_diagnostic',rally='development_001',video=video,
        algorithm_id=cfg['algorithm_id'],config_sha256=recon.CONFIG_SHA,runner_sha256=EXPECTED[BASE/'reconstruct_wasb_v1.py'],extension_sha256=script_hash,
        geometry_override={'image_width':1920,'image_height':1080},numerical_rules_changed=False,
        input_sha256={str(p):h for p,h in hashes.items()},git_diff_sha256=list(git_before),numpy_version=np.__version__,pandas_version=pd.__version__,
        annotation_access=False,neural_inference=False,accuracy_evaluated=False,production_enabled=False,elapsed_seconds=time.perf_counter()-started,
        outputs={name:{'sha256':sha(OUT/name),'rows':len(table)} for name,table in outputs.items()})
    with (OUT/'manifest.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False); f.write('\n')
    with (OUT/'fingerprints.sha256').open('x') as f:
        for name in sorted([*outputs,'manifest.json']):
            f.write(f'{sha(OUT/name)}  {name}\n')
    subprocess.run(['shasum','-a','256','-c','fingerprints.sha256'],cwd=OUT,check=True)
    recon.verify_config(); verify(hashes)
    require(sha(__file__)==script_hash and recon.git_snapshot()==git_before,'Final integrity check failed')
    print('\n=== DEVELOPMENT RECONSTRUCTION (NOT ACCURACY) ===')
    print(summary_table.round(4).to_string(index=False))
    print('\n=== GAP DECISIONS ===')
    print(gap_table.groupby(['detector_id','reason']).agg(gaps=('gap_id','size'),frames=('gap_length','sum')).to_string())
    print('\n=== CHANGED POSITIONS ===')
    print(positions.loc[rejected|fill,['detector_id','frame','position_state','raw_x','raw_y','final_x','final_y','rejection_reason','reconstruction_method']].to_string(index=False))
    print('\n=== FROZEN FINGERPRINTS ===')
    for name in [*outputs,'manifest.json','fingerprints.sha256']:
        print(name,sha(OUT/name))
    print('All 642 raw records preserved. Existing sources, inputs and Git unchanged.')
    print('No annotations accessed. No neural inference. No production changes.')
    print('Output:',OUT)
    print('=== PHASE 13.8E.7 DEVELOPMENT PREDICTIONS FROZEN ===')


if __name__=='__main__':
    run()
