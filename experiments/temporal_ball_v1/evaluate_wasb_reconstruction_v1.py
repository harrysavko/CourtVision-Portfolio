"""Retrospective Phase 13.8F only. Never import this in inference."""
from pathlib import Path
import hashlib, json, subprocess
import numpy as np
import pandas as pd

ROOT=Path('output/independent_validation')
OUT=ROOT/'wasb_reconstruction_evaluation_round_001'
CONFIG=Path('configs/wasb_reconstruction_experimental_v1.json')
GIT=('c6f0c481d8cc58473ff18195642ebaeef8cfd172edfdeccc67c82dc6bc11ef2a','e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855')
PIN={
'wasb_reconstruction_round_001':('manifest.json','bad8946fd78afe04850ecfb4d5c8d066bf497bab2ced264e8c1427f2125b851b'),
'wasb_development_001_reconstruction_round_001':('manifest.json','94285d9c3b827f765ef9570964d964e82dce5351a81131e7225763d2683ef7e0'),
'wasb_context_combination_round_001':('combination_manifest.json','2d8c6f1f66f8ebd385a5f8912aabca9c64160ac7bd25e752b0077199b3bc18f3'),
'wasb_development_001_combination_round_001':('combination_manifest.json','3bc3a4f39d94f6b85b6fa525141045908d758d534b9855bc0089148ece480562'),
'wasb_context_evaluation_round_001':('evaluation_manifest.json','7614403489ef92ff86f9fbe0e2dfa093f76e337f1b96547ee768c4cbbbee1776')}
# annotation path, pinned hash, video hash, original start, frame count, width, height, visible/uncertain/not_visible
CLIPS={
'development_001':(Path('output/real_validation/sample_match_001_annotations.csv'),'828fa27ec46aed4912747d2cb2a7a0c61ee4f09052dafcc66d2f9d60dc2433bc','5f2584a2010864d5d8624c325d7f0571d48bd0756164657ef603dc8a97bab22d',0,214,1920,1080,(213,1,0)),
'independent_001':(ROOT/'independent_001/annotations.csv','432121ca22a20d7b106165591d8e9bb4eca6f2e92b4e92b1fc2adba7206545e2','57a22cb2de9864c622bf37dde4ea1338385d53b154d43be47d49efc553a0e15b',15,300,1728,1080,(293,7,0)),
'independent_002':(ROOT/'independent_002/annotations.csv','680fec75d0326ef7ff1458b18878ee9e53d5ef23ff2d5e6c1799f81be2816b78','afb2ded4d985b3de9e1759a011792be760ae30439c56415b8fd19d67d7beb4a9',180,108,1728,1080,(97,7,4))}
KEY=['rally','frame','method','threshold']
DETECTORS={'maximum_050':('maximum',.5),'maximum_030':('maximum',.3),'original_030':('original',.3)}
HASHES={}
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p,h):
    require(sha(p)==h,f'Fingerprint mismatch: {p}'); HASHES[str(p)]=h

def git():
    return tuple(hashlib.sha256(subprocess.check_output(['git',*a])).hexdigest() for a in (['diff','--cached','--binary'],['diff','--binary']))
def read(p):return pd.read_csv(p,float_precision='round_trip')
def manifest(folder):
    name,h=PIN[folder]; path=ROOT/folder/name; verify(path,h)
    m=json.loads(path.read_text())
    for name,info in m['outputs'].items():
        verify(path.parent/name,info['sha256'] if isinstance(info,dict) else info)
    return m

def score(xy,truth,status):
    present=np.isfinite(xy).all(1); visible=status=='visible'; nv=status=='not_visible'; uncertain=status=='uncertain'
    require((present|np.isnan(xy).all(1)).all(),'Invalid position')
    e=np.full(len(xy),np.nan); e[present&visible]=np.linalg.norm(xy[present&visible]-truth[present&visible],axis=1)
    correct=present&visible&(e<=10); false=present&(nv|(visible&(e>10)))
    return present,e,correct,false

def pct(a,b):return 100*a/b if b else np.nan

def metrics(df,stage):
    present=df[f'{stage}_present'].to_numpy(bool); correct=df[f'{stage}_correct_10'].to_numpy(bool); false=df[f'{stage}_false_10'].to_numpy(bool)
    e=df[f'{stage}_error_px'].dropna().to_numpy(float); v=int(df.status.eq('visible').sum()); c=int(correct.sum()); f=int(false.sum())
    return dict(frames=len(df),visible=v,uncertain=int(df.status.eq('uncertain').sum()),not_visible=int(df.status.eq('not_visible').sum()),positions=int(present.sum()),coverage_pct=pct(present.sum(),len(df)),correct_10=c,confirmed_false_10=f,uncertain_positions=int((present&df.status.eq('uncertain')).sum()),confirmed_precision_pct=pct(c,c+f),recall_pct=pct(c,v),f1_pct=pct(2*c,c+f+v),rmse_px=float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,median_error_px=float(np.median(e)) if len(e) else np.nan,p95_error_px=float(np.percentile(e,95)) if len(e) else np.nan,max_error_px=float(e.max()) if len(e) else np.nan,candidate_oracle_recall_pct=pct(df.oracle_correct_10.sum(),v))

def main():
    require(not OUT.exists() and not OUT.is_symlink(),'Output already exists')
    require(git()==GIT,'Git changed')
    script_hash=sha(__file__)
    verify(CONFIG,'a5961bfc7f35f440a6eea45f27b6207747e5f4be4f315f3a5b432cbff09db230')
    for folder in PIN: manifest(folder)
    verify(ROOT/'wasb_reconstruction_round_001/predictions.csv','bf4b7859b0bd24c64966320a1adb9390d6d46c15e9f624da3472d0ea501000d0')
    verify(ROOT/'wasb_development_001_reconstruction_round_001/predictions.csv','5e2b1ac935f34cd76fdae0642e3d0497d35e38438e8cdcab274b26faa24aaa2b')
    pred=pd.concat([read(ROOT/f/'predictions.csv') for f in list(PIN)[:2]],ignore_index=True)
    raw=pd.concat([read(ROOT/f/'combined_predictions.csv') for f in list(PIN)[2:4]],ignore_index=True)
    cand=pd.concat([read(ROOT/f/'combined_candidates.csv') for f in list(PIN)[2:4]],ignore_index=True)
    require(len(pred)==1866 and not pred.duplicated(KEY).any(),'Invalid prediction inventory')
    raw=raw.merge(pred[KEY],on=KEY,validate='one_to_one'); cand=cand.merge(pred[KEY],on=KEY,validate='many_to_one')
    require(len(raw)==len(pred) and not cand.duplicated(KEY+['candidate_rank']).any(),'Invalid raw/candidate inventory')
    pd.testing.assert_frame_equal(pred[raw.columns].sort_values(KEY).reset_index(drop=True),raw.sort_values(KEY).reset_index(drop=True),check_dtype=False,check_exact=True)
    counts=cand.groupby(KEY).size().rename('actual_count').reset_index(); check=pred.merge(counts,on=KEY,how='left',validate='one_to_one'); require(check.actual_count.fillna(0).eq(check.candidate_count).all(),'Candidate count mismatch')
    # All prediction/candidate inputs loaded and fingerprinted before annotations.
    hist=read(ROOT/'wasb_context_evaluation_round_001/frame_errors.csv')
    truth_tables=[]
    for rally,(path,digest,video,start,n,w,h,status_counts) in CLIPS.items():
        verify(path,digest); a=read(path).sort_values('frame').reset_index(drop=True)
        require(list(a.columns)==['frame','ball_x','ball_y','status','video_sha256'],'Annotation schema')
        np.testing.assert_array_equal(a.frame.to_numpy(),np.arange(n))
        require(a.video_sha256.eq(video).all(),'Annotation video mismatch')
        require(a.status.isin(['visible','uncertain','not_visible']).all(),'Invalid status')
        require(tuple(int(a.status.eq(s).sum()) for s in ['visible','uncertain','not_visible'])==status_counts,'Unexpected annotation counts')
        xy=a[['ball_x','ball_y']].to_numpy(float); v=a.status.eq('visible').to_numpy()
        require(np.isfinite(xy[v]).all() and np.isnan(xy[~v]).all(),'Invalid truth')
        require(((xy[v]>=0)&(xy[v]<[w,h])).all(),'Truth outside video')
        a=a.rename(columns={'frame':'annotation_frame','ball_x':'truth_x','ball_y':'truth_y'}); a['frame']=a.annotation_frame+start; a['rally']=rally
        if rally!='development_001':
            mp=ROOT/rally/'predictions_v1/frame_map.csv'; mh=sha(mp); verify(mp,mh)
            m=read(mp).sort_values('frame'); np.testing.assert_array_equal(m.frame.to_numpy(),a.annotation_frame.to_numpy()); np.testing.assert_array_equal(m.original_frame.to_numpy(),a.frame.to_numpy())
            fields=['frame','annotation_frame','status','truth_x','truth_y']; old=hist.loc[hist.rally.eq(rally),fields].drop_duplicates().sort_values('frame').reset_index(drop=True)
            pd.testing.assert_frame_equal(old,a[fields],check_dtype=False,check_exact=False,atol=1e-8,rtol=0)
        truth_tables.append(a)
    truth=pd.concat(truth_tables,ignore_index=True); require(len(truth)==622,'Truth count')
    df=pred.merge(truth,on=['rally','frame'],validate='many_to_one'); require(len(df)==1866,'Truth join incomplete')
    for det,(method,t) in DETECTORS.items():
        d=df.loc[df.detector_id.eq(det)]; require(len(d)==622 and d.method.eq(method).all() and d.threshold.eq(t).all(),'Detector identity mismatch')
        for rally,(_,_,_,start,n,*_) in CLIPS.items():np.testing.assert_array_equal(np.sort(d.loc[d.rally.eq(rally),'frame']),np.arange(start,start+n))
    txy=df[['truth_x','truth_y']].to_numpy(float); statuses=df.status.to_numpy()
    for stage in ['raw','filtered','reconstructed','final']:
        p,e,c,f=score(df[[stage+'_x',stage+'_y']].to_numpy(float),txy,statuses)
        for label,value in [('present',p),('error_px',e),('correct_10',c),('false_10',f)]:df[stage+'_'+label]=value
    require(not df.reconstructed_present.any(),'Unexpected reconstruction: frozen run had zero')
    require(df.final_present.equals(df.filtered_present),'Final/filtered mismatch')
    require(int((df.raw_present&~df.filtered_present).sum())==7,'Unexpected rejection count')
    candidates=cand.merge(truth[['rally','frame','status','truth_x','truth_y']],on=['rally','frame'],validate='many_to_one')
    candidates['error_px']=np.where(candidates.status.eq('visible'),np.hypot(candidates.x-candidates.truth_x,candidates.y-candidates.truth_y),np.nan)
    minimum=candidates.groupby(KEY).error_px.min().rename('minimum_candidate_error_px').reset_index()
    df=df.merge(minimum,on=KEY,how='left',validate='one_to_one'); df['oracle_correct_10']=df.minimum_candidate_error_px.le(10)&df.status.eq('visible')
    # Check old raw metrics before scoring original clip.
    for det,(c,f,oracle) in {'maximum_050':(323,11,323),'maximum_030':(332,11,333),'original_030':(312,10,312)}.items():
        d=df.loc[df.detector_id.eq(det)&df.rally.ne('development_001')]; require((int(d.raw_correct_10.sum()),int(d.raw_false_10.sum()),int(d.oracle_correct_10.sum()))==(c,f,oracle),'Historical metric parity failed: '+det)
    print('Annotation alignment and historical raw metric parity: PASS')
    rows=[]; gates=[]
    for det in DETECTORS:
        for scope in [*CLIPS,'newer_rallies_pooled','all_three_pooled']:
            d=df.loc[df.detector_id.eq(det)]; d=d if scope=='all_three_pooled' else d.loc[d.rally.ne('development_001')] if scope=='newer_rallies_pooled' else d.loc[d.rally.eq(scope)]
            for stage in ['raw','filtered','final','reconstructed']:
                rows.append(dict(detector_id=det,scope=scope,stage=stage,**metrics(d,stage)))
            a,b=metrics(d,'raw'),metrics(d,'final'); lost=int((d.raw_correct_10&~d.final_correct_10).sum()); new=int((~d.raw_correct_10&d.final_correct_10).sum()); nf=int((~d.raw_false_10&d.final_false_10).sum()); removed=int((d.raw_false_10&~d.final_false_10).sum())
            checks=dict(min_precision=b['confirmed_precision_pct']>=95,min_recall=b['recall_pct']>=75,max_rmse=b['rmse_px']<=10,no_new_false=nf==0,no_lost_correct=lost==0,max_error_nonincrease=b['max_error_px']<=a['max_error_px'],recall_non_decrease=b['recall_pct']>=a['recall_pct'],precision_non_decrease=b['confirmed_precision_pct']>=a['confirmed_precision_pct'])
            gates.append(dict(detector_id=det,scope=scope,lost_correct=lost,new_correct=new,new_false=nf,removed_false=removed,reconstruction_precision_applicable=False,**checks,safety_gates_pass=all(checks.values()),measurable_improvement=new>0 or removed>0,detector_oracle_target_met=b['candidate_oracle_recall_pct']>=85))
    summary=pd.DataFrame(rows); decisions=pd.DataFrame(gates)
    rejected=df.loc[df.raw_present&~df.filtered_present,['detector_id','rally','frame','status','raw_x','raw_y','truth_x','truth_y','raw_error_px','raw_correct_10','raw_false_10','rejection_reason']].copy()
    rejected['outcome']=np.select([rejected.raw_correct_10,rejected.raw_false_10],['lost_correct','removed_confirmed_false'],default='uncertain')
    # Global improvement required, safety must pass on every individual clip and pooled scope.
    overall=[]
    for det in DETECTORS:
        g=decisions.loc[decisions.detector_id.eq(det)]; pooled=g.loc[g.scope.eq('all_three_pooled')].iloc[0]
        overall.append(dict(detector_id=det,all_scope_safety_pass=bool(g.safety_gates_pass.all()),pooled_improvement=bool(pooled.measurable_improvement),preprocessing_eligible_strict=bool(g.safety_gates_pass.all() and g.measurable_improvement.all()),preprocessing_eligible_pooled_improvement_only=bool(g.safety_gates_pass.all() and pooled.measurable_improvement),all_scope_detector_oracle_target_met=bool(g.detector_oracle_target_met.all())))
    overall=pd.DataFrame(overall)
    verify(Path(__file__),script_hash)
    for p,h in list(HASHES.items()):require(sha(p)==h,'Input changed: '+p)
    require(git()==GIT,'Git changed'); OUT.mkdir(exist_ok=False)
    tables={'metrics.csv':summary,'acceptance_checks.csv':decisions,'detector_decisions.csv':overall,'rejected_observations.csv':rejected,'frame_errors.csv':df,'candidate_errors.csv':candidates}
    for name,table in tables.items():table.to_csv(OUT/name,index=False,mode='x')
    meta=dict(phase='13.8F',diagnostic_only=True,annotation_access=True,ground_truth_used_only_for_evaluation=True,inference_executed=False,production_enabled=False,tolerance_px=10,acceptance_interpretation='Strict eligibility requires safety and measurable improvement per scope, including per rally and pooled; pooled-only improvement eligibility reported separately as diagnostic; reconstruction precision N/A when zero reconstructed; oracle separately detector-only',input_sha256=HASHES,git_diff_sha256=list(GIT),outputs={name:dict(sha256=sha(OUT/name),rows=len(t)) for name,t in tables.items()})
    with (OUT/'evaluation_manifest.json').open('x') as f:json.dump(meta,f,indent=2,allow_nan=False);f.write('\n')
    with (OUT/'fingerprints.sha256').open('x') as f:
        for name in sorted([*tables,'evaluation_manifest.json']):f.write(f'{sha(OUT/name)}  {name}\n')
    require(git()==GIT,'Git changed'); subprocess.run(['shasum','-a','256','-c','fingerprints.sha256'],cwd=OUT,check=True)
    print('\n=== RAW / FINAL METRICS ==='); print(summary.loc[summary.stage.isin(['raw','final'])].round(3).to_string(index=False))
    print('\n=== SEVEN REJECTIONS ===');print(rejected.to_string(index=False))
    print('\n=== ACCEPTANCE CHECKS ===');print(decisions.to_string(index=False));print(overall.to_string(index=False))
    for name in ['evaluation_manifest.json','fingerprints.sha256',*tables]:print(name,sha(OUT/name))
    print('No inference; frozen predictions unchanged. Diagnostic results only.');print('=== PHASE 13.8F COMPLETE ===')

if __name__=='__main__':main()
