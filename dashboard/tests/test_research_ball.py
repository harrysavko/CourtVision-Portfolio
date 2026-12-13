import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research_ball import BallError, derive, extract_rows, load_ball, figures


def rows():
    return [dict(frame=i,source_pts_tick=10*i,raw_xy=p) for i,p in enumerate([[1,2],None,[4,5],[5,6]],3)]


def html(r):
    return '<script id="cvBallReviewData" type="application/json">'+json.dumps(r)+'</script>'


def test_coverage_and_segments():
    d=derive(rows(),3,6,1920,1080)
    assert d['coverage']==.75 and d['missing']==[4]
    assert [len(s) for s in d['segments']]==[1,2]


def test_missing_is_not_zero_coordinate():
    r=rows(); r[0]['raw_xy']=[0,0]
    assert derive(r,3,6,1920,1080)['observed']==3


def test_bad_frame():
    r=rows(); r[1]['frame']=3
    with pytest.raises(BallError): derive(r,3,6,1920,1080)


def test_bad_pts():
    r=rows(); r[1]['source_pts_tick']=30
    with pytest.raises(BallError): derive(r,3,6,1920,1080)


def test_bad_coordinate():
    r=rows(); r[0]['raw_xy']=[1920,1]
    with pytest.raises(BallError): derive(r,3,6,1920,1080)


def test_payload_duplicate():
    with pytest.raises(BallError): extract_rows(html(rows())*2)


def test_figures_no_gap_bridge():
    p,t=figures(derive(rows(),3,6,1920,1080))
    assert [len(s.x) for s in p.data]==[1,2]
    assert p.layout.yaxis.range==(1080,0)
    assert sum(len(s.x) for s in t.data)==4


def test_selected_source_and_checksum(tmp_path):
    p=tmp_path/'clip.html'; p.write_text(html(rows()))
    entry=dict(replay=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),active_interval=[3,6],image_size=[1920,1080])
    (tmp_path/'research_ball_sources.json').write_text(json.dumps(dict(schema='courtvision_research_ball_sources_v1',clips={'fresh_match2_rally1':entry})))
    clip=SimpleNamespace(kind='research',id='fresh_match2_rally1',replay=p.name)
    assert load_ball(clip,tmp_path,tmp_path)['observed']==3
    clip.id='b'
    with pytest.raises(BallError): load_ball(clip,tmp_path,tmp_path)
    clip.id='fresh_match2_rally1'; p.write_text(html(rows())+'changed')
    with pytest.raises(BallError): load_ball(clip,tmp_path,tmp_path)


NEW_ID = 'fresh_match1_rally1'


def combined():
    return dict(clip_id=NEW_ID,active_interval=[3,6],pts=[i*.02 for i in range(7)],
                rows=[dict(frame=r['frame'],source_pts_tick=r['source_pts_tick'],
                           ball=dict(raw_xy=r['raw_xy'],ray_court_m=[1,2])) for r in rows()],
                summary=dict(ball=dict(raw_samples=3)))


def combined_html(d):
    return '<script id="data" type="application/json">'+json.dumps(d)+'</script>'


def test_combined_renderer_normalizes_raw_only():
    actual=extract_rows(combined_html(combined()),NEW_ID,[3,6])
    assert actual==rows()
    assert derive(actual,3,6,1920,1080)['coverage']==.75


def test_combined_wrong_clip_or_interval():
    h=combined_html(combined())
    with pytest.raises(BallError): extract_rows(h,'fresh_match3_rally1',[3,6])
    with pytest.raises(BallError): extract_rows(h,NEW_ID,[2,5])


def test_combined_missing_raw_not_ray():
    d=combined(); del d['rows'][0]['ball']['raw_xy']
    with pytest.raises(BallError): extract_rows(combined_html(d),NEW_ID,[3,6])


def test_combined_summary_mismatch():
    d=combined(); d['summary']['ball']['raw_samples']=4
    with pytest.raises(BallError): extract_rows(combined_html(d),NEW_ID,[3,6])


def test_combined_pinned_load_and_no_fallback(tmp_path):
    p=tmp_path/'new.html'; p.write_text(combined_html(combined()))
    entry=dict(replay=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),active_interval=[3,6],image_size=[1920,1080])
    (tmp_path/'research_ball_sources.json').write_text(json.dumps(dict(schema='courtvision_research_ball_sources_v1',clips={NEW_ID:entry})))
    clip=SimpleNamespace(kind='research',id=NEW_ID,replay=p.name)
    assert load_ball(clip,tmp_path,tmp_path)['observed']==3
    with pytest.raises(BallError): extract_rows(html(rows()),NEW_ID,[3,6])
    with pytest.raises(BallError): extract_rows(combined_html(combined())*2,NEW_ID,[3,6])
