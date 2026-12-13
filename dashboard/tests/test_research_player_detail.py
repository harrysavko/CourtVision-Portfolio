import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from research_movement import MovementError
from research_player_detail import derive_detail, load_detail, figures


@pytest.fixture
def example(tmp_path):
    # Two observed intervals separated by a missing frame. Coordinates on
    # either side of the gap are intentionally far apart.
    rows = []
    for i, xy in enumerate([[0,0],[3,4],None,[10,10],[10,12]]):
        players = {}
        for side in ('near','far'):
            players[side] = dict(position_status='observed' if xy else 'edge_clipped',
                raw_position_m=xy, smoothed_position_m=xy,
                position_segment=(0 if i<2 else 1) if xy else None)
        rows.append(dict(frame=10+i, source_pts_tick=1000+i*40,
                         geometry_segment=0, players=players))
    hm = dict(x_edges_m=[-2,0,13], y_edges_m=[-5,5,29], counts_yx=[[0,2],[0,2]], samples=4)
    p = dict(active_frames=5,assigned=5,position_samples=4,coverage=.8,
             position_status_counts={'observed':4,'edge_clipped':1},segments=2,
             supported_intervals=2,supported_seconds=.08,observed_smoothed_path_m=7.)
    ball = dict(raw_samples=4,ray_samples=3,ray_status_counts={'displayable':3,'outside_display':1,'missing':1})
    raw = dict(schema='courtvision_multi_movement_v1',clip_id='m1r1',experimental_only=True,
               active_interval=[10,14],source_time_base='1/1000',rows=rows,
               summary={s:dict(p,heatmap=copy.deepcopy(hm)) for s in ('near','far')})
    raw['summary']['ball']=ball
    clip = SimpleNamespace(id='m1r1',kind='research',movement='batch/m1r1/movement.json')
    path = tmp_path/clip.movement
    path.parent.mkdir(parents=True)
    def save():
        path.write_text(json.dumps(raw))
        entry = dict(clip_id=clip.id,folder='m1r1',active_frames=5,
                     summary=dict(near=p,far=p,ball=ball),
                     output_sha256={'movement.json':hashlib.sha256(path.read_bytes()).hexdigest()})
        (path.parent.parent/'batch_manifest.json').write_text(json.dumps(dict(schema='courtvision_multi_movement_batch_v1',clips=[entry])))
    save()
    return raw,clip,save,path


def test_segments_and_distance(example,tmp_path):
    _,clip,_,_=example
    detail=load_detail(clip,tmp_path)
    p=detail['players']['near']
    assert [len(s) for s in p['segments']]==[2,2]
    assert p['distance']==7
    assert [r['distance'] for s in p['segments'] for r in s]==[0,5,5,7]
    assert detail['active_span']==pytest.approx(.16)


def test_checksum(example,tmp_path):
    _,clip,_,path=example
    path.write_text('{}')
    with pytest.raises(MovementError,match='checksum'):
        load_detail(clip,tmp_path)


def test_wrong_clip(example,tmp_path):
    raw,clip,save,_=example
    raw['clip_id']='m1r2'
    save()
    with pytest.raises(MovementError,match='clip ID'):
        load_detail(clip,tmp_path)


def test_camera_boundary_is_not_bridged(example,tmp_path):
    raw,clip,save,_=example
    raw['rows'][1]['geometry_segment']=1
    save()
    # Existing manifest claims an interval through this boundary; reject it.
    with pytest.raises(MovementError,match='reconcile'):
        load_detail(clip,tmp_path)


def test_heatmap_count(example,tmp_path):
    raw,clip,save,_=example
    raw['summary']['near']['heatmap']['counts_yx'][0][0]=1
    save()
    with pytest.raises(MovementError,match='Heatmap sample'):
        load_detail(clip,tmp_path)


def test_invalid_timestamp(example,tmp_path):
    raw,clip,save,_=example
    raw['rows'][1]['source_pts_tick']=raw['rows'][0]['source_pts_tick']
    save()
    with pytest.raises(MovementError,match='timestamps'):
        load_detail(clip,tmp_path)


def test_missing_movement(example,tmp_path):
    _,clip,_,_=example
    clip.movement=None
    assert load_detail(clip,tmp_path) is None


def test_plotly_figures_preserve_segments_and_scale(example,tmp_path):
    _,clip,_,_=example
    detail=load_detail(clip,tmp_path)
    trajectory,hm,distance=figures(detail,lambda s:s.title()+' player')
    assert len(trajectory.data)==len(distance.data)==4
    assert all(len(t.x)==2 and not t.connectgaps for t in trajectory.data)
    assert trajectory.layout.yaxis.scaleanchor=='x'
    assert trajectory.layout.yaxis.scaleratio==1
    assert hm['near'].data[0].zmax==hm['far'].data[0].zmax==2
    assert list(hm['near'].data[0].x)==[-2,0,13]
    assert list(distance.data[1].y)==[5,7]


def test_selected_rally_charts(example,tmp_path,no_local_data,monkeypatch):
    from test_selection_ui import entry, run
    _,clip,_,_=example
    first=entry('m1',1)
    first['movement']=clip.movement
    second=entry('m1',2,False)
    (no_local_data/'match_registry.json').write_text(json.dumps({'schema_version':1,'clips':{'m1r1':first,'m1r2':second}}))
    monkeypatch.setenv('COURTVISION_RESEARCH_ROOT',str(tmp_path))
    at=run('m1r1','player-analytics')
    assert len(at.get('plotly_chart'))==4
    at.selectbox(key='cv_rally').set_value('m1r2').run()
    assert not at.exception
    assert not at.get('plotly_chart')
    assert any('No movement dataset' in w.value for w in at.warning)
