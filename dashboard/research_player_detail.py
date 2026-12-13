"""Read and plot existing experimental player movement, without inference."""
from __future__ import annotations

import hashlib
import json
import math
import os
from fractions import Fraction
from pathlib import Path

import plotly.graph_objects as go
from research_movement import MovementError, load_summary, _safe, _read

SIDES = ('near', 'far')
COLORS = {'near': '#62B7FF', 'far': '#F4B553'}


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise MovementError('Non-finite or invalid numeric field')
    return float(value)


def point(value):
    if not isinstance(value, list) or len(value) != 2:
        raise MovementError('Invalid court position')
    return tuple(number(v) for v in value)


def heatmap(raw, expected):
    x, y = ([number(v) for v in raw[k]] for k in ('x_edges_m', 'y_edges_m'))
    if any(len(e) < 2 or any(b <= a for a, b in zip(e, e[1:])) for e in (x,y)):
        raise MovementError('Invalid heatmap edges')
    z = raw['counts_yx']
    if len(z) != len(y)-1 or any(len(r) != len(x)-1 for r in z):
        raise MovementError('Heatmap shape mismatch')
    if any(type(v) is not int or v < 0 for r in z for v in r):
        raise MovementError('Invalid heatmap count')
    if sum(map(sum,z)) != raw['samples'] or raw['samples'] != expected:
        raise MovementError('Heatmap sample count mismatch')
    return dict(x=x,y=y,z=z)


def derive_detail(raw, clip_id, summary):
    """Derive paths only across consecutive observed frames in a single segment."""
    try:
        if raw['schema'] != 'courtvision_multi_movement_v1' or raw['clip_id'] != clip_id:
            raise MovementError('Movement schema or clip ID mismatch')
        if raw['experimental_only'] is not True:
            raise MovementError('Unexpected movement provenance')
        rows = raw['rows']
        if len(rows) != summary['frames'] or not rows:
            raise MovementError('Active frame count mismatch')
        start, end = raw['active_interval']
        if [r['frame'] for r in rows] != list(range(start,end+1)):
            raise MovementError('Non-contiguous or unordered active frame inventory')
        base = Fraction(raw['source_time_base'])
        ticks = [r['source_pts_tick'] for r in rows]
        if base <= 0 or any(type(t) is not int for t in ticks) or any(b <= a for a,b in zip(ticks,ticks[1:])):
            raise MovementError('Invalid source timestamps')
        times = [float((t-ticks[0])*base) for t in ticks]
        players = {}
        for side in SIDES:
            expected = summary['players'][side]
            segments, current = [], []
            previous = None
            total = seconds = 0.0
            intervals = samples = 0
            for row,t in zip(rows,times):
                p = row['players'][side]
                if p['position_status'] != 'observed':
                    previous = None
                    current = []
                    continue
                xy = point(p['smoothed_position_m'])
                point(p['raw_position_m'])
                if p['position_segment'] is None or row['geometry_segment'] is None:
                    raise MovementError('Observed position lacks segment ID')
                segment = (p['position_segment'], row['geometry_segment'])
                connected = previous is not None and previous[0] == segment and previous[1]+1 == row['frame']
                if connected:
                    total += math.dist(previous[3], xy)
                    seconds += float((row['source_pts_tick']-previous[2])*base)
                    intervals += 1
                else:
                    current = []
                    segments.append(current)
                current.append(dict(t=t,x=xy[0],y=xy[1],distance=total))
                previous = (segment,row['frame'],row['source_pts_tick'],xy)
                samples += 1
            if samples != expected['samples'] or intervals != expected['intervals'] or not math.isclose(total, expected['distance'], abs_tol=1e-5, rel_tol=1e-7) or not math.isclose(seconds, expected['seconds'], abs_tol=.0011, rel_tol=0):
                raise MovementError(f'{side} detail does not reconcile with movement summary')
            hm = heatmap(raw['summary'][side]['heatmap'], samples)
            players[side] = dict(segments=segments,heatmap=hm,distance=total)
        a,b = (players[s]['heatmap'] for s in SIDES)
        if a['x'] != b['x'] or a['y'] != b['y']:
            raise MovementError('Heatmap court grids differ')
        return dict(clip_id=clip_id,players=players,active_span=times[-1])
    except MovementError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError, ZeroDivisionError) as exc:
        raise MovementError('Invalid movement detail structure') from exc


def load_detail(clip, root=None):
    if clip.kind != 'research' or not clip.movement:
        return None
    root = Path(root or os.environ.get('COURTVISION_RESEARCH_ROOT', Path.home()/'Downloads')).resolve()
    summary = load_summary(clip, root)
    path = _safe(root, clip.movement)
    try:
        batch = _read(_safe(root, path.parent.parent/'batch_manifest.json'))
        entries = [e for e in batch['clips'] if e['clip_id'] == clip.id]
        payload = path.read_bytes()
        if len(entries) != 1 or hashlib.sha256(payload).hexdigest() != entries[0]['output_sha256']['movement.json']:
            raise MovementError('Movement detail checksum mismatch')
        raw = json.loads(payload)
    except MovementError:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise MovementError('Cannot load selected movement detail') from exc
    return derive_detail(raw, clip.id, summary)


def court(fig, hm, title):
    # Doubles court: far end y=0, near end y=23.77; include run-off area.
    lines = [(0,0,10.97,0),(0,23.77,10.97,23.77),(0,0,0,23.77),(10.97,0,10.97,23.77),
             (1.37,0,1.37,23.77),(9.60,0,9.60,23.77),(0,11.885,10.97,11.885),
             (1.37,5.485,9.60,5.485),(1.37,18.285,9.60,18.285),(5.485,5.485,5.485,18.285)]
    for x0,y0,x1,y1 in lines:
        fig.add_shape(type='line',x0=x0,y0=y0,x1=x1,y1=y1,line=dict(color='#A3B8B5',width=1))
    fig.update_layout(title=title,height=610,margin=dict(l=30,r=25,t=60,b=35),
                      plot_bgcolor='#122B35',paper_bgcolor='rgba(0,0,0,0)',
                      xaxis=dict(title='Court x (m)',range=[hm['x'][0],hm['x'][-1]],constrain='domain',showgrid=False,zeroline=False),
                      yaxis=dict(title='Court y (m)',range=[hm['y'][-1],hm['y'][0]],scaleanchor='x',scaleratio=1,constrain='domain',showgrid=False,zeroline=False))
    return fig


def figures(detail, label):
    players = detail['players']
    trajectory, distance = go.Figure(),go.Figure()
    hms = {}
    max_count = max(1,max(v for s in SIDES for row in players[s]['heatmap']['z'] for v in row))
    for side in SIDES:
        p = players[side]
        for i,seg in enumerate(p['segments']):
            common = dict(name=label(side),legendgroup=side,showlegend=i==0,line=dict(color=COLORS[side],width=2),connectgaps=False)
            mode = 'lines+markers' if len(seg)==1 else 'lines'
            trajectory.add_trace(go.Scatter(x=[r['x'] for r in seg],y=[r['y'] for r in seg],mode=mode,**common))
            distance.add_trace(go.Scatter(x=[r['t'] for r in seg],y=[r['distance'] for r in seg],mode=mode,**common))
        hm = p['heatmap']
        hms[side] = court(go.Figure(go.Heatmap(x=hm['x'],y=hm['y'],z=hm['z'],zmin=0,zmax=max_count,
                    colorscale=[[0,'#122B35'],[.4,'#3D8990'],[.75,'#E3B653'],[1,'#FF724F']],
                    colorbar=dict(title='Samples'),hovertemplate='Samples: %{z}<extra></extra>')),hm,label(side))
    court(trajectory,players['near']['heatmap'],'Smoothed observed trajectories')
    distance.update_layout(title='Cumulative observed movement',xaxis_title='Seconds since first active frame',yaxis_title='Supported path (m)',height=350,margin=dict(l=35,r=20,t=55,b=40))
    return trajectory,hms,distance
