"""Read the selected replay's frozen experimental native-pixel observations."""
from __future__ import annotations
import hashlib
import json
import math
import os
from html.parser import HTMLParser
from pathlib import Path


class BallError(ValueError):
    pass


class PayloadParser(HTMLParser):
    def __init__(self, payload_id):
        super().__init__(convert_charrefs=False)
        self.payload_id = payload_id
        self.active = False
        self.payloads = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'script' and attrs.get('id') == self.payload_id:
            if attrs.get('type') != 'application/json':
                raise BallError('Unexpected ball payload type')
            self.payloads.append('')
            self.active = True

    def handle_data(self, data):
        if self.active:
            self.payloads[-1] += data

    def handle_endtag(self, tag):
        if tag == 'script':
            self.active = False


def extract_rows(html, clip_id=None, active_interval=None):
    """Read only the pinned renderer format for this registered clip.

    The original Wimbledon page uses cvBallReviewData; the five newer pages
    embed a combined data object. No fallback between formats for a clip.
    """
    newer = clip_id is not None and clip_id != 'fresh_match2_rally1'
    payload_id = 'data' if newer else 'cvBallReviewData'
    parser = PayloadParser(payload_id)
    parser.feed(html)
    parser.close()
    if parser.active or len(parser.payloads) != 1:
        raise BallError(f'Expected exactly one complete {payload_id} payload')
    try:
        payload = json.loads(parser.payloads[0])
    except ValueError as exc:
        raise BallError('Invalid ball JSON') from exc
    if not newer:
        return payload
    if not isinstance(payload, dict) or payload.get('clip_id') != clip_id:
        raise BallError('Combined replay clip identity mismatch')
    interval = payload.get('active_interval')
    if (not isinstance(interval,list) or len(interval)!=2
            or any(type(v) is not int for v in interval)
            or active_interval is None or interval != list(active_interval)):
        raise BallError('Combined replay active interval mismatch')
    raw_rows = payload.get('rows')
    if not isinstance(raw_rows,list):
        raise BallError('Combined replay rows unavailable')
    rows = []
    for row in raw_rows:
        if (not isinstance(row,dict) or not isinstance(row.get('ball'),dict)
                or 'raw_xy' not in row['ball']):
            raise BallError('Combined replay missing ball.raw_xy')
        rows.append(dict(frame=row.get('frame'),source_pts_tick=row.get('source_pts_tick'),
                         raw_xy=row['ball']['raw_xy']))
    summary = payload.get('summary')
    ball = summary.get('ball') if isinstance(summary,dict) else None
    count = ball.get('raw_samples') if isinstance(ball,dict) else None
    if type(count) is not int or count != sum(r['raw_xy'] is not None for r in rows):
        raise BallError('Combined replay raw sample count disagrees with summary')
    return rows


def derive(rows, start, end, width, height):
    if type(start) is not int or type(end) is not int or start < 0 or end < start:
        raise BallError('Invalid active interval')
    if type(width) is not int or type(height) is not int or min(width,height) <= 0:
        raise BallError('Invalid image dimensions')
    if not isinstance(rows, list) or len(rows) != end-start+1:
        raise BallError('Ball rows do not match the active interval')
    points, segments, missing, current = [], [], [], []
    last_tick = None
    for frame, row in zip(range(start,end+1),rows):
        if not isinstance(row,dict) or type(row.get('frame')) is not int or row['frame'] != frame:
            raise BallError('Unexpected frame inventory')
        tick = row.get('source_pts_tick')
        if type(tick) is not int or (last_tick is not None and tick <= last_tick):
            raise BallError('Invalid source PTS order')
        last_tick = tick
        if 'raw_xy' not in row:
            raise BallError('Missing raw_xy field')
        xy = row['raw_xy']
        if xy is None:
            missing.append(frame)
            current = []
            continue
        if (not isinstance(xy,list) or len(xy)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in xy)
                or not 0 <= xy[0] < width or not 0 <= xy[1] < height):
            raise BallError('Invalid native pixel observation')
        p = dict(frame=frame,x=xy[0],y=xy[1])
        if not current:
            current = []
            segments.append(current)
        current.append(p)
        points.append(p)
    return dict(start=start,end=end,width=width,height=height,frames=len(rows),observed=len(points),
                coverage=len(points)/len(rows),points=points,segments=segments,missing=missing)


def load_ball(clip, local_dir, root=None):
    if clip.kind != 'research' or not clip.replay:
        raise BallError('No registered research replay')
    root = Path(root or os.environ.get('COURTVISION_RESEARCH_ROOT',Path.home()/'Downloads')).resolve()
    try:
        inventory = json.loads((Path(local_dir)/'research_ball_sources.json').read_text())
        if inventory['schema'] != 'courtvision_research_ball_sources_v1':
            raise BallError('Unsupported ball source inventory')
        entry = inventory['clips'][clip.id]
        if entry['replay'] != clip.replay:
            raise BallError('Replay does not match the selected clip pin')
        path = (root/clip.replay).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise BallError('Registered replay unavailable')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry['sha256']:
            raise BallError('Replay checksum mismatch')
        rows = extract_rows(raw.decode('utf-8'), clip.id, entry['active_interval'])
        return derive(rows,*entry['active_interval'],*entry['image_size'])
    except BallError:
        raise
    except (OSError,ValueError,TypeError,KeyError,AttributeError,UnicodeError) as exc:
        raise BallError('Selected replay source or inventory unavailable') from exc


def figures(data):
    import plotly.graph_objects as go
    trajectory = go.Figure()
    # Each segment is separate; never draw a line through a missing frame.
    for i,seg in enumerate(data['segments']):
        trajectory.add_trace(go.Scatter(x=[p['x'] for p in seg],y=[p['y'] for p in seg],
             customdata=[p['frame'] for p in seg],mode='lines+markers',
             line=dict(color='#C5F04A',width=1.5),marker=dict(size=4),
             name='Raw ball sample',showlegend=i==0,connectgaps=False,
             hovertemplate='Frame %{customdata}<br>x %{x:.1f} px<br>y %{y:.1f} px<extra></extra>'))
    trajectory.update_layout(title='Native-image ball path',height=430,margin=dict(l=50,r=20,t=60,b=45),
        xaxis=dict(title='Image x (px)',range=[0,data['width']],constrain='domain'),
        yaxis=dict(title='Image y (px)',range=[data['height'],0],scaleanchor='x',scaleratio=1))
    timeline = go.Figure()
    for label,frames,color in [('Raw sample',[p['frame'] for p in data['points']],'#C5F04A'),
                               ('No raw sample',data['missing'],'#75839B')]:
        if frames:
            timeline.add_trace(go.Scatter(x=frames,y=[label]*len(frames),mode='markers',name=label,
                marker=dict(color=color,size=7,symbol='square'),hovertemplate='Frame %{x}<extra>'+label+'</extra>'))
    timeline.update_layout(title='Active-frame ball availability',height=230,margin=dict(l=90,r=20,t=55,b=40),
        xaxis=dict(title='Source frame',range=[data['start']-.5,data['end']+.5]),showlegend=False)
    return trajectory,timeline
