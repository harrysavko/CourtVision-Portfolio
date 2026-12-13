"""Browser-side schematic replay for the public synthetic ETL sample only."""
from __future__ import annotations

import json
import math


def _number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _point(row, x, y):
    point = [_number(row[x]), _number(row[y])]
    return point if all(v is not None for v in point) else None


def build_payload(ball, players, shots, calibration, fps, width, height):
    """Use processed observations only; never read ground truth or private assets."""
    fps = _number(fps)
    width, height = _number(width), _number(height)
    if not fps or fps <= 0 or not width or width <= 0 or not height or height <= 0:
        raise ValueError('Invalid replay dimensions or frame rate')
    if ball is None or players is None or ball.empty or players.empty:
        raise ValueError('Synthetic tracking data is unavailable')
    ids = sorted(int(v) for v in players['player_id'].dropna().unique())
    if len(ids) != 2:
        raise ValueError('Expected two synthetic players')
    ball_rows = {int(r['frame']): r for r in ball.to_dict('records')}
    player_rows = {(int(r['frame']), int(r['player_id'])): r
                   for r in players.to_dict('records')}
    events = [] if shots is None else sorted(
        (r for r in shots.to_dict('records') if _number(r['start_frame']) is not None),
        key=lambda r: r['start_frame'])
    statuses = {'Observed', 'Interpolated', 'Rejected → interpolated', 'Rejected', 'Missing'}
    frames = []
    current = None
    event_index = 0
    for frame in range(min(ball_rows), max(ball_rows) + 1):
        while event_index < len(events) and events[event_index]['start_frame'] <= frame:
            current = events[event_index]
            event_index += 1
        r = ball_rows.get(frame)
        status = str(r['status']) if r is not None else 'Missing'
        if status not in statuses:
            raise ValueError('Unrecognized ball status')
        position = (_point(r, 'ball_x', 'ball_y') if r is not None
                    and bool(r['usable']) and status in {'Observed', 'Interpolated', 'Rejected → interpolated'} else None)
        ps = []
        for pid in ids:
            p = player_rows.get((frame, pid))
            ps.append({'court': _point(p, 'court_x_m', 'court_y_m') if p is not None else None,
                       'image': _point(p, 'pixel_x', 'pixel_y') if p is not None else None,
                       'speed': _number(p['speed_kmh']) if p is not None else None})
        shot = None
        if current is not None:
            sid, pid = _number(current['shot_id']), _number(current['player_id'])
            if sid is not None:
                shot = f'S{int(sid)} · ' + (f'P{int(pid)}' if pid is not None else 'Unassigned')
        frames.append({'frame': frame, 'time': frame / fps, 'status': status,
                       'ball': position, 'players': ps, 'shot': shot})
    outline = []
    kp = (calibration or {}).get('court_keypoints', [])
    if len(kp) >= 8:
        points = [[_number(kp[i]), _number(kp[i+1])] for i in (0, 2, 6, 4, 0)]
        if all(all(v is not None for v in p) for p in points):
            outline = points
    return {'fps': fps, 'width': width, 'height': height, 'ids': ids,
            'outline': outline, 'frames': frames}


_TEMPLATE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;background:#0a1224;color:#e6ecf5;font:14px system-ui,sans-serif}
.shell{border:1px solid #22314f;border-radius:14px;background:#111c33;padding:14px}
.heading{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}h2{margin:0;font-size:20px}p{margin:5px 0;color:#a8b7cc;font-size:12px;line-height:1.45}
.badge{color:#c5f04a;font-size:11px;font-weight:700;letter-spacing:.07em}
.panels{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(0,1fr);gap:12px;margin-top:12px}
.panel{min-width:0;border:1px solid #30415c;border-radius:9px;padding:10px;background:#0d172b}.panel h3{margin:0;font-size:14px}
svg{display:block;width:100%;height:310px;background:#101a30;border-radius:6px}svg text{font-family:system-ui,sans-serif}
.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:14px 0 8px}button,select{background:#1c2b46;border:1px solid #40516c;border-radius:6px;color:#e6ecf5;padding:8px 12px;font:inherit}button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid #c5f04a}#play{background:#c5f04a;color:#0a1224;font-weight:700;min-width:86px}input{accent-color:#c5f04a}#seek{flex:1;min-width:120px}.trail{display:flex;align-items:center;gap:5px;font-size:12px}.trail input{width:78px}
.metrics{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px;margin-top:12px}.metric{min-width:0;border:1px solid #30415c;border-left:3px solid #c5f04a;border-radius:8px;padding:9px;background:#0d172b}.metric span{display:block;color:#a8b7cc;font-size:10px;text-transform:uppercase;letter-spacing:.05em}.metric b{display:block;margin-top:4px;font-size:17px;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
.legend{display:flex;gap:15px;flex-wrap:wrap;font-size:12px;color:#a8b7cc;margin:9px 0 0}.dot{font-size:16px}.strip{height:7px;display:flex;border-radius:3px;overflow:hidden;margin:10px 0 0}.strip i{flex:1}.note{margin-top:10px}
@media(max-width:700px){.panels{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(3,minmax(0,1fr))}svg{height:245px}}
</style></head><body><main class="shell">
<div class="heading"><div><h2>Synchronized tracking replay</h2><p>Two coordinate views · one frame clock · browser playback</p></div><span class="badge">SYNTHETIC SCHEMATIC · NOT VIDEO</span></div>
<div class="panels"><section class="panel"><h3>Camera-space tracking</h3><p>Ball and player image positions (px) · no footage</p><svg id="camera" role="img" aria-label="Synthetic image-space tracking"></svg></section>
<section class="panel"><h3>Synchronized court</h3><p>Player positions only (m) · homography and smoothing</p><svg id="court" role="img" aria-label="Synthetic court-space player tracking"></svg></section></div>
<div class="controls"><button id="play" type="button">▶ Play</button><button id="reset" type="button" aria-label="Restart replay">↺</button><input id="seek" type="range" min="0" value="0" aria-label="Replay frame"><label>Speed <select id="rate" aria-label="Playback speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label><label class="trail">Trail <input id="trail" type="range" min="0" max="90" step="5" value="30" aria-label="Trail frames"><output id="trailValue">30</output></label></div>
<div class="strip" id="strip" aria-label="Ball tracking status across the rally"></div>
<div class="metrics" id="metrics"></div><div class="legend" id="legend"></div>
<p class="note">Observed and estimated ball positions are distinguished; missing or rejected positions without an estimate are not drawn. Ball coordinates are never projected onto the court in this replay. Playback is schematic, not real-footage inference or a performance benchmark.</p>
</main><script id="payload" type="application/json">__PAYLOAD__</script><script>
'use strict';
const d=JSON.parse(document.getElementById('payload').textContent), frames=d.frames, $=id=>document.getElementById(id);
const ns='http://www.w3.org/2000/svg', colors=['#78ae22','#3d8fe6'], ballColor='#f19bd5';
const statusColors={'Observed':'#3d8fe6','Interpolated':'#c98a12','Rejected → interpolated':'#d65db1','Rejected':'#d65db1','Missing':'#4a5873'};
let index=0, playing=false, timer=0, start=0, startIndex=0;
function add(parent,tag,attrs,text){const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;parent.appendChild(e);return e;}
function line(s,x1,y1,x2,y2,color='#a8b7cc',w=0.055){add(s,'line',{x1,y1,x2,y2,stroke:color,'stroke-width':w});}
function path(s,points,color,w){let segment=[];const flush=()=>{if(segment.length>1)add(s,'polyline',{points:segment.map(p=>p.join(',')).join(' '),fill:'none',stroke:color,'stroke-width':w,'stroke-linecap':'round','stroke-linejoin':'round',opacity:0.65});segment=[];};for(const p of points){if(p===null)flush();else segment.push(p);}flush();}
function marker(s,p,color,r,label,font,estimated=false){if(!p)return;const [x,y]=p;if(estimated)add(s,'polygon',{points:`${x},${y-r} ${x+r},${y} ${x},${y+r} ${x-r},${y}`,fill:color,stroke:'#fff','stroke-width':r*.13});else add(s,'circle',{cx:x,cy:y,r,fill:color,stroke:'#e6ecf5','stroke-width':r*.1});if(label)add(s,'text',{x:x+r*1.45,y:y+r*.35,fill:'#e6ecf5','font-size':font,'font-weight':600,stroke:'#101a30','stroke-width':font*.09,'paint-order':'stroke'},label);}
function render(){const f=frames[index], c=$('camera'), court=$('court'), n=Number($('trail').value), history=frames.slice(Math.max(0,index-n),index+1);$('trailValue').textContent=n;$('seek').value=index;$('seek').setAttribute('aria-valuetext',`Frame ${f.frame}`);c.replaceChildren();court.replaceChildren();c.setAttribute('viewBox',`0 0 ${d.width} ${d.height}`);court.setAttribute('viewBox','-3 -4.5 16.97 32.77');
add(c,'rect',{width:d.width,height:d.height,fill:'#14223c'});if(d.outline.length)add(c,'polygon',{points:d.outline.map(p=>p.join(',')).join(' '),fill:'#1b3551',stroke:'#71859f','stroke-width':3});
const u=Math.min(d.width,d.height)/100;path(c,history.map(x=>x.ball),ballColor,u*.38);d.ids.forEach((id,j)=>{path(c,history.map(x=>x.players[j].image),colors[j],u*.36);marker(c,f.players[j].image,colors[j],u*1.5,`P${id}`,u*3.4);});marker(c,f.ball,ballColor,u*1.3,'Ball',u*3.4,f.status!=='Observed');if(!f.ball)add(c,'text',{x:d.width/2,y:d.height*.09,'text-anchor':'middle',fill:'#f1c27d','font-size':u*2},f.status+' · no ball position');
add(court,'rect',{x:-3,y:-4.5,width:16.97,height:32.77,fill:'#131f38'});add(court,'rect',{x:0,y:0,width:10.97,height:23.77,fill:'#1a2a4a',stroke:'#e6ecf5','stroke-width':.08});for(const x of [1.37,9.60])line(court,x,0,x,23.77);for(const y of [5.485,18.285])line(court,1.37,y,9.60,y);line(court,5.485,5.485,5.485,18.285);line(court,-.914,11.885,11.884,11.885,'#e6ecf5',.1);d.ids.forEach((id,j)=>{path(court,history.map(x=>x.players[j].court),colors[j],.16);marker(court,f.players[j].court,colors[j],.40,`P${id}`,.85);});
const cards=[['Frame',`${f.frame} / ${frames.at(-1).frame}`],['Time',`${f.time.toFixed(2)} s`],['Ball status',f.status],['Candidate shot',f.shot??'—'],...d.ids.map((id,j)=>[`P${id} speed`,f.players[j].speed===null?'—':`${f.players[j].speed.toFixed(1)} km/h`])];$('metrics').replaceChildren();for(const [label,value] of cards){const el=document.createElement('div');el.className='metric';const a=document.createElement('span'),b=document.createElement('b');a.textContent=label;b.textContent=value;el.append(a,b);$('metrics').append(el);}}
function pause(){playing=false;cancelAnimationFrame(timer);$('play').textContent='▶ Play';}
function tick(now){if(!playing)return;const next=Math.min(frames.length-1,startIndex+Math.floor((now-start)/1000*d.fps*Number($('rate').value)));if(next!==index){index=next;render();}if(index===frames.length-1){pause();return;}timer=requestAnimationFrame(tick);}
function play(){if(playing){pause();return;}if(index===frames.length-1){index=0;render();}playing=true;startIndex=index;start=performance.now();$('play').textContent='Ⅱ Pause';timer=requestAnimationFrame(tick);}
$('seek').max=frames.length-1;$('seek').addEventListener('input',()=>{pause();index=Number($('seek').value);render();});$('trail').addEventListener('input',render);$('rate').addEventListener('change',()=>{if(playing){startIndex=index;start=performance.now();}});$('play').addEventListener('click',play);$('reset').addEventListener('click',()=>{pause();index=0;render();});
for(const f of frames){const e=document.createElement('i');e.style.background=statusColors[f.status];e.title=`Frame ${f.frame}: ${f.status}`;$('strip').append(e);}for(const [label,color] of [[`Player ${d.ids[0]}`,colors[0]],[`Player ${d.ids[1]}`,colors[1]],['● Observed ball',ballColor],['◆ Estimated ball',ballColor],['Gray / magenta strip: missing / rejected','#a8b7cc']]){const e=document.createElement('span');e.textContent=label;e.style.color=color;$('legend').append(e);}render();
</script></body></html>'''


def render_html(payload):
    encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    # Escape HTML-sensitive characters even though the payload uses controlled labels.
    encoded = encoded.replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    return _TEMPLATE.replace('__PAYLOAD__', encoded, 1)
