"""Public replay checks: data fidelity, gap handling and safe HTML serialization."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_layer as dl
import public_replay as pr


@pytest.fixture
def sample():
    data = dl.load_dataset(dl.synthetic_spec())
    return data, pr.build_payload(data.ball, data.players, data.shots,
                                  data.calibration, data.quality.get('fps') or 1 / data.ball['timestamp'].diff().median(), *data.image_size)


def test_replay_frame_alignment(sample):
    data, payload = sample
    assert len(payload['frames']) == len(data.ball)
    assert [f['frame'] for f in payload['frames']] == data.ball['frame'].tolist()
    assert payload['frames'][-1]['time'] == pytest.approx(data.ball.iloc[-1]['frame'] / payload['fps'])
    assert len(payload['ids']) == 2


def test_replay_preserves_missing_and_estimated_ball_states(sample):
    data, payload = sample
    for row, frame in zip(data.ball.to_dict('records'), payload['frames']):
        assert frame['status'] == row['status']
        if row['usable']:
            assert frame['ball'] == pytest.approx([row['ball_x'], row['ball_y']])
        else:
            assert frame['ball'] is None
    assert any(f['ball'] is None for f in payload['frames'])


def test_replay_keeps_coordinate_spaces_separate(sample):
    data, payload = sample
    for frame in payload['frames']:
        for pid, p in zip(payload['ids'], frame['players']):
            r = data.players[(data.players.frame == frame['frame']) & (data.players.player_id == pid)].iloc[0]
            assert p['court'] == pytest.approx([r.court_x_m, r.court_y_m])
            expected = pr._point(r, 'pixel_x', 'pixel_y')
            if expected is None:
                assert p['image'] is None
            else:
                assert p['image'] == pytest.approx(expected)


def test_replay_html_is_self_contained_and_labeled(sample):
    _, payload = sample
    html = pr.render_html(payload)
    encoded = html.split('id="payload" type="application/json">', 1)[1].split('</script>', 1)[0]
    assert json.loads(encoded) == payload
    assert 'SYNTHETIC SCHEMATIC · NOT VIDEO' in html
    assert 'src="http' not in html and 'fetch(' not in html
    assert pr._number(float('nan')) is None
