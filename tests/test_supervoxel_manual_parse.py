"""Version 2 request bounds and compatibility with the existing rasterizer."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from supervoxel_paint import PaintError, parse_manual_paint, parse_paint, rasterize_manual
from create_segmentation_deployment import validate_paint_config


def request():
    return {'paint': {'version': 2, 'mode': 'add', 'target': '18446744073709551615',
                      'anchor_nm': [1, 2, 3], 'strokes': [
                          {'points_nm': [[2.5, 2.5, 2.5]], 'radius_nm': .1}]}}


def test_manual_single_label_geometry_and_immutable_provenance():
    value = request()
    parsed = parse_manual_paint(json.dumps(value))
    assert parsed.mode == 'add' and parsed.target == 2**64 - 1
    assert parsed.anchor_nm == (1., 2., 3.)
    assert np.array_equal(rasterize_manual(parsed, [1, 1, 1], [8, 8, 8]), [[2, 2, 2]])
    value['paint']['strokes'][0]['points_nm'][0][0] = 100
    assert parsed.original['strokes'][0]['points_nm'][0][0] == 2.5
    assert not parsed.strokes[0].points_nm.flags.writeable


@pytest.mark.parametrize('field,value', [
    ('mode', 'cut'), ('mode', None), ('target', None), ('target', 2), ('target', '0'),
    ('target', str(2**64)), ('target', '-1'), ('anchor_nm', [1, True, 3]),
    ('anchor_nm', [1, float('inf'), 3]), ('sources', []), ('sinks', []), ('unknown', 1),
])
def test_invalid_fields_refused(field, value):
    body = request()
    body['paint'][field] = value
    with pytest.raises(PaintError):
        parse_manual_paint(body)


def test_empty_strokes_and_mixed_point_seeds_refused():
    body = request()
    body['paint']['strokes'] = []
    with pytest.raises(PaintError, match='at least one') as caught:
        parse_manual_paint(body)
    assert caught.value.kind == 'empty_label'
    body = request()
    body['sources'] = []
    with pytest.raises(PaintError):
        parse_manual_paint(body)
    with pytest.raises(PaintError):
        parse_paint(request())
    v1 = {'paint': {'version': 1, 'sources': body['paint']['strokes'], 'sinks': body['paint']['strokes'],
                    'mode': 'add'}}
    with pytest.raises(PaintError):
        parse_paint(v1)


def test_one_label_uses_one_stroke_budget():
    body = request()
    parse_manual_paint(body, {'max_strokes': 1, 'max_total_points': 1})
    body['paint']['strokes'].append(deepcopy(body['paint']['strokes'][0]))
    with pytest.raises(PaintError):
        parse_manual_paint(body, {'max_strokes': 1})


def test_state_query_is_strict_and_has_no_raster():
    body = {'paint': {'version': 2, 'state_of': 'record_1'}}
    parsed = parse_manual_paint(body)
    assert parsed.state_of == 'record_1'
    with pytest.raises(ValueError):
        rasterize_manual(parsed, [1, 1, 1], [8, 8, 8])
    for field, value in [('mode', 'add'), ('target', '1'), ('state_of', '../record')]:
        invalid = deepcopy(body)
        invalid['paint'][field] = value
        with pytest.raises(PaintError):
            parse_manual_paint(invalid)


@pytest.mark.parametrize('field,value', [('manual_enabled', 1), ('max_other_objects', 0),
                                         ('max_edit_operations', True)])
def test_manual_config_rejects_invalid_values(field, value):
    with pytest.raises(ValueError):
        validate_paint_config({field: value})
