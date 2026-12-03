"""Version-2 routing, read-only state query and native response adaptation."""
import json
import gzip
import io
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import requests
import urllib3

pytest.importorskip('flask')
pytest.importorskip('pychunkedgraph')
from flask import Flask, g, request
from pychunkedgraph.app import app_utils

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import source_label_policy as policy
import supervoxel_manual_service as manual_service
import supervoxel_paint_service as paint_service
import supervoxel_service as service
from supervoxel_paint import PaintError, parse_paint
from supervoxel_paint_history import ManualJournal


def body():
    return {'paint': {'version': 2, 'mode': 'add', 'target': '123', 'anchor_nm': [0, 0, 0],
                      'strokes': [{'points_nm': [[1.5, 1.5, 1.5]], 'radius_nm': 0.1}]}}


def app_for(monkeypatch, tmp_path, *, enabled=True, paint=True, manual=True):
    spec = {'graph_id': 'manual_test', 'shape_xyz': [16, 16, 16],
            'resolution_nm_xyz': [1, 1, 1], 'graph_chunk_xyz': [16, 16, 16],
            'supervoxel_split': {'enabled': enabled, 'paint': {'enabled': paint, 'manual_enabled': manual}}}
    monkeypatch.setattr(service, 'configuration', lambda *a, **kw: spec)
    original = policy.manual_split
    monkeypatch.setattr(policy, 'manual_split', lambda table, spec, body, started=None:
                        original(table, spec, body, data_dir=tmp_path, started=started))
    seen = []
    def native(table):
        seen.append((table, request.get_data()))
        return SimpleNamespace(operation_id=7, new_root_ids=np.array([8], np.uint64))
    common = SimpleNamespace(handle_split=native)
    policy.install(common)
    app = Flask(__name__)
    app.config['TESTING'] = True
    app.user_id = 'fixture-user'
    service.attach(app, tmp_path)
    @app.before_request
    def user():
        g.auth_user = {'id': 'fixture-user'}
    @app.post('/split')
    def split():
        # Match the pinned PCG v1 blueprint's attribute access and wrapper.
        result = common.handle_split('manual_test')
        return {'operation_id': int(result.operation_id),
                'new_root_ids': list(map(int, result.new_root_ids))}
    return app.test_client(), seen


@pytest.mark.parametrize('flags', [{'enabled': False}, {'paint': False}, {'manual': False}])
def test_disabled_manual_refuses_before_graph_or_record(monkeypatch, tmp_path, flags):
    monkeypatch.setattr(app_utils, 'get_cg', lambda *a, **kw: pytest.fail('unexpected graph access'))
    client, native = app_for(monkeypatch, tmp_path, **flags)
    response = client.post('/split', json=body())
    assert response.status_code == 400 and response.json['paint_refusal']['kind'] == 'disabled'
    assert 'paint_edit_state' not in response.json and native == []
    assert not list(tmp_path.rglob('*.json'))


def test_success_replaces_native_wrapper_and_preserves_witness_roles(monkeypatch, tmp_path):
    client, native = app_for(monkeypatch, tmp_path)
    graph = object()
    monkeypatch.setattr(app_utils, 'get_cg', lambda table, skip_cache: graph)
    result = {'operation_ids': ['9'], 'new_root_ids': ['10'], 'refined': 1,
              'target_root_id': None, 'remainder_root_ids': [], 'fragment_root_ids': [],
              'roots': {'remainder_root_ids': ['10', '11'], 'other_successor_root_ids': ['12']},
              'remainders': [{'root_id': '10', 'point_nm': [0, 0, 0]},
                             {'root_id': '11', 'point_nm': [1, 0, 0]}]}
    seen = []
    def run(cg, parsed, voxels, spec, limits, user, **kwargs):
        seen.append((cg, parsed.mode, parsed.target, voxels.tolist(), user))
        return result, 'record_1'
    monkeypatch.setattr(manual_service, 'run_manual', run)
    response = client.post('/split', json=body())
    assert response.status_code == 200 and response.json == result
    assert response.headers['X-Cave-Paint-Record'] == 'record_1'
    assert response.headers['X-Cave-Supervoxels-Refined'] == '1'
    assert 'X-Cave-Paint-Elapsed-Seconds' in response.headers
    assert seen == [(graph, 'add', 123, [[1, 1, 1]], 'fixture-user')] and native == []


def test_state_query_reports_durable_step_ids_without_mutation(monkeypatch, tmp_path):
    journal = ManualJournal.create(tmp_path, {'mode': 'add'}, request_id='record_1')
    journal.intent('refine', 'refinement').bind_publication('refine', 21)
    before = (journal.path.read_bytes(), journal.path.stat().st_mtime_ns)
    client, native = app_for(monkeypatch, tmp_path)
    monkeypatch.setattr(app_utils, 'get_cg', lambda *a, **kw: object())
    monkeypatch.setattr(manual_service, 'run_manual', lambda *a, **kw: pytest.fail('state query edited graph'))
    state = {'record': 'record_1', 'refinement_operation_ids': ['21'],
             'allocation_operation_id': '22', 'steps': [
                 {'operation_id': '21', 'durable_status': 'done'},
                 {'operation_id': '22', 'durable_status': 'published'}]}
    monkeypatch.setattr(manual_service, 'get_manual_state', lambda *a, **kw: state)
    response = client.post('/split', json={'paint': {'version': 2, 'state_of': 'record_1'}})
    assert response.status_code == 200 and response.json == {'paint_edit_state': state}
    assert response.headers['X-Cave-Paint-Record'] == 'record_1' and native == []
    assert (journal.path.read_bytes(), journal.path.stat().st_mtime_ns) == before


@pytest.mark.parametrize('error,status', [(PaintError('object_changed', 'changed'), 400),
                                          (RuntimeError('read failed'), 500)])
def test_failure_after_record_returns_state_and_record_header(monkeypatch, tmp_path, error, status):
    client, _ = app_for(monkeypatch, tmp_path)
    monkeypatch.setattr(app_utils, 'get_cg', lambda *a, **kw: object())
    error.paint_edit_state = {'record': 'record_2', 'state_error': 'retry'}
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(manual_service, 'run_manual', fail)
    response = client.post('/split', json=body())
    assert response.status_code == status
    assert response.json['paint_edit_state'] == error.paint_edit_state
    assert response.headers['X-Cave-Paint-Record'] == 'record_2'


def test_unknown_and_invalid_state_query_refused_before_graph(monkeypatch, tmp_path):
    client, _ = app_for(monkeypatch, tmp_path)
    monkeypatch.setattr(app_utils, 'get_cg', lambda *a, **kw: pytest.fail('unexpected graph access'))
    for paint in ({'version': 2, 'state_of': 'missing'},
                  {'version': 2, 'state_of': 'record', 'target': '123'}):
        response = client.post('/split', json={'paint': paint})
        assert response.status_code == 400 and response.json['paint_refusal']['kind'] == 'limit'


def test_v1_and_point_requests_keep_native_response(monkeypatch, tmp_path):
    client, native = app_for(monkeypatch, tmp_path)
    received = []
    def v1(native_handler, table, spec, body, started=None):
        parsed = parse_paint(body)
        received.append((table, parsed.original, request.get_data()))
        return SimpleNamespace(operation_id=4, new_root_ids=np.array([5], np.uint64))
    monkeypatch.setattr(paint_service, 'painted_split', v1)
    value = {'paint': {'version': 1,
             'sources': [{'points_nm': [[1.5, 1.5, 1.5]], 'radius_nm': 1}],
             'sinks': [{'points_nm': [[3.5, 1.5, 1.5]], 'radius_nm': 1}]}}
    encoded = json.dumps(value, separators=(',', ':')).encode()
    response = client.post('/split', data=encoded, content_type='application/json')
    assert response.status_code == 200 and response.json == {'operation_id': 4, 'new_root_ids': [5]}
    assert received == [('manual_test', value['paint'], encoded)]
    point_body = b'{"sources":[],"sinks":[],"marker":17}'
    response = client.post('/split', data=point_body, content_type='application/json')
    assert response.status_code == 200 and response.json == {'operation_id': 7, 'new_root_ids': [8]}
    assert native == [('manual_test', point_body)]


def test_manual_replacement_clears_native_gzip_and_stale_entity_headers(tmp_path):
    app = Flask(__name__)
    service.attach(app, tmp_path)
    @app.get('/compressed')
    def compressed_native_placeholder():
        g.paint_manual_response = {'operation_ids': ['9'], 'new_root_ids': ['10']}
        result = app.response_class(gzip.compress(b'{"operation_id":0}'), mimetype='application/json')
        result.headers['Content-Encoding'] = 'gzip'
        result.headers['ETag'] = '"old-native-etag"'
        result.headers['Content-MD5'] = 'old-md5'
        return result
    response = app.test_client().get('/compressed')
    assert response.status_code == 200
    assert 'Content-Encoding' not in response.headers
    assert 'ETag' not in response.headers and 'Content-MD5' not in response.headers
    assert int(response.headers['Content-Length']) == len(response.data)
    # requests consumes urllib3's response stream and applies Content-Encoding
    # decoding there; exercising it catches mislabeled plain JSON.
    actual = requests.Response()
    actual.status_code = response.status_code
    actual.headers = requests.structures.CaseInsensitiveDict(response.headers)
    actual.raw = urllib3.response.HTTPResponse(body=io.BytesIO(response.data),
                                              headers=actual.headers, preload_content=False)
    assert actual.json() == {'operation_ids': ['9'], 'new_root_ids': ['10']}


def test_fenced_manual_refusal_keeps_state_status_and_durable_refinement_count(monkeypatch, tmp_path):
    client, _ = app_for(monkeypatch, tmp_path)
    monkeypatch.setattr(app_utils, 'get_cg', lambda *a, **kw: object())
    error = PaintError('object_changed', 'target is fenced')
    error.paint_edit_state = {'record': 'record_3', 'steps': [
        {'kind': 'refinement', 'durable_status': 'done'},
        {'kind': 'refinement', 'durable_status': 'aborted'},
        {'kind': 'allocation', 'durable_status': 'done'}]}
    def fail(*args, **kwargs):
        g.svsplit_fenced = True
        raise error
    monkeypatch.setattr(manual_service, 'run_manual', fail)
    response = client.post('/split', json=body())
    assert response.status_code == 400
    assert response.json['paint_refusal']['kind'] == 'object_changed'
    assert response.json['paint_edit_state'] == error.paint_edit_state
    assert response.headers['X-Cave-Supervoxels-Refined'] == '1'
    assert response.headers['X-Cave-Paint-Record'] == 'record_3'


def test_fenced_manual_state_read_failure_keeps_500_without_false_count(monkeypatch, tmp_path):
    client, _ = app_for(monkeypatch, tmp_path)
    monkeypatch.setattr(app_utils, 'get_cg', lambda *a, **kw: object())
    error = RuntimeError('state unavailable')
    error.paint_edit_state = {'record': 'record_4', 'state_error': 'retry'}
    def fail(*args, **kwargs):
        g.svsplit_fenced = True
        raise error
    monkeypatch.setattr(manual_service, 'run_manual', fail)
    response = client.post('/split', json=body())
    assert response.status_code == 500
    assert response.json['paint_edit_state'] == error.paint_edit_state
    assert response.headers['X-Cave-Paint-Record'] == 'record_4'
    assert 'X-Cave-Supervoxels-Refined' not in response.headers


def test_fenced_existing_response_remains_503(tmp_path):
    app = Flask(__name__)
    service.attach(app, tmp_path)
    @app.get('/fenced')
    def fenced():
        g.svsplit_fenced = True
        return {'error': 'native'}, 400
    response = app.test_client().get('/fenced')
    assert response.status_code == 503
    assert response.json['code'] == 503 and response.headers['Retry-After'] == '1'


def test_uncertain_publication_omits_refinement_count(monkeypatch, tmp_path):
    client, _ = app_for(monkeypatch, tmp_path)
    monkeypatch.setattr(app_utils, 'get_cg', lambda *a, **kw: object())
    error = RuntimeError('publication needs recovery')
    error.paint_edit_state = {'record': 'record_5', 'steps': [
        {'kind': 'refinement', 'durable_status': 'verify_failed'}]}
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(manual_service, 'run_manual', fail)
    response = client.post('/split', json=body())
    assert response.status_code == 500
    assert response.json['paint_edit_state'] == error.paint_edit_state
    assert 'X-Cave-Supervoxels-Refined' not in response.headers
