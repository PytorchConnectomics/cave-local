"""Point grow geometry, lock validation and exact operation-time snapshots."""
from datetime import datetime, timezone
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('pychunkedgraph')
pytest.importorskip('cc3d')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import supervoxel_grow as grow
from supervoxel_paint import PaintError


def kind(exc):
    return exc.value.kind


def test_component_and_topology():
    labels = np.array([[[1, 1, 0, 2], [0, 0, 0, 0], [0, 0, 3, 0]]], np.uint64)
    inside, outside, n = grow.grown_component(labels, [0, 0, 0], [0, 0, 0], {1, 2, 3})
    assert (inside, outside, n) == ({1}, {2, 3}, 2)
    assert grow.boundary_edges([(1, 2), (2, 3)], {2}) == [(1, 2), (2, 3)]
    assert grow.boundary_edges({(1, 2), (2, 3)}, {2}) == [(1, 2), (2, 3)]
    assert grow.predicted_partition([(1, 2), (2, 3)], [(1, 2), (2, 3)], {2}, {1, 3}) == {
        frozenset({1}), frozenset({2}), frozenset({3})}
    assert grow.predicted_partition({(1, 2), (2, 3)}, [(1, 2), (2, 3)], {2}, {1, 3}) == {
        frozenset({1}), frozenset({2}), frozenset({3})}
    with pytest.raises(PaintError) as e:
        grow.predicted_partition([(1, 3), (2, 3)], [(1, 3), (2, 3)], {1, 2}, {3})
    assert kind(e) == 'not_certified'


def test_component_refusals():
    labels = np.array([[[1, 0, 1], [0, 2, 0]]], np.uint64)
    for atoms, point, expected in [({1, 2}, [1, 0, 0], 'background'),
                                    ({1, 2}, [0, 0, 0], 'not_certified'),
                                    ({2, 3}, [1, 1, 0], 'not_certified')]:
        with pytest.raises(PaintError) as e:
            grow.grown_component(labels, [0, 0, 0], point, atoms)
        assert kind(e) == expected
    with pytest.raises(PaintError) as e:
        grow.grown_component(np.ones((1, 1, 2), np.uint64), [0, 0, 0], [0, 0, 0], {1})
    assert kind(e) == 'nothing_to_split'


@pytest.mark.parametrize('body', [
    {'grow': None}, {'grow': {}, 'sources': []}, {'grow': {}, 'paint': {}},
    {'grow': {}, 'sinks': []}, {'grow': {'point_nm': [1, 1, 1], 'extra': 1}},
    {'grow': {'point_nm': [True, 1, 1]}}, {'grow': {'point_nm': [float('nan'), 1, 1]}},
    {'grow': {'point_nm': [1, 1]}}, {'grow': {'point_nm': [9, 1, 1]}},
    {'grow': {'point_nm': [10 ** 400, 1, 1]}},
    {'grow': {'point_nm': [1, 1, 1], 'root_id': -1}},
])
def test_parse_refuses(body):
    with pytest.raises(PaintError) as e:
        grow.parse_grow(body, {'resolution_nm_xyz': [1, 1, 1], 'shape_xyz': [4, 4, 4]})
    assert kind(e) == 'limit'


def test_disabled_mixed_request_is_rejected_before_graph(monkeypatch):
    from flask import Flask
    from pychunkedgraph.app import app_utils
    monkeypatch.setattr(app_utils, 'get_cg', lambda *args, **kwargs: pytest.fail('unexpected graph access'))
    spec = {'graph_id': 'fixture', 'shape_xyz': [4, 4, 4], 'resolution_nm_xyz': [1, 1, 1],
            'supervoxel_split': {'enabled': False}}
    with Flask(__name__).test_request_context('/split', method='POST'):
        with pytest.raises(PaintError) as exc:
            grow.grow_split('fixture', spec, {'grow': {'point_nm': [1, 1, 1]}, 'sources': []})
    assert exc.value.kind == 'limit'


def test_snapshot_reads_latest_under_lock(monkeypatch):
    class CG:
        def get_roots(self, ids, **kwargs):
            assert not kwargs
            return [9] * len(ids)
    cg = CG()
    op = SimpleNamespace(cg=cg, parent_ts=None, removed_edges=[[1, 2]])
    monkeypatch.setattr(grow, 'graph_snapshot', lambda cg, root: ({1, 2}, {(1, 2)}))
    grow.validate_snapshot(op, 9, {1, 2}, {(1, 2)}, {(1, 2)})
    for change in ('root', 'atoms', 'edges', 'removed', 'parent'):
        op = SimpleNamespace(cg=cg, parent_ts=None, removed_edges=[[1, 2]])
        root, atoms, edges, removed = 9, {1, 2}, {(1, 2)}, {(1, 2)}
        if change == 'root': root = 10
        if change == 'atoms': atoms = {1, 2, 3}
        if change == 'edges': edges = set()
        if change == 'removed': op.removed_edges = [[1, 3]]
        if change == 'parent': op.parent_ts = datetime.now(timezone.utc)
        with pytest.raises(PaintError) as e:
            grow.validate_snapshot(op, root, atoms, edges, removed)
        assert kind(e) == 'object_changed'


def test_snapshot_keeps_stored_edge_orientation():
    from pychunkedgraph.graph.edges import Edges
    cg = SimpleNamespace(get_subgraph=lambda root: (
        {1: SimpleNamespace(supervoxels=np.array([1, 2], np.uint64))},
        [Edges(np.array([2], np.uint64), np.array([1], np.uint64))]))
    atoms, edges, orientations = grow.graph_snapshot(cg, 9, oriented=True)
    assert atoms == {1, 2} and edges == {(1, 2)}
    assert orientations[(1, 2)] == (2, 1)
    op = SimpleNamespace(cg=cg, parent_ts=None, removed_edges=[[2, 1]])
    cg.get_roots = lambda ids: [9] * len(ids)
    grow.validate_snapshot(op, 9, atoms, edges, [(2, 1)])


def test_exact_timestamp_snapshot_and_unisolated_cases(monkeypatch):
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(grow, '_log', lambda cg, op: ({}, timestamp))
    ret = SimpleNamespace(operation_id=123, new_root_ids=[10, 20])
    class CG:
        def __init__(self, at_time): self.at_time = at_time; self.calls = []
        def get_roots(self, ids, **kwargs):
            self.calls.append(kwargs)
            return self.at_time if kwargs else [30, 30, 20]
    predicted = {frozenset({1, 2}), frozenset({3})}
    cg = CG([10, 10, 20])
    result = grow.verify_partition(cg, ret, {1, 2}, {3}, predicted)
    assert result['verified'] is True and result['changed_since'] is True
    assert cg.calls == [{'time_stamp': timestamp}, {}]
    # Exclusive T (old root), or a later edit included at T, cannot certify.
    for roots in ([9, 9, 9], [30, 30, 20]):
        cg = CG(roots)
        result = grow.verify_partition(cg, ret, {1, 2}, {3}, predicted)
        assert result['verified'] is None and result['verification_error']
        assert cg.calls == [{'time_stamp': timestamp}]
    wrong = grow.verify_partition(CG([10, 20, 20]), ret, {1, 2}, {3}, predicted)
    assert wrong['verified'] is False and wrong['grown_root'] is None


def test_snapshot_log_failure(monkeypatch):
    monkeypatch.setattr(grow, '_log', lambda *args: (_ for _ in ()).throw(RuntimeError('log unavailable')))
    result = grow.verify_partition(None, SimpleNamespace(operation_id=123), {1}, {2}, set())
    assert result['verified'] is None and 'log unavailable' in result['verification_error']


def test_missing_operation_timestamp_does_not_use_log_cell_time():
    cg = SimpleNamespace(client=SimpleNamespace(read_log_entry=lambda op: ({}, datetime.now(timezone.utc))))
    result = grow.verify_partition(cg, SimpleNamespace(operation_id=123), {1}, {2}, set())
    assert result['verified'] is None and 'no operation timestamp' in result['verification_error']


def test_hooks_reject_before_native_and_capture_write(monkeypatch):
    from pychunkedgraph.graph import operation, exceptions
    calls = []
    def native_apply(op, *, operation_id, timestamp):
        calls.append(('apply', operation_id, timestamp))
        return ('roots', 'lvl2', 'rows')
    def native_update(op):
        return [9]
    def native_write(op, lock, timestamp, roots, lvl2, rows, old):
        calls.append(('write', lock, timestamp, roots, lvl2, rows, old))
        return 'native result'
    monkeypatch.setattr(operation.SplitOperation, '_apply', native_apply)
    monkeypatch.setattr(operation.SplitOperation, '_update_root_ids', native_update)
    monkeypatch.setattr(operation.GraphEditOperation, '_write', native_write)
    grow.install_grow_hooks()
    op = SimpleNamespace()
    assert operation.SplitOperation._apply(op, operation_id=5, timestamp='t') == ('roots', 'lvl2', 'rows')
    lock = SimpleNamespace(operation_id=5)
    assert operation.GraphEditOperation._write(op, lock, 't', [10], [11], ['row'], [9]) == 'native result'
    def reject(op):
        raise PaintError('object_changed', 'changed')
    with grow.grow_context(reject) as ctx:
        with pytest.raises(exceptions.PreconditionError):
            operation.SplitOperation._apply(op, operation_id=5, timestamp='t')
        assert ctx.error.kind == 'object_changed' and not ctx.applied
    assert len([call for call in calls if call[0] == 'apply']) == 1
    with grow.grow_context(lambda op: None) as ctx:
        operation.SplitOperation._apply(op, operation_id=5, timestamp='t')
        operation.GraphEditOperation._write(op, lock, 't', [10], [11], ['row'], [9])
        assert ctx.applied and ctx.operation_id == 5
        assert ctx.captured == (5, [10], [11], [9])


@pytest.mark.parametrize('scenario', ['preapply', 'write_started', 'unreadable_log', 'success_captured',
                                     'success_no_capture', 'publish_failed', 'publish_skipped'])
def test_http_commit_classification_and_publication(monkeypatch, tmp_path, scenario):
    from contextlib import nullcontext
    from flask import Flask, g, jsonify
    from pychunkedgraph.app import app_utils
    from pychunkedgraph.app.segmentation import common
    from pychunkedgraph.graph import attributes, operation
    import supervoxel_history
    import supervoxel_paint_history
    import supervoxel_refine
    import supervoxel_service

    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ret = operation.GraphEditOperation.Result(123, np.array([10, 20], np.uint64),
                                               np.array([30], np.uint64), np.array([9], np.uint64))
    if scenario == 'publish_skipped':
        ret = ret._replace(new_lvl2_ids=np.array([], np.uint64))
    publications = []
    class CG:
        cache = 'old cache'
        def remove_edges(self, user, **kwargs):
            assert user == 'tester'
            assert kwargs['mincut'] is False and kwargs['atomic_edges'] == [(2, 1)]
            ctx = grow.active_grow.get()
            if scenario == 'preapply':
                raise RuntimeError('apply failed')
            if scenario in ('write_started', 'unreadable_log', 'success_captured', 'success_no_capture'):
                ctx.operation_id, ctx.applied = 123, True
                if scenario == 'success_captured':
                    ctx.captured = tuple(ret)
                raise RuntimeError('native write or release failed')
            return ret
    cg = CG()
    def fake_log(cg, op):
        assert cg.cache is None
        if scenario == 'unreadable_log':
            raise OSError('log unavailable')
        status = (attributes.OperationLogs.StatusCodes.WRITE_STARTED.value if scenario == 'write_started'
                  else attributes.OperationLogs.StatusCodes.SUCCESS.value)
        return {attributes.OperationLogs.Status: status, attributes.OperationLogs.RootID: [10, 20]}, timestamp
    def publish(table, user, result, **kwargs):
        publications.append(result)
        if scenario == 'publish_failed':
            raise OSError('publisher down')
    monkeypatch.setattr(app_utils, 'get_cg', lambda *args, **kwargs: cg)
    monkeypatch.setattr(supervoxel_paint_history, 'paint_lock', lambda *args: nullcontext())
    monkeypatch.setattr(supervoxel_paint_history, 'recover_paint', lambda *args: None)
    monkeypatch.setattr(supervoxel_refine, 'fixture_fault', lambda *args, **kwargs: None)
    monkeypatch.setattr(supervoxel_history, 'read_epoch', lambda *args: 0)
    monkeypatch.setattr(grow, 'install_grow_hooks', lambda: None)
    monkeypatch.setattr(grow, '_lookup', lambda *args: (9, {1, 2}, {(1, 2)}, {(1, 2): (2, 1)},
                                                       {1}, {2}, 7, {1: [1, 1, 1]}))
    monkeypatch.setattr(grow, '_log', fake_log)
    monkeypatch.setattr(grow, 'verify_partition', lambda *args: {
        'verified': True, 'verification_error': None, 'grown_root': '10',
        'remainder_roots': ['20'], 'changed_since': False})
    monkeypatch.setattr(common, 'publish_edit', publish)
    spec = {'graph_id': 'fixture', 'shape_xyz': [4, 4, 4], 'resolution_nm_xyz': [1, 1, 1],
            'supervoxel_split': {'enabled': True, 'grow': {'enabled': True}}}
    app = Flask(__name__)
    app.config['TESTING'] = False
    supervoxel_service.attach(app, str(tmp_path))
    @app.post('/split')
    def split():
        g.auth_user = {'id': 'tester'}
        value = grow.grow_split('fixture', spec, {'grow': {'point_nm': [1, 1, 1]}})
        return jsonify({'operation_id': str(value.operation_id),
                        'new_root_ids': list(map(str, value.new_root_ids))})
    response = app.test_client().post('/split')
    data = response.get_json()
    if scenario == 'preapply':
        assert response.status_code == 500
        assert data is None or not data.get('grow', {}).get('operation_id')
        assert not publications
    elif scenario in ('write_started', 'unreadable_log'):
        assert response.status_code == 500
        assert data['grow']['operation_id'] == '123' and data['grow']['commit'] == 'uncertain'
        assert data['grow']['log_status'] == ('WRITE_STARTED' if scenario == 'write_started' else None)
        assert not publications
    elif scenario == 'success_no_capture':
        assert response.status_code == 500
        assert data['grow'] == {'operation_id': '123', 'commit': 'committed',
                                'new_root_ids': ['10', '20'], 'publication': {'status': 'not_attempted'}}
        assert not publications
    else:
        assert response.status_code == 200 and data['operation_id'] == '123'
        assert data['new_root_ids'] == ['10', '20'] and data['grow']['verified'] is True
        if scenario == 'success_captured':
            assert data['grow']['commit_warning'] == 'native write or release failed'
            assert len(publications) == 1 and tuple(publications[0]) == tuple(ret)
        elif scenario == 'publish_failed':
            assert data['grow']['publication'] == {'status': 'failed', 'error': 'publisher down'}
            assert len(publications) == 1
        else:
            assert data['grow']['publication'] == {'status': 'skipped'} and not publications


@pytest.mark.parametrize('capture', [True, False])
def test_native_execute_success_then_release_failure_on_v1_split(monkeypatch, tmp_path, capture):
    """Drive pinned execute/_write through v1 serialization using fake storage and locks."""
    from contextlib import nullcontext
    from inspect import unwrap
    from flask import Flask, g
    from pychunkedgraph.app import app_utils
    from pychunkedgraph.app.segmentation import common
    from pychunkedgraph.app.segmentation.v1 import routes
    from pychunkedgraph.graph import attributes, locks, operation
    import source_label_policy
    import supervoxel_history
    import supervoxel_paint_history
    import supervoxel_refine
    import supervoxel_service

    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    writes, publications, root_reads = [], [], []
    roots = np.array([10, 20], np.uint64)
    l2 = np.array([30, 31], np.uint64)
    old = np.array([9], np.uint64)
    status_column = attributes.OperationLogs.Status
    time_column = attributes.OperationLogs.OperationTimeStamp
    root_column = attributes.OperationLogs.RootID

    class Client:
        def __init__(self): self.log = {}
        def get_consolidated_lock_timestamp(self, *args): return timestamp
        def write(self, rows, *args, **kwargs):
            writes.append(rows)
            for row in rows:
                if isinstance(row, dict): self.log.update(row)
        def read_log_entry(self, op): return self.log.copy(), timestamp
    class CG:
        graph_id = 'fixture'
        def __init__(self):
            self.client = Client()
            self.meta = SimpleNamespace(custom_data={}, READ_ONLY=False)
            self.cache = None
        def get_chunk_layers(self, ids): return np.ones(len(ids), np.uint8)
        def get_roots(self, ids, **kwargs):
            root_reads.append(kwargs)
            if kwargs.get('time_stamp') is timestamp or self.client.log.get(status_column) == 0:
                return np.array([10, 20], np.uint64)
            return np.array([9, 9], np.uint64)
        def remove_edges(self, user, **kwargs):
            assert kwargs['atomic_edges'] == [(2, 1)] and kwargs['mincut'] is False
            return operation.SplitOperation(self, user_id=user, removed_edges=kwargs['atomic_edges'],
                        source_coords=kwargs['source_coords'], sink_coords=kwargs['sink_coords']).execute()
    class RootLock:
        def __init__(self, cg, root_ids, **kwargs):
            assert list(root_ids) == [9]
            self.operation_id = np.uint64(123)
            self.locked_root_ids = old
            self.privileged_mode = False
        def __enter__(self): return self
        def __exit__(self, *args): return False
    class IndefiniteLock:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args):
            assert cg.client.log[status_column] == attributes.OperationLogs.StatusCodes.SUCCESS.value
            raise RuntimeError('release failed after success')
    def create_log(self, *, operation_id, timestamp, operation_ts, new_root_ids, status=1, exception=''):
        return {status_column: status, time_column: operation_ts, root_column: new_root_ids}
    def native_apply(self, *, operation_id, timestamp):
        assert int(operation_id) == 123
        return roots, l2, ['graph rows']
    def publish(table, user, result, **kwargs): publications.append((table, user, result, kwargs))
    cg = CG()
    spec = {'graph_id': 'fixture', 'shape_xyz': [4, 4, 4], 'resolution_nm_xyz': [1, 1, 1],
            'supervoxel_split': {'enabled': True, 'grow': {'enabled': True}}}
    monkeypatch.setattr(locks, 'RootLock', RootLock)
    monkeypatch.setattr(locks, 'IndefiniteRootLock', IndefiniteLock)
    monkeypatch.setattr(operation.SplitOperation, '_update_root_ids', lambda op: old)
    monkeypatch.setattr(operation.SplitOperation, '_apply', native_apply)
    monkeypatch.setattr(operation.SplitOperation, '_create_log_record', create_log)
    # Start from the pinned native _write even if another test installed wrappers.
    native_write = unwrap(operation.GraphEditOperation._write)
    monkeypatch.setattr(operation.GraphEditOperation, '_write', native_write)
    grow.install_grow_hooks()
    if not capture:
        # Deliberately bypass only the grow _write capture, retaining native write.
        operation.GraphEditOperation._write = native_write
        monkeypatch.setattr(grow, 'install_grow_hooks', lambda: None)
    monkeypatch.setattr(app_utils, 'get_cg', lambda *args, **kwargs: cg)
    monkeypatch.setattr(supervoxel_paint_history, 'paint_lock', lambda *args: nullcontext())
    monkeypatch.setattr(supervoxel_paint_history, 'recover_paint', lambda *args: None)
    monkeypatch.setattr(supervoxel_refine, 'fixture_fault', lambda *args, **kwargs: None)
    monkeypatch.setattr(supervoxel_history, 'read_epoch', lambda *args: 0)
    monkeypatch.setattr(grow, 'graph_snapshot', lambda cg, root: ({1, 2}, {(1, 2)}))
    monkeypatch.setattr(grow, '_lookup', lambda *args: (9, {1, 2}, {(1, 2)}, {(1, 2): (2, 1)},
                                                       {1}, {2}, 7, {1: [1, 1, 1]}))
    monkeypatch.setattr(common, 'publish_edit', publish)
    monkeypatch.setattr(supervoxel_service, 'configuration', lambda *args: spec)
    monkeypatch.setattr(common, 'handle_split', common.handle_split)
    source_label_policy.install(common)
    app = Flask(__name__)
    from pychunkedgraph.app import CustomJSONProvider
    app.json = CustomJSONProvider(app)
    supervoxel_service.attach(app, str(tmp_path))
    @app.before_request
    def user(): g.auth_user = {'id': 'tester'}
    # Invoke the actual v1 handler and serializer through Flask, with auth and
    # table-remapping decorators bypassed (their behavior is orthogonal here).
    app.add_url_rule('/segmentation/api/v1/table/<table_id>/split',
                     view_func=unwrap(routes.handle_split), methods=['POST'])
    response = app.test_client().post('/segmentation/api/v1/table/fixture/split',
                                      json={'grow': {'point_nm': [1, 1, 1]}})
    assert [row[0][status_column] for row in writes] == [1, 3, 0]
    assert writes[1][1] == 'graph rows'
    if capture:
        assert response.status_code == 200, response.get_data(as_text=True)
        assert int(response.json['operation_id']) == 123
        assert list(map(int, response.json['new_root_ids'])) == [10, 20]
        assert response.json['grow']['commit_warning'] == 'release failed after success'
        assert response.json['grow']['verified'] is True
        assert {'time_stamp': timestamp} in root_reads
        assert len(publications) == 1
        pubret = publications[0][2]
        assert list(pubret.new_lvl2_ids) == [30, 31] and list(pubret.old_root_ids) == [9]
    else:
        assert response.status_code == 500, response.get_data(as_text=True)
        assert response.json['grow'] == {'operation_id': '123', 'commit': 'committed',
                'new_root_ids': ['10', '20'], 'publication': {'status': 'not_attempted'}}
        assert not publications


def test_grow_apply_serializes_competing_root_edit(monkeypatch):
    """A fake native lock held during _apply prevents a competing edit."""
    import threading
    from pychunkedgraph.graph import operation
    mutex = threading.Lock()
    attempted = []
    def native(op, *, operation_id, timestamp):
        def other_edit():
            locked = mutex.acquire(blocking=False)
            attempted.append(locked)
            if locked:
                mutex.release()
        thread = threading.Thread(target=other_edit)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive() and attempted == [False]
        return 'grow applied'
    monkeypatch.setattr(operation.SplitOperation, '_apply', native)
    monkeypatch.setattr(operation.SplitOperation, '_update_root_ids', lambda op: [9])
    monkeypatch.setattr(operation.GraphEditOperation, '_write', lambda *args: None)
    grow.install_grow_hooks()
    with grow.grow_context(lambda op: None) as ctx:
        with mutex:  # fake RootLock, acquired before native _apply as in execute
            assert operation.SplitOperation._apply(object(), operation_id=123, timestamp='t') == 'grow applied'
        assert ctx.applied
    assert mutex.acquire(blocking=False)
    mutex.release()


@pytest.mark.parametrize('grow_first', [False, True])
def test_manual_and_grow_apply_wrappers_compose(monkeypatch, grow_first):
    from pychunkedgraph.graph import operation
    import supervoxel_paint_service as paint
    events = []
    def native(op, *, operation_id, timestamp):
        events.append('native')
        return 'result'
    for cls in (operation.SplitOperation, operation.MergeOperation):
        monkeypatch.setattr(cls, '_apply', native)
        monkeypatch.setattr(cls, '_create_log_record', cls._create_log_record)
    monkeypatch.setattr(operation.SplitOperation, '_update_root_ids', lambda op: [9])
    monkeypatch.setattr(operation.GraphEditOperation, '_write', lambda *args: None)
    if grow_first:
        grow.install_grow_hooks()
        paint.install_manual_hooks()
    else:
        paint.install_manual_hooks()
        grow.install_grow_hooks()
    assert operation.SplitOperation._apply(object(), operation_id=1, timestamp='t') == 'result'
    with grow.grow_context(lambda op: events.append('grow')):
        assert operation.SplitOperation._apply(object(), operation_id=1, timestamp='t') == 'result'
    journal = SimpleNamespace(hand_off=lambda step: events.append(('handoff', step)))
    with paint.manual_native_operation(journal, 'm1', lambda op: events.append('manual')):
        assert operation.SplitOperation._apply(object(), operation_id=1, timestamp='t') == 'result'
    assert events == ['native', 'grow', 'native', 'manual', ('handoff', 'm1'), 'native']


@pytest.mark.parametrize('grow_first', [False, True])
def test_paint_and_grow_write_wrappers_compose(monkeypatch, grow_first):
    from google.cloud.bigtable.table import Table
    from pychunkedgraph.graph import locks, operation
    from pychunkedgraph.graph.client.bigtable.client import Client
    import supervoxel_paint_service as paint
    events = []
    def native(op, *args):
        events.append(args)
        return 'result'
    monkeypatch.setattr(operation.GraphEditOperation, '_write', native)
    monkeypatch.setattr(operation.SplitOperation, '_apply', lambda *args, **kwargs: None)
    monkeypatch.setattr(operation.SplitOperation, '_update_root_ids', lambda op: [9])
    # install_hooks wraps these bindings too; make monkeypatch restore all of them.
    for obj, name in [(operation.MulticutOperation, '_apply'), (operation, 'run_multicut'),
                      (operation, 'get_bbox'), (Table, 'mutate_rows'),
                      (locks.IndefiniteRootLock, '__enter__'), (Client, 'renew_locks')]:
        original = getattr(obj, name)
        if obj is operation.MulticutOperation and name == '_apply':
            from inspect import unwrap
            original = unwrap(original)
        monkeypatch.setattr(obj, name, original)
    monkeypatch.setattr(paint, '_fault', lambda *args, **kwargs: None)
    if grow_first:
        grow.install_grow_hooks()
        paint.install_hooks()
    else:
        paint.install_hooks()
        grow.install_grow_hooks()
    cg = SimpleNamespace(cache='old')
    op = SimpleNamespace(cg=cg)
    lock = SimpleNamespace(operation_id=123)
    args = (lock, 't', [10], [11], ['row'], [9])
    assert operation.GraphEditOperation._write(op, *args) == 'result'
    with grow.grow_context(lambda op: None) as ctx:
        assert operation.GraphEditOperation._write(op, *args) == 'result'
        assert ctx.captured == (123, [10], [11], [9])
    context = SimpleNamespace(cg=cg, write_entries=0, operation_id=123)
    token = paint.active_paint.set(context)
    try:
        assert operation.GraphEditOperation._write(op, *args) == 'result'
    finally:
        paint.active_paint.reset(token)
    assert context.write_entries == 1
    assert events == [args, args, args]
