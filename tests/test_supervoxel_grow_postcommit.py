"""Grow post-commit and root-lock race regressions with fake PCG I/O."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('pychunkedgraph')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import supervoxel_grow as grow
from supervoxel_paint import PaintError


def test_summary_exception_retains_native_result_through_http(monkeypatch, tmp_path):
    from flask import Flask, g, jsonify
    from pychunkedgraph.app import app_utils
    from pychunkedgraph.app.segmentation import common
    from pychunkedgraph.graph import operation
    import supervoxel_history
    import supervoxel_paint_history
    import supervoxel_refine
    import supervoxel_service

    ret = operation.GraphEditOperation.Result(123, np.array([10, 20], np.uint64),
                                               np.array([], np.uint64), np.array([9], np.uint64))
    cg = SimpleNamespace(remove_edges=lambda *args, **kwargs: ret)
    monkeypatch.setattr(app_utils, 'get_cg', lambda *args, **kwargs: cg)
    monkeypatch.setattr(supervoxel_paint_history, 'paint_lock', lambda *args: nullcontext())
    monkeypatch.setattr(supervoxel_paint_history, 'recover_paint', lambda *args: None)
    def fault(point, **kwargs):
        if point == 'grow_before_verify':
            raise RuntimeError('summary construction failed')
    monkeypatch.setattr(supervoxel_refine, 'fixture_fault', fault)
    monkeypatch.setattr(supervoxel_history, 'read_epoch', lambda *args: 0)
    monkeypatch.setattr(grow, 'install_grow_hooks', lambda: None)
    monkeypatch.setattr(grow, '_lookup', lambda *args: (9, {1, 2}, {(1, 2)}, {(1, 2): (2, 1)},
                                                       {1}, {2}, 7, {1: [1, 1, 1]}))
    monkeypatch.setattr(common, 'publish_edit', lambda *args, **kwargs: pytest.fail('should skip publication'))
    spec = {'graph_id': 'fixture', 'shape_xyz': [4, 4, 4], 'resolution_nm_xyz': [1, 1, 1],
            'supervoxel_split': {'enabled': True, 'grow': {'enabled': True}}}
    app = Flask(__name__)
    supervoxel_service.attach(app, str(tmp_path))
    @app.post('/split')
    def split():
        g.auth_user = {'id': 'tester'}
        result = grow.grow_split('fixture', spec, {'grow': {'point_nm': [1, 1, 1]}})
        return jsonify({'operation_id': str(result.operation_id),
                        'new_root_ids': list(map(str, result.new_root_ids))})
    response = app.test_client().post('/split')
    assert response.status_code == 200
    assert response.json['operation_id'] == '123' and response.json['new_root_ids'] == ['10', '20']
    assert response.json['grow'] == {'operation_id': '123', 'summary_error': 'summary construction failed'}


@pytest.mark.parametrize('mismatch', ['root', 'atoms', 'edge', 'removed', 'parent', 'race'])
def test_apply_wrapper_aborts_each_snapshot_mismatch_before_native(monkeypatch, mismatch):
    from pychunkedgraph.graph import exceptions, operation
    calls, root_reads = [], []
    state = {'root': 9, 'atoms': {1, 2}, 'edges': {(1, 2)}}
    class CG:
        def get_roots(self, ids, **kwargs):
            root_reads.append(kwargs)
            return np.full(len(ids), state['root'], np.uint64)
    cg = CG()
    op = SimpleNamespace(cg=cg, parent_ts=None, removed_edges=np.array([[1, 2]], np.uint64))
    if mismatch == 'root': state['root'] = 10
    if mismatch == 'atoms': state['atoms'] = {1, 2, 3}
    if mismatch == 'edge': state['edges'] = set()
    if mismatch == 'removed': op.removed_edges = np.array([[1, 3]], np.uint64)
    if mismatch == 'parent': op.parent_ts = 'historical'
    def update(op):
        resolved = [9]
        if mismatch == 'race':
            # Simulate another edit after the native root resolution but before lock acquisition.
            state['root'] = 10
        return resolved
    def native(op, *, operation_id, timestamp):
        calls.append('native apply')
        return 'unexpected'
    monkeypatch.setattr(operation.SplitOperation, '_apply', native)
    monkeypatch.setattr(operation.SplitOperation, '_update_root_ids', update)
    monkeypatch.setattr(operation.GraphEditOperation, '_write', lambda *args: None)
    monkeypatch.setattr(grow, 'graph_snapshot', lambda cg, root: (state['atoms'], state['edges']))
    import supervoxel_refine
    monkeypatch.setattr(supervoxel_refine, 'fixture_fault', lambda *args, **kwargs: None)
    grow.install_grow_hooks()
    validator = lambda current: grow.validate_snapshot(current, 9, {1, 2}, {(1, 2)}, [(1, 2)])
    with grow.grow_context(validator) as ctx:
        assert operation.SplitOperation._update_root_ids(op) == [9]
        with pytest.raises(exceptions.PreconditionError):
            operation.SplitOperation._apply(op, operation_id=123, timestamp='t')
        assert isinstance(ctx.error, PaintError) and ctx.error.kind == 'object_changed'
        assert not ctx.applied and calls == []
    if mismatch == 'race':
        assert root_reads == [{}]  # latest, with no timestamp keyword
