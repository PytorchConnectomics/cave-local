"""Refusal ordering and 6-connectivity at the grow entry point."""
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip('pychunkedgraph')
pytest.importorskip('cc3d')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import supervoxel_grow as grow
from supervoxel_paint import PaintError


@pytest.mark.parametrize('other_zyx', [(0, 1, 1), (1, 1, 1)])
def test_edge_and_corner_contacts_are_not_six_connected(other_zyx):
    labels = np.zeros((2, 2, 2), np.uint64)
    labels[0, 0, 0] = 1
    labels[other_zyx] = 2
    assert grow.grown_component(labels, [0, 0, 0], [0, 0, 0], {1, 2}) == ({1}, {2}, 1)


@pytest.mark.parametrize('body', [
    {'grow': None},
    {'grow': {'point_nm': [0, 0, 0]}, 'paint': {}},
    {'grow': {'point_nm': [0, 0, 0]}, 'sources': []},
    {'grow': {'point_nm': [0, 0, 0]}, 'sinks': [[1]]},
    {'grow': {'point_nm': [0, 0, 0], 'unknown': 1}},
    {'grow': {'point_nm': [float('inf'), 0, 0]}},
    {'grow': {'point_nm': [True, 0, 0]}},
    {'grow': {'point_nm': [0, 0]}},
    {'grow': {'point_nm': [-1, 0, 0]}},
    {'grow': {'point_nm': [4, 0, 0]}},
    {'grow': {'point_nm': [0, 0, 0], 'root_id': True}},
])
def test_invalid_bodies_refuse_before_constructing_graph(monkeypatch, tmp_path, body):
    from flask import Flask
    from pychunkedgraph.app import app_utils
    accessed = []
    def no_graph(*args, **kwargs):
        accessed.append(True)
        raise AssertionError('invalid body constructed a graph')
    monkeypatch.setattr(app_utils, 'get_cg', no_graph)
    spec = {'graph_id': 'fixture', 'shape_xyz': [4, 4, 4], 'resolution_nm_xyz': [1, 1, 1],
            'supervoxel_split': {'enabled': True, 'grow': {'enabled': True}}}
    with Flask(__name__).test_request_context('/split', method='POST'):
        with pytest.raises(PaintError) as exc:
            grow.grow_split('fixture', spec, body, data_dir=tmp_path)
    assert exc.value.kind == 'limit'
    assert not accessed


def test_stale_expected_root_refuses_before_subgraph_or_write(monkeypatch, tmp_path):
    from flask import Flask
    import cloudvolume
    from pychunkedgraph.app import app_utils
    import supervoxel_history
    import supervoxel_paint_history
    class Volume:
        def __getitem__(self, slices):
            return np.ones((1, 1, 1, 1), np.uint64)
    class CG:
        def __init__(self):
            self.calls = []
        def get_root(self, atom):
            self.calls.append(('get_root', int(atom)))
            return 12
        def get_subgraph(self, root):
            self.calls.append(('get_subgraph', int(root)))
            raise AssertionError('stale root read a subgraph')
        def remove_edges(self, *args, **kwargs):
            self.calls.append(('remove_edges',))
            raise AssertionError('stale root reached graph write')
    cg = CG()
    monkeypatch.setattr(cloudvolume, 'CloudVolume', lambda *args, **kwargs: Volume())
    monkeypatch.setattr(supervoxel_history, 'snapshot_read', lambda read, **kwargs: read())
    monkeypatch.setattr(supervoxel_paint_history, 'paint_lock', lambda *args: nullcontext())
    monkeypatch.setattr(supervoxel_paint_history, 'recover_paint', lambda *args: None)
    monkeypatch.setattr(app_utils, 'get_cg', lambda *args, **kwargs: cg)
    spec = {'graph_id': 'fixture', 'shape_xyz': [4, 4, 4], 'resolution_nm_xyz': [1, 1, 1],
            'supervoxel_split': {'enabled': True, 'grow': {'enabled': True}}}
    with Flask(__name__).test_request_context('/split', method='POST'):
        with pytest.raises(PaintError) as exc:
            grow.grow_split('fixture', spec, {'grow': {'point_nm': [0, 0, 0], 'root_id': '11'}},
                            data_dir=tmp_path)
    assert exc.value.kind == 'object_changed'
    assert cg.calls == [('get_root', 1)]
