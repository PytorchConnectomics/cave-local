"""Grow refusals from real lookup and flood must precede native graph writes."""
from contextlib import nullcontext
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


@pytest.mark.parametrize('limit,expected', [
    ({'max_object_atoms': 2}, 'Object has too many supervoxels'),
    ({'max_box_voxels': 3}, 'object too large'),
    ({'max_removed_edges': 1}, 'cut removes too many edges'),
    ({}, 'clicked piece is not one object'),
])
def test_limits_and_disconnected_inside_refuse_without_edit(monkeypatch, tmp_path, limit, expected):
    from flask import Flask, g
    from pychunkedgraph.app import app_utils
    from pychunkedgraph.graph.edges import Edges
    import cloudvolume
    import supervoxel_history
    import supervoxel_paint_history

    # Atoms 1 and 2 touch as voxels, but the graph connects each only to
    # distant atom 3. Removing both boundary edges would split the grown
    # component into two graph components, which must be refused.
    volume = np.array([1, 2, 0, 3], np.uint64).reshape(4, 1, 1, 1)
    class AtomicVolume:
        def __getitem__(self, slices):
            return volume[slices]
    class CG:
        def __init__(self):
            self.removals = []
        def get_root(self, atom):
            assert int(atom) == 1
            return 9
        def get_subgraph(self, root):
            assert int(root) == 9
            return ({9: SimpleNamespace(supervoxels=np.array([1, 2, 3], np.uint64))},
                    [Edges(np.array([1, 2], np.uint64), np.array([3, 3], np.uint64))])
        def remove_edges(self, *args, **kwargs):
            self.removals.append((args, kwargs))
            raise AssertionError('refused request reached graph write')
    cg = CG()
    tables = SimpleNamespace(ids=np.array([1, 2, 3], np.uint64),
        bounds=np.array([[0, 0, 0, 1, 1, 1], [1, 0, 0, 2, 1, 1],
                         [3, 0, 0, 4, 1, 1]], np.int64))
    monkeypatch.setattr(cloudvolume, 'CloudVolume', lambda *args, **kwargs: AtomicVolume())
    monkeypatch.setattr(supervoxel_history, 'load_atom_tables', lambda *args: tables)
    monkeypatch.setattr(supervoxel_history, 'snapshot_read', lambda read, **kwargs: read())
    monkeypatch.setattr(supervoxel_paint_history, 'paint_lock', lambda *args: nullcontext())
    monkeypatch.setattr(supervoxel_paint_history, 'recover_paint', lambda *args: None)
    monkeypatch.setattr(app_utils, 'get_cg', lambda *args, **kwargs: cg)
    spec = {'graph_id': 'fixture', 'shape_xyz': [4, 1, 1], 'resolution_nm_xyz': [1, 1, 1],
            'supervoxel_split': {'enabled': True, 'grow': {'enabled': True, **limit}}}
    app = Flask(__name__)
    with app.test_request_context('/split', method='POST'):
        g.auth_user = {'id': 'tester'}
        with pytest.raises(PaintError) as exc:
            grow.grow_split('fixture', spec, {'grow': {'point_nm': [0, 0, 0]}}, data_dir=tmp_path)
    assert exc.value.kind == ('not_certified' if not limit else 'limit')
    assert expected in str(exc.value)
    assert cg.removals == []
