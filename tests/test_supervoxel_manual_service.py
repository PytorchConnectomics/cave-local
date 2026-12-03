"""Manual native-split planning writes witnesses before any edit."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import time

import numpy as np
import pytest

pytest.importorskip('pychunkedgraph')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import supervoxel_manual_service as service
from supervoxel_paint_service import active_manual_edges
from supervoxel_manual_state import pack_voxels
from supervoxel_paint_history import ManualJournal
from supervoxel_paint import PaintError


def test_expired_manual_lock_wait_stops_before_planning(tmp_path, monkeypatch):
    monkeypatch.setattr(service, 'prepare_manual', lambda *a, **kw: pytest.fail('planned after deadline'))
    with pytest.raises(PaintError) as caught:
        service.run_manual(None, None, [], {}, {}, 'u', data_dir=tmp_path,
                           deadline=time.monotonic() - 1)
    assert caught.value.kind == 'deadline'


def make_view():
    tables = SimpleNamespace(ids=np.array([1, 2, 3], np.uint64),
                             index=np.array([[1, 0, 0, 0, 0], [2, 0, 1, 0, 0],
                                             [3, 0, 2, 0, 0]], np.uint64))
    return SimpleNamespace(tables=tables, leaves=lambda root: [1, 2, 3],
                           atoms_at=lambda points: np.array([p[0] + 1 for p in points], np.uint64))


def test_split_records_witnesses_and_boundary_before_native_operation(tmp_path, monkeypatch):
    journal = ManualJournal.create(tmp_path, {'mode': 'erase', 'roots': [100],
        'effective_voxels': pack_voxels([[0, 0, 0]]), 'target_witnesses': [[2, 0, 0]]}, request_id='r')
    @contextmanager
    def native_context(journal, step_id, validator):
        yield
    monkeypatch.setattr(service, 'manual_native_operation', native_context)
    def remove_edges(user_id, *, atomic_edges, mincut):
        disk = json.loads(journal.path.read_text())
        assert disk['target_witnesses'] == [[2, 0, 0], [1, 0, 0]]
        assert disk['steps'][0]['edges'] == [['1', '2'], ['1', '3']]
        assert not mincut and len(atomic_edges) == 2
        journal.bind_native('split', 4).hand_off('split')
        return SimpleNamespace(operation_id=4, new_root_ids=np.array([101, 102], np.uint64))
    cg = SimpleNamespace(get_roots=lambda ids: np.full(len(ids), 100, np.uint64),
                         get_subgraph_edges=lambda root: np.array([[1, 2], [1, 3]], np.uint64),
                         get_subgraph_leaves=lambda root: np.array([1, 2, 3], np.uint64),
                         get_parents=lambda ids: np.full(len(ids), 5, np.uint64),
                         get_atomic_cross_edges=lambda ids: {},
                         remove_edges=remove_edges)
    service.execute_split(cg, journal, 'split', 100, [1], make_view(), 'u', data_dir=tmp_path)
    disk = json.loads(journal.path.read_text())
    assert disk['steps'][0]['result']['new_root_ids'] == ['101', '102']
    assert disk['roots'] == [100, 101, 102]


def test_split_refuses_invalid_boundary_witness_before_record_intent(tmp_path):
    journal = ManualJournal.create(tmp_path, {'mode': 'erase', 'roots': [100],
        'effective_voxels': pack_voxels([[0, 0, 0], [1, 0, 0]]), 'target_witnesses': [[2, 0, 0]]}, request_id='r')
    cg = SimpleNamespace(get_roots=lambda ids: np.full(len(ids), 100, np.uint64),
                         get_subgraph_edges=lambda root: np.array([[1, 2], [1, 3]], np.uint64),
                         get_subgraph_leaves=lambda root: np.array([1, 2, 3], np.uint64),
                         get_parents=lambda ids: np.full(len(ids), 5, np.uint64),
                         get_atomic_cross_edges=lambda ids: {})
    with pytest.raises(PaintError, match='witness'):
        service.execute_split(cg, journal, 'split', 100, [1], make_view(), 'u', data_dir=tmp_path)
    assert not journal.data['steps']


def test_active_edges_exclude_inactive_cross_edge_even_with_alternate_path():
    cg = SimpleNamespace(
        get_subgraph_leaves=lambda root: np.array([1, 2, 3, 4], np.uint64),
        get_parents=lambda ids: np.array([10, 10, 20, 30], np.uint64),
        get_subgraph_edges=lambda root: np.array([[1, 2], [1, 3], [2, 3], [3, 4]], np.uint64),
        get_atomic_cross_edges=lambda ids: {10: {2: np.array([[2, 3]], np.uint64)},
                                            20: {2: np.array([[3, 4]], np.uint64)}})
    assert active_manual_edges(cg, 100) == [(1, 2), (2, 3), (3, 4)]


def test_prepare_records_target_and_foreign_witnesses_before_refine(tmp_path, monkeypatch):
    import supervoxel_manual_projection as projection
    monkeypatch.setattr(projection, 'plan_manual_steps', lambda *args, **kwargs: [
        ('refine-2', 'refinement'), ('allocation', 'allocation'),
        ('split-200', 'split'), ('merge-0', 'merge'), ('merge-1', 'merge')])
    paint = SimpleNamespace(mode='add', target=100, anchor_nm=(10, 10, 10), original={'version': 2})
    cg = SimpleNamespace(is_latest_roots=lambda ids: [True], get_roots=lambda ids: [200],
                         get_chunk_layer=lambda atom: 5, meta=SimpleNamespace(layer_count=5))
    view = SimpleNamespace(atoms_at=lambda points: np.array([2, 0], np.uint64),
        atom_size=lambda atom: 2,
        unpainted_witness=lambda root, points, anchor_nm=None: [3, 3, 3] if root == 100 else [1, 1, 1])
    limits = {'max_painted_atoms': 256, 'max_other_objects': 8, 'max_edit_operations': 32,
              'max_paint_voxels': 200000}
    spec = {'graph_chunk_xyz': [16, 16, 8], 'resolution_nm_xyz': [8, 8, 24]}
    journal, classified = service.prepare_manual(cg, paint, [[0, 0, 0], [1, 0, 0]], view, spec, limits, tmp_path)
    disk = json.loads(journal.path.read_text())
    assert disk['target_witnesses'] == [[3, 3, 3]]
    assert disk['foreign_witnesses'] == [[1, 1, 1]]
    assert classified['partial_atoms'] == [2]
    assert disk['planned_steps_sealed'] is True
    assert [(step['step_id'], step['status']) for step in disk['steps']] == [
        ('refine-2', 'planned'), ('allocation', 'planned'), ('split-200', 'planned'),
        ('merge-0', 'planned'), ('merge-1', 'planned')]


def test_non_root_target_is_rejected_before_record_or_voxel_reads(tmp_path):
    paint = SimpleNamespace(mode='add', target=100, anchor_nm=None, original={'version': 2})
    cg = SimpleNamespace(get_chunk_layer=lambda node: 2, meta=SimpleNamespace(layer_count=5),
                         is_latest_roots=lambda ids: [True])
    view = SimpleNamespace(atoms_at=lambda points: pytest.fail('must reject before voxel lookup'))
    with pytest.raises(PaintError) as error:
        service.prepare_manual(cg, paint, [[0, 0, 0]], view, {}, {}, tmp_path)
    assert error.value.kind == 'bad_target'
    assert not (tmp_path / 'supervoxel_splits').exists()


def test_recheck_rejects_claimed_piece_with_unpainted_voxels():
    classified = {'effective_voxels': np.array([[0, 0, 0]]),
                  'effective_roots': np.array([100], np.uint64)}
    cg = SimpleNamespace(get_roots=lambda ids: [100])
    view = SimpleNamespace(atoms_at=lambda points: [1], atom_size=lambda atom: 2)
    with pytest.raises(PaintError, match='partly claimed'):
        service.recheck_after_refine(cg, classified, view)


def test_bind_nodes_does_not_adopt_extra_supervoxels():
    cg = SimpleNamespace(get_roots=lambda atoms: np.array([200], np.uint64))
    view = SimpleNamespace(leaves=lambda root: [1, 2])
    with pytest.raises(PaintError, match='unpainted'):
        service.bind_nodes(cg, view, [1], [200])


def test_one_merge_uses_voxel_coordinates_and_records_intent(tmp_path, monkeypatch):
    import supervoxel_manual_planning as planning
    monkeypatch.setattr(planning, 'choose_merge', lambda *args, **kwargs:
                        (200, 2, 1, [1, 0, 0], [0, 0, 0], True))
    @contextmanager
    def native_context(journal, step_id, validator):
        yield
    monkeypatch.setattr(service, 'manual_native_operation', native_context)
    journal = ManualJournal.create(tmp_path, {'mode': 'add', 'roots': [100, 200],
        'effective_voxels': pack_voxels([[1, 0, 0]]), 'target_witnesses': [[0, 0, 0]]}, request_id='r')
    def add(user, edges, *, source_coords, sink_coords):
        assert source_coords == [[1, 0, 0]] and sink_coords == [[0, 0, 0]]
        assert json.loads(journal.path.read_text())['steps'][0]['contact'] is True
        journal.bind_native('merge-0', 99).hand_off('merge-0')
        return SimpleNamespace(new_root_ids=np.array([300], np.uint64))
    cg = SimpleNamespace(get_roots=lambda atoms: np.array([100 if int(a) == 1 else 200 for a in atoms], np.uint64),
                         add_edges=add)
    view = SimpleNamespace(atoms_at=lambda points: [int(p[0]) + 1 for p in points])
    target, markers = service.execute_merges(cg, journal, {200: {2}}, 100, view,
        {'resolution_nm_xyz': [8, 8, 24]}, {'max_contact_voxels': 100}, 'u', data_dir=tmp_path)
    assert target == 300 and markers == []
