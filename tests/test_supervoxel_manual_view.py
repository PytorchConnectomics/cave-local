"""Read-only reconciliation adapter resolves exact XYZ voxels and lineage."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pytest

pytest.importorskip('pychunkedgraph')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pychunkedgraph.graph import attributes
from supervoxel_manual_view import ManualStateView
from supervoxel_paint import PaintError
from supervoxel_paint_history import ManualJournal
import supervoxel_manual_view as view_module
import supervoxel_paint_history as history_module


class Volume:
    def __init__(self):
        self.data = np.zeros((4, 4, 2), np.uint64)
        self.data[:2, :, :] = 11
        self.data[2:, :, :] = 12
        self.bounds = SimpleNamespace(minpt=[0, 0, 0], maxpt=[4, 4, 2])
        self.info = {'scales': [{'chunk_sizes': [[2, 2, 2]]}]}
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(key)
        return self.data[key][..., None]


class Graph:
    segmentation_resolution = [1, 1, 1]

    def __init__(self):
        self.client = self
        self.lineage = {100: [101, 102], 101: [103], 102: [103, 104], 103: [], 104: []}

    def get_roots(self, atoms, assert_roots=True):
        return np.array([200 if atom == 11 else 201 for atom in atoms], np.uint64)

    def get_subgraph_leaves(self, root):
        return np.array({200: [11], 201: [12], 300: [11, 12]}[int(root)], np.uint64)

    def is_latest_roots(self, roots):
        return np.array([int(root) in (103, 104, 200, 201, 300) for root in roots])

    def read_node(self, node, properties):
        key = int(node)
        if key not in self.lineage:
            return {}
        values = self.lineage[key]
        if values:
            return {attributes.Hierarchy.NewParent: [SimpleNamespace(value=values)]}
        return {attributes.Hierarchy.Child: [SimpleNamespace(value=[11])]}


@pytest.fixture
def state_view(tmp_path):
    tables = SimpleNamespace(ids=np.array([11, 12], np.uint64),
        index=np.array([[11, 1, 0, 0, 0], [12, 1, 2, 0, 0]], np.uint64),
        bounds=np.array([[0, 0, 0, 2, 4, 2], [2, 0, 0, 4, 4, 2]], np.uint64))
    return ManualStateView(Graph(), tmp_path, volume=Volume(), tables=tables)


def test_atomic_xyz_grouping_and_chunk_bounded_atom_size(state_view):
    assert state_view.atoms_at([[3, 3, 1], [0, 0, 0], [2, 1, 1]]).tolist() == [12, 11, 12]
    assert state_view.roots([11, 12]).tolist() == [200, 201]
    assert state_view.atom_size(11) == 16
    assert all(all(s.stop - s.start <= n for s, n in zip(read, [2, 2, 2]))
               for read in state_view.volume.reads)
    with pytest.raises(ValueError, match='outside'):
        state_view.atoms_at([[4, 0, 0]])


def test_lineage_follows_merges_and_splits_without_duplicates(state_view):
    assert state_view.successors(100) == [103, 104]
    assert state_view.successors(103) == [103]
    with pytest.raises(ValueError, match='does not exist'):
        state_view.successors(999)


def test_state_snapshot_rejects_roots_superseded_by_native_edit(state_view):
    state_view.ensure_current([103, 104, 103])
    state_view.ensure_current([])
    with pytest.raises(RuntimeError, match='changed roots'):
        state_view.ensure_current([100, 103])


def test_witness_anchor_inside_and_exhaustive_fallback(state_view):
    assert state_view.unpainted_witness(200, [[0, 0, 0]], [1.5, 1.5, .5]) == [1, 1, 0]
    assert state_view.unpainted_witness(200, [], [3.5, 1.5, .5]) == [0, 0, 0]
    all_voxels = np.argwhere(state_view.volume.data == 11)
    assert state_view.unpainted_witness(200, all_voxels[:-1]) == all_voxels[-1].tolist()
    assert state_view.unpainted_witness(200, all_voxels) is None
    state_view.max_object_atoms = 1
    with pytest.raises(PaintError) as error:
        state_view.unpainted_witness(300, [])
    assert error.value.kind == 'limit'


def test_root_voxel_iterator_scans_xyz_in_chunks_and_charges_boxes(state_view):
    budget = [32]
    chunks = list(state_view.iter_root_voxels(300, budget))
    assert budget == [0]
    for atom in (11, 12):
        points = np.concatenate([xyz for current, xyz in chunks if current == atom])
        assert set(map(tuple, points)) == set(map(tuple, np.argwhere(state_view.volume.data == atom)))
    assert all(len(points) <= 8 for _, points in chunks)


def test_root_voxel_iterator_refuses_before_exceeding_scan_budget(state_view):
    budget = [7]
    before = len(state_view.volume.reads)
    with pytest.raises(PaintError) as error:
        list(state_view.iter_root_voxels(200, budget))
    assert error.value.kind == 'limit'
    assert budget == [7] and len(state_view.volume.reads) == before
    state_view.max_object_atoms = 1
    with pytest.raises(PaintError) as error:
        list(state_view.iter_root_voxels(300, [100]))
    assert error.value.kind == 'limit'


@pytest.mark.parametrize('method', ['atom_size', 'witness', 'root_voxels'])
def test_chunk_scans_check_deadline_between_reads(state_view, monkeypatch, method):
    calls = []
    def checkpoint(deadline):
        calls.append(deadline)
        if len(calls) >= 4:
            raise PaintError('deadline', 'injected deadline')
    monkeypatch.setattr(view_module, 'check_deadline', checkpoint)
    with pytest.raises(PaintError) as error:
        if method == 'atom_size':
            state_view.atom_size(11)
        elif method == 'witness':
            state_view.unpainted_witness(200, [[0, 0, 0]])
        else:
            list(state_view.iter_root_voxels(200, [100]))
    assert error.value.kind == 'deadline'
    assert len(state_view.volume.reads) <= 1


def test_steps_reject_stale_record_and_do_not_write(state_view, tmp_path):
    journal = ManualJournal.create(tmp_path, {'mode': 'erase'}, request_id='check')
    journal.intent('step1', 'refinement')
    record = ManualJournal.open(tmp_path, 'check').data
    path = journal.path
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    assert state_view.steps(record)[0]['durable_status'] == 'intent'
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    stale = dict(record, mode='add')
    with pytest.raises(RuntimeError, match='changed'):
        state_view.steps(stale)


def test_steps_recover_roots_from_native_success_before_result_update(state_view, tmp_path, monkeypatch):
    journal = ManualJournal.create(tmp_path, {'mode': 'erase'}, request_id='native')
    journal.intent('cut', 'split').bind_native('cut', 77).hand_off('cut')
    log = {attributes.OperationLogs.RootID: np.array([103, 104], np.uint64)}
    monkeypatch.setattr(history_module, '_status', lambda cg, op: (log, 'SUCCESS', None))
    monkeypatch.setattr(view_module, '_status', lambda cg, op: (log, 'SUCCESS', None))
    record = ManualJournal.open(tmp_path, 'native').data
    step = state_view.steps(record)[0]
    assert step['durable_status'] == 'applied'
    assert step['current_recorded_roots'] == ['103', '104']
    assert 'result' not in record['steps'][0]


def test_steps_recover_allocation_roots_before_result_update(state_view, tmp_path):
    journal = ManualJournal.create(tmp_path, {'mode': 'add'}, request_id='allocate')
    journal.intent('background', 'allocation').bind_publication('background', 88)
    path = tmp_path / 'supervoxel_splits/journal/88/journal.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'version': 1, 'state': 'published', 'operation_id': '88',
                                'allocation_roots': [103, 104]}))
    record = ManualJournal.open(tmp_path, 'allocate').data
    step = state_view.steps(record)[0]
    assert step['durable_status'] == 'published'
    assert step['current_recorded_roots'] == ['103', '104']
    assert 'result' not in record['steps'][0]


def test_steps_detect_record_change_during_lookup(state_view, tmp_path, monkeypatch):
    journal = ManualJournal.create(tmp_path, {'mode': 'erase'}, request_id='concurrent')
    journal.intent('cut', 'split').bind_native('cut', 77).hand_off('cut')
    log = {attributes.OperationLogs.RootID: np.array([103], np.uint64)}
    def concurrently_update(cg, op):
        journal.update(changed=True)
        return log, 'SUCCESS', None
    monkeypatch.setattr(history_module, '_status', concurrently_update)
    monkeypatch.setattr(view_module, '_status', lambda cg, op: (log, 'SUCCESS', None))
    record = ManualJournal.open(tmp_path, 'concurrent').data
    with pytest.raises(RuntimeError, match='changed'):
        state_view.steps(record)
