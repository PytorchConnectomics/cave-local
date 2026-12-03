"""Exact-mask graph projection uses the same edge geometry as refinement."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from supervoxel_split import Edge
from supervoxel_manual_projection import (claimed_components, project_refinements, projected_steps,
                                          plan_manual_steps, check_expected_merges, check_plan_complete)
from supervoxel_paint import PaintError


def snapshots(volume, boxes):
    result = {}
    for atom, (lo, hi) in boxes.items():
        lo, hi = np.asarray(lo), np.asarray(hi)
        volume_slices = tuple(slice(int(a), int(b)) for a, b in zip(lo[::-1], hi[::-1]))
        voxels = volume[volume_slices]
        context = np.zeros(tuple(np.asarray(voxels.shape) + 2), np.uint64)
        for z in range(context.shape[0]):
            for y in range(context.shape[1]):
                for x in range(context.shape[2]):
                    pos = (lo - 1) + [x, y, z]
                    if np.all(pos >= 0) and np.all(pos < np.asarray(volume.shape[::-1])):
                        context[z, y, x] = volume[tuple(pos[::-1])]
        result[atom] = {'lo': lo, 'voxels': voxels, 'context': context}
    return result


def test_projection_rewrites_both_refined_endpoints_and_counts_claim_components():
    volume = np.asarray([[[101, 101, 101, 102, 102, 102]]], np.uint64)
    boxes = {101: ([0, 0, 0], [3, 1, 1]), 102: ([3, 0, 0], [6, 1, 1])}
    projected, claim = project_refinements([Edge(101, 102, .5)], snapshots(volume, boxes),
        {101: [[0, 0, 2]], 102: [[0, 0, 0]]}, {101: [0, 0, 0], 102: [3, 0, 0]})
    selected = claim[101] + claim[102]
    assert len(claimed_components(projected, selected)) == 1
    assert all(101 not in (edge.a, edge.b) and 102 not in (edge.a, edge.b) for edge in projected)


def test_projection_retains_nonlocal_edge_and_keeps_isolated_claims_distinct():
    volume = np.zeros((1, 1, 12), np.uint64)
    volume[0, 0, :3] = 101
    volume[0, 0, 9:] = 102
    boxes = {101: ([0, 0, 0], [3, 1, 1]), 102: ([9, 0, 0], [12, 1, 1])}
    projected, claim = project_refinements([Edge(101, 102, .5)], snapshots(volume, boxes),
        {101: [[0, 0, 0]], 102: [[0, 0, 2]]}, {101: [0, 0, 0], 102: [11, 0, 0]})
    selected = claim[101] + claim[102]
    assert len(claimed_components(projected, selected)) == 2
    assert len(projected) == 3  # two internal edges and the rewritten nonlocal edge


def test_projected_steps_count_foreign_split_and_one_merge_for_connected_claims():
    volume = np.asarray([[[101, 101, 101, 102, 102, 102]]], np.uint64)
    boxes = {101: ([0, 0, 0], [3, 1, 1]), 102: ([3, 0, 0], [6, 1, 1])}
    steps = projected_steps('add', 500, {600: {101, 102}}, {600: {101, 102}},
        [Edge(101, 102, .5)], snapshots(volume, boxes),
        {101: [[0, 0, 2]], 102: [[0, 0, 0]]}, {101: [0, 0, 0], 102: [3, 0, 0]}, 2)
    assert steps == [('refine-101', 'refinement'), ('refine-102', 'refinement'),
                     ('allocation', 'allocation'), ('split-600', 'split'),
                     ('merge-0', 'merge'), ('merge-1', 'merge'), ('merge-2', 'merge')]


def test_projected_steps_skip_whole_foreign_split_and_count_disconnected_claims():
    assert projected_steps('add', 500, {600: {101, 102}}, {600: {101, 102}},
        [Edge(101, 102, .5)], {}, {}, {101: [0, 0, 0], 102: [1, 0, 0]}, 0) == [('merge-0', 'merge')]
    steps = projected_steps('add', 500, {600: {101, 102, 103}}, {600: {101, 103}},
        [Edge(101, 102, .5), Edge(102, 103, .5)], {}, {},
        {101: [0, 0, 0], 102: [1, 0, 0], 103: [2, 0, 0]}, 0)
    assert steps == [('split-600', 'split'), ('merge-0', 'merge'), ('merge-1', 'merge')]


def test_graph_snapshot_planner_checks_roots_and_discovers_active_edge_weights(monkeypatch):
    import supervoxel_history as history
    import supervoxel_refine as refine
    import supervoxel_paint_service as paint_service
    volume = np.asarray([[[101, 101, 101, 102, 102, 102]]], np.uint64)
    boxes = {101: ([0, 0, 0], [3, 1, 1]), 102: ([3, 0, 0], [6, 1, 1])}
    discovered = snapshots(volume, boxes)
    for atom, snapshot in discovered.items():
        snapshot.update(root=600, edges=[Edge(101, 102, .5)])
    tables = SimpleNamespace(ids=np.asarray([101, 102], np.uint64), generation='g',
                             index=np.asarray([[101, 1, 0, 0, 0], [102, 1, 3, 0, 0]], np.uint64))
    checked = []
    view = SimpleNamespace(tables=tables, atoms_at=lambda points: np.asarray([101, 102], np.uint64),
                           leaves=lambda root: [101, 102], ensure_current=lambda roots: checked.append(roots))
    cg = SimpleNamespace(get_roots=lambda ids: np.asarray([600] * len(ids), np.uint64))
    classified = {'effective_voxels': np.asarray([[2, 0, 0], [3, 0, 0]]),
                  'effective_atoms': np.asarray([101, 102], np.uint64),
                  'effective_roots': np.asarray([600, 600], np.uint64),
                  'partial_atoms': [101, 102]}
    monkeypatch.setattr(history, 'snapshot_read', lambda fn, **kwargs: fn())
    monkeypatch.setattr(history, 'load_atom_tables', lambda path: tables)
    monkeypatch.setattr(refine, '_discover', lambda cg, atom, path, tables: discovered[atom])
    monkeypatch.setattr(refine, 'validate_preconditions', lambda cg, snapshot: checked.append(snapshot['root']))
    monkeypatch.setattr(paint_service, 'active_manual_edges', lambda cg, root: [(101, 102)])
    spec = {'graph_chunk_xyz': [16, 16, 16], 'supervoxel_split': {'grid_xyz': [16, 16, 16]}}
    steps = plan_manual_steps(cg, 'add', 500, classified, view, spec)
    assert steps == [('refine-101', 'refinement'), ('refine-102', 'refinement'),
                     ('split-600', 'split'), ('merge-0', 'merge')]
    assert checked == [600, 600, [500, 600]]


def test_topology_mismatch_refuses_before_any_merge_or_success():
    journal = SimpleNamespace(data={'planned_steps_sealed': True, 'steps': [
        {'kind': 'split', 'status': 'complete'},
        {'kind': 'merge', 'status': 'planned'}, {'kind': 'merge', 'status': 'planned'}]})
    check_expected_merges(journal, 2)
    with pytest.raises(PaintError, match='topology'):
        check_expected_merges(journal, 1)
    with pytest.raises(PaintError, match='did not complete'):
        check_plan_complete(journal)
    journal.data['steps'][1]['status'] = journal.data['steps'][2]['status'] = 'complete'
    check_plan_complete(journal)


def test_projected_planning_checks_deadline_during_component_traversal():
    def expired():
        raise PaintError('deadline', 'projection deadline')
    with pytest.raises(PaintError, match='projection deadline'):
        projected_steps('add', 500, {600: {101}}, {600: {101}}, [], {}, {},
                        {101: [0, 0, 0]}, 0, checkpoint=expired)
