import sys
from pathlib import Path

import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from supervoxel_manual_planning import boundary_edges, choose_merge, classify, operation_bound, rest_witness_atoms
from supervoxel_paint import PaintError


def test_classification_preserves_only_effective_paint():
    points = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    limits = {'max_painted_atoms': 2, 'max_other_objects': 1}
    add = classify('add', 10, points, [1, 2, 0], {1: 10, 2: 20}, limits)
    assert add['effective_voxels'].tolist() == points[1:]
    assert add['foreign_roots'] == [20]
    assert add['voxels'] == {'target': 1, 'other_objects': 1, 'background': 1, 'ignored': 1}
    erase = classify('erase', 10, points, [1, 2, 0], {1: 10, 2: 20}, limits)
    assert erase['effective_voxels'].tolist() == points[:1]
    assert erase['voxels']['ignored'] == 2


def test_operation_bound_and_foreign_limit_are_enforced():
    with pytest.raises(PaintError, match='max_edit_operations'):
        operation_bound([20], 2, 1, 3)
    with pytest.raises(PaintError, match='other objects'):
        classify('add', 10, [[0, 0, 0], [1, 0, 0]], [2, 3], {2: 20, 3: 30},
                 {'max_painted_atoms': 3, 'max_other_objects': 1})


def test_boundary_retains_internal_and_fake_edges_and_witnesses_both_rests():
    # The nonlocal 2--4 edge stays because both endpoints are rest.
    edges = [(1, 2), (1, 3), (2, 4), (3, 5), (5, 6), (3, 1)]
    assert boundary_edges(edges, {1, 5}) == [(1, 2), (1, 3), (3, 5), (5, 6)]
    assert rest_witness_atoms(edges, {1, 5}) == [2, 3, 6]


class MergeView:
    lo = [0, 0, 0]
    hi = [8, 2, 2]

    def __init__(self):
        self.cells = {(0, 0, 0): 1, (1, 0, 0): 2, (2, 0, 0): 3, (6, 0, 0): 4}
        self.root = {1: 10, 2: 20, 3: 30, 4: 40}

    def atoms_at(self, points):
        return [self.cells.get(tuple(map(int, p)), 0) for p in points]

    def roots(self, atoms):
        return [self.root[int(a)] for a in atoms]

    def iter_root_voxels(self, root, budget):
        for point, atom in self.cells.items():
            if self.root[atom] == root:
                budget[0] -= 1
                yield atom, [point]


def test_merge_contact_chain_then_isolated_blob():
    view = MergeView()
    points = [[1, 0, 0], [2, 0, 0], [6, 0, 0]]
    first = choose_merge({20: [2], 30: [3], 40: [4]}, 10, view, points, [1, 1, 1])
    assert first == (20, 2, 1, [1, 0, 0], [0, 0, 0], True)
    view.root.update({1: 11, 2: 11})
    second = choose_merge({30: [3], 40: [4]}, 11, view, points, [1, 1, 1])
    assert second == (30, 3, 2, [2, 0, 0], [1, 0, 0], True)
    view.root[3] = 11
    last = choose_merge({40: [4]}, 11, view, points, [1, 1, 1])
    assert last == (40, 4, 3, [6, 0, 0], [2, 0, 0], False)


def test_merge_refuses_a_changed_pending_node():
    view = MergeView()
    view.root[2] = 99
    with pytest.raises(PaintError, match='changed root'):
        choose_merge({20: [2]}, 10, view, [[1, 0, 0]], [1, 1, 1])


def test_isolated_merge_keeps_adjacent_large_uint64_ids_distinct():
    view = MergeView()
    large = 2**56
    view.cells = {(0, 0, 0): large + 1, (3, 0, 0): large + 2, (6, 0, 0): large + 3}
    view.root = {large + 1: 10, large + 2: 20, large + 3: 30}
    result = choose_merge({20: [large + 2], 30: [large + 3]}, 10, view,
                          [[3, 0, 0], [6, 0, 0]], [1, 1, 1])
    assert result == (20, large + 2, large + 1, [3, 0, 0], [0, 0, 0], False)


def test_every_rest_component_of_a_connected_graph_has_boundary_witness():
    rng = np.random.default_rng(982)
    for n in range(2, 25):
        for _ in range(12):
            # A random spanning tree makes the original root connected.
            edges = [(i, int(rng.integers(i))) for i in range(1, n)]
            edges += [(i, j) for i in range(n) for j in range(i) if rng.random() < .1]
            claimed = {i for i in range(n) if rng.random() < .5}
            if not claimed or len(claimed) == n:
                continue
            witness = set(rest_witness_atoms(edges, claimed))
            rest = set(range(n)) - claimed
            while rest:
                group = {rest.pop()}
                while True:
                    adjacent = {b for a, b in edges if a in group and b in rest}
                    adjacent |= {a for a, b in edges if b in group and a in rest}
                    if not adjacent:
                        break
                    group.update(adjacent)
                    rest.difference_update(adjacent)
                assert group & witness
