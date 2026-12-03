"""Regression for refinement followed by native cuts across a chunk face.

Run in the pinned PCG container of a fresh, assigned cave-pkg-* paint
fixture. It changes that disposable graph; refinement persists after undo.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from pychunkedgraph.graph.chunkedgraph import ChunkedGraph

sys.path.insert(0, '/workspace/scripts')
from supervoxel_history import install_history, load_atom_tables
from supervoxel_refine import install_fence, refine


def main():
    spec = json.loads(Path('/workspace/deployment.json').read_text())
    if not spec.get('test_fixture') or not spec['project_name'].startswith('cave-pkg-'):
        raise RuntimeError('Requires an assigned disposable cave-pkg-* fixture')
    if load_atom_tables().retired:
        raise RuntimeError('Requires a fresh fixture without prior refinements')
    install_fence()
    install_history()
    cg = ChunkedGraph(graph_id=spec['graph_id'])
    original = 72128031568691201
    upper = 72128031635800065
    result = refine(cg, [{'atom': original}], grid_xyz=(4, 4, 4), reason='same_supervoxel')
    assert len(result.new_ids[original]) == 32

    def pairs(values):
        return {tuple(sorted(map(int, pair))) for pair in np.asarray(values, np.uint64).reshape(-1, 2)}

    def active_edges(root):
        leaves = np.asarray(cg.get_subgraph_leaves(np.uint64(root)), np.uint64)
        parents = cg.get_parents(leaves)
        by_atom = dict(zip(map(int, leaves), map(int, parents)))
        stored = pairs(cg.get_subgraph_edges(np.uint64(root)))
        active = {e for e in stored if e[0] in by_atom and e[1] in by_atom
                  and by_atom[e[0]] == by_atom[e[1]]}
        for layers in cg.get_atomic_cross_edges(np.unique(parents)).values():
            for values in layers.values():
                active.update(e for e in pairs(values) if e[0] in by_atom and e[1] in by_atom)
        return sorted(active)

    def isolate(atom):
        root = int(cg.get_root(np.uint64(atom)))
        boundary = [e for e in active_edges(root) if atom in e]
        assert boundary
        operation = cg.remove_edges('native-cross-edge-regression',
                                    atomic_edges=[tuple(map(np.uint64, e)) for e in boundary], mincut=False)
        time.sleep(.25)
        return operation

    first = result.new_ids[original][5]
    assert first == 72128031568691207
    root = cg.get_root(np.uint64(first))
    atoms = np.asarray(cg.get_subgraph_leaves(root), np.uint64)
    assert upper in atoms and first in atoms

    def partition():
        roots = cg.get_roots(atoms)
        # Canonical membership independent of the newly allocated root IDs.
        _, indexes = np.unique(roots, return_inverse=True)
        return indexes[:, None] == indexes[None, :]

    def check_current():
        for root_id in np.unique(cg.get_roots(atoms)):
            leaves = np.asarray(cg.get_subgraph_leaves(root_id), np.uint64)
            assert np.all(cg.get_roots(leaves) == root_id)

    before = partition()
    cut1 = isolate(first)
    after1 = partition()
    assert not np.array_equal(before, after1)
    assert cg.get_root(np.uint64(first)) != cg.get_root(np.uint64(upper))
    cut2 = isolate(upper)  # Previously raised on stale cross-edge owners.
    after2 = partition()
    assert not np.array_equal(after1, after2)
    check_current()

    user = 'native-cross-edge-regression'
    undo2 = cg.undo_operation(user, np.uint64(cut2.operation_id))
    time.sleep(.25)
    assert np.array_equal(partition(), after1)
    redo2 = cg.redo_operation(user, np.uint64(cut2.operation_id))
    time.sleep(.25)
    assert np.array_equal(partition(), after2)
    cg.undo_operation(user, np.uint64(redo2.operation_id))
    time.sleep(.25)
    undo1 = cg.undo_operation(user, np.uint64(cut1.operation_id))
    time.sleep(.25)
    assert np.array_equal(partition(), before)
    redo1 = cg.redo_operation(user, np.uint64(cut1.operation_id))
    time.sleep(.25)
    assert np.array_equal(partition(), after1)
    redo2_again = cg.redo_operation(user, np.uint64(cut2.operation_id))
    time.sleep(.25)
    assert np.array_equal(partition(), after2)
    cg.undo_operation(user, np.uint64(redo2_again.operation_id))
    time.sleep(.25)
    cg.undo_operation(user, np.uint64(redo1.operation_id))
    time.sleep(.25)
    assert np.array_equal(partition(), before)
    check_current()
    output = {'refinement_operation_ids': list(map(str, result.operation_ids)),
              'cut_operation_ids': [str(int(cut1.operation_id)), str(int(cut2.operation_id))],
              'undo_operation_ids': [str(int(undo2.operation_id)), str(int(undo1.operation_id))],
              'redo_operation_ids': [str(int(redo1.operation_id)), str(int(redo2_again.operation_id))],
              'first_atom': str(first), 'second_atom': str(upper), 'checked_atoms': len(atoms)}
    print('SVSPLIT_RESULT=' + json.dumps(output, sort_keys=True))


if __name__ == '__main__':
    main()
