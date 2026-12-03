"""Pure planning primitives for one-colour manual paint requests."""
import numpy as np
from scipy.spatial import cKDTree

from supervoxel_paint import PaintError


def classify(mode, target, voxels, atoms, root_by_atom, limits):
    """Classify rasterised XYZ voxels against a snapshot of atomic/root IDs."""
    voxels = np.asarray(voxels, np.int64).reshape(-1, 3)
    atoms = np.asarray(atoms, np.uint64).reshape(-1)
    if len(voxels) != len(atoms):
        raise ValueError('voxel and atom counts differ')
    if mode not in ('add', 'erase'):
        raise ValueError('unknown manual paint mode')
    unique = {int(a) for a in atoms if a}
    if len(unique) > limits['max_painted_atoms']:
        raise PaintError('limit', 'Paint touches too many supervoxels.')
    if unique - set(map(int, root_by_atom)):
        raise ValueError('missing atomic root')
    roots = np.asarray([root_by_atom[int(a)] if a else 0 for a in atoms], dtype=np.uint64)
    in_target = roots == int(target)
    background = atoms == 0
    other = ~(background | in_target)
    foreign = set(map(int, roots[other]))
    if mode == 'add' and len(foreign) > limits['max_other_objects']:
        raise PaintError('limit', 'Paint touches too many other objects.')
    keep = ~in_target if mode == 'add' else in_target
    if not np.any(keep):
        raise PaintError('empty_label', 'Paint has no effect on this object.')
    counts = {'target': int(in_target.sum()), 'other_objects': int(other.sum()),
              'background': int(background.sum()),
              'ignored': int((~keep).sum())}
    return {'effective_voxels': voxels[keep], 'effective_atoms': atoms[keep],
            'effective_roots': roots[keep], 'foreign_roots': sorted(foreign) if mode == 'add' else [],
            'voxels': counts}


def boundary_edges(edges, claimed):
    """Select the complete undirected claimed-to-rest boundary, including fake edges."""
    claimed = set(map(int, claimed))
    return sorted({tuple(sorted((int(a), int(b)))) for a, b in edges
                   if (int(a) in claimed) != (int(b) in claimed)})


def rest_witness_atoms(edges, claimed):
    """Return every rest-side boundary endpoint before a native split."""
    claimed = set(map(int, claimed))
    return sorted({b if a in claimed else a for a, b in boundary_edges(edges, claimed)})


def operation_bound(foreign_roots, claimed_piece_count, background_components, limit):
    """Check the conservative number of native splits and individual merges."""
    count = len(set(foreign_roots)) + int(claimed_piece_count) + int(background_components)
    if count > int(limit):
        raise PaintError('limit', 'Manual edit exceeds max_edit_operations.')
    return count


def choose_merge(nodes, target_root, view, effective_voxels, resolution_nm_xyz, *,
                 max_contact_voxels=2000000):
    """Choose one bound node and a physical or nearest-voxel edge to target.

    ``nodes`` maps expected root IDs to claimed atomic IDs. The painted voxel
    evidence supplies all voxels of those fully claimed atoms. ``view`` offers
    chunk-bounded atomic reads and an iterator over target voxels.
    """
    nodes = {int(root): set(map(int, atoms)) for root, atoms in nodes.items()}
    if not nodes or any(not atoms for atoms in nodes.values()):
        raise ValueError('A merge plan needs nonempty bound nodes')
    all_atoms = sorted(set().union(*nodes.values()))
    if sum(map(len, nodes.values())) != len(all_atoms):
        raise ValueError('A claimed atom cannot occur in two nodes')
    roots = dict(zip(all_atoms, map(int, view.roots(all_atoms))))
    if any(roots[a] != root for root, atoms in nodes.items() for a in atoms):
        raise PaintError('object_changed', 'A pending painted piece changed root.')
    points = np.asarray(effective_voxels, dtype=np.int64).reshape(-1, 3)
    atom_values = np.asarray(view.atoms_at(points), dtype=np.uint64)
    wanted = set(all_atoms)
    indices = [i for i, atom in enumerate(atom_values) if int(atom) in wanted]
    selected = points[indices]
    selected_atoms = atom_values[indices]
    if set(map(int, selected_atoms)) != wanted:
        raise PaintError('object_changed', 'A pending painted supervoxel has changed.')
    atom_node = {atom: root for root, atoms in nodes.items() for atom in atoms}
    offsets = np.asarray([[1, 0, 0], [-1, 0, 0], [0, 1, 0],
                          [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64)
    adjacent = (selected[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    parents = np.repeat(np.arange(len(selected)), len(offsets))
    inside = np.all((adjacent >= view.lo) & (adjacent < view.hi), axis=1)
    adjacent, parents = adjacent[inside], parents[inside]
    if len(adjacent) > max_contact_voxels:
        raise PaintError('limit', 'Manual contact reads exceed max_contact_voxels.')
    neighbours = np.asarray(view.atoms_at(adjacent), np.uint64)
    neighbour_ids = sorted({int(a) for a in neighbours if a})
    neighbour_roots = dict(zip(neighbour_ids, map(int, view.roots(neighbour_ids))))
    contacts = []
    for point, atom, source_index in zip(adjacent, neighbours, parents):
        atom = int(atom)
        if atom and neighbour_roots[atom] == int(target_root):
            node_atom = int(selected_atoms[source_index])
            contacts.append((atom_node[node_atom], node_atom, atom,
                             tuple(map(int, selected[source_index])), tuple(map(int, point))))
    if contacts:
        node_root, node_atom, target_atom, node_point, target_point = min(contacts)
        return node_root, node_atom, target_atom, list(node_point), list(target_point), True

    resolution = np.asarray(resolution_nm_xyz, float)
    if resolution.shape != (3,) or not np.all(np.isfinite(resolution)) or np.any(resolution <= 0):
        raise ValueError('resolution must be positive finite XYZ')
    trees = {}
    for root, atoms in nodes.items():
        mask = np.isin(selected_atoms, np.asarray(sorted(atoms), dtype=np.uint64))
        node_points = selected[mask]
        node_atoms = selected_atoms[mask]
        trees[root] = (node_points, node_atoms, cKDTree(node_points * resolution))
    budget = [max_contact_voxels - len(adjacent)]
    best = None
    for target_atom, target_points in view.iter_root_voxels(int(target_root), budget):
        target_points = np.asarray(target_points, np.int64).reshape(-1, 3)
        if not len(target_points):
            continue
        for root, (node_points, node_atoms, tree) in trees.items():
            distance, nearest = tree.query(target_points * resolution)
            for index in np.flatnonzero(distance == distance.min()):
                source = int(nearest[index])
                candidate = (float(distance[index]), root, tuple(map(int, node_points[source])),
                             tuple(map(int, target_points[index])), int(node_atoms[source]), int(target_atom))
                if best is None or candidate < best:
                    best = candidate
    if best is None:
        raise PaintError('object_changed', 'The target has no current voxels.')
    _, root, node_point, target_point, node_atom, target_atom = best
    return root, node_atom, target_atom, list(node_point), list(target_point), False
