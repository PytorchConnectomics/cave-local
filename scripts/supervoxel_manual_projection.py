"""Read-only projection of exact-mask refinements onto an active graph.

This module has no write path. It uses the same piece and edge rewriting
primitives as the live refiner, and synthetic IDs which must never be sent to
PCG. Callers must supply a consistent snapshot of *active* edges; chunk edge
files also contain inactive edges and cannot directly provide that snapshot.
"""
from collections import defaultdict

import numpy as np

from supervoxel_split import Edge, mask_pieces, neighbour_contacts, piece_contacts, rewrite_edges


def _overlay_context(context, origin_zyx, previous):
    """Apply earlier symbolic atom replacements to a later atom's context."""
    context = context.copy()
    for lo_xyz, pieces, piece_ids in previous:
        lo = np.asarray(lo_xyz, np.int64)[::-1]
        hi = lo + np.asarray(pieces.shape)
        first = np.maximum(origin_zyx, lo)
        last = np.minimum(origin_zyx + np.asarray(context.shape), hi)
        if np.any(last <= first):
            continue
        dst = tuple(slice(int(a), int(b)) for a, b in zip(first - origin_zyx, last - origin_zyx))
        src = tuple(slice(int(a), int(b)) for a, b in zip(first - lo, last - lo))
        selected = pieces[src]
        if not np.any(selected):
            continue
        lookup = np.zeros(len(piece_ids) + 1, np.uint64)
        for label, atom in piece_ids.items():
            lookup[label] = np.uint64(atom)
        values = context[dst]
        mask = selected > 0
        values[mask] = lookup[selected[mask]]
    return context


def project_refinements(edges, snapshots, claims, inside_points, *, grid_xyz=(16, 16, 16), checkpoint=None):
    """Project ordered refinements; return edges and the claimed piece IDs.

    ``snapshots`` maps original atom IDs to `_discover` snapshots taken from
    one stable graph generation; ``claims`` maps them to local ZYX coordinates.
    ``inside_points`` gives XYZ points for every original graph atom incident
    on an active edge. Snapshot order follows the live refiner's sorted atom
    order. Callers separately retain wholly claimed atoms.
    """
    edges = list(edges)
    if any(not isinstance(edge, Edge) or not edge.active for edge in edges):
        raise ValueError("projection requires active Edge values")
    points = {int(atom): np.asarray(point, np.int64) for atom, point in inside_points.items()}
    used = set(points) | {int(atom) for edge in edges for atom in (edge.a, edge.b)}
    # Context includes neighbours in other roots which are not part of the
    # active graph but must not alias a synthetic piece ID.
    for snapshot in snapshots.values():
        used.update(map(int, np.unique(snapshot['context'])))
    next_id = 2**64 - 1
    previous, claimed = [], {}
    for atom in sorted(map(int, claims)):
        if checkpoint:
            checkpoint()
        if atom not in snapshots:
            raise ValueError("missing projected atom snapshot")
        snapshot = snapshots[atom]
        lo = np.asarray(snapshot['lo'], np.int64)
        mask = np.asarray(snapshot['voxels']) == atom
        pieces, count, labels = mask_pieces(mask, claims[atom])
        if count <= 1:
            claimed[atom] = [atom]
            continue
        piece_ids = {}
        for label in range(1, count + 1):
            while next_id in used:
                next_id -= 1
            if next_id <= 0:
                raise ValueError("no synthetic IDs available")
            piece_ids[label] = next_id
            used.add(next_id)
            next_id -= 1
        context = _overlay_context(np.asarray(snapshot['context']), (lo - 1)[::-1], previous)
        contacts = neighbour_contacts(pieces, context)
        centroids = {label: np.argwhere(pieces == label).mean(axis=0) for label in piece_ids}
        neighbours = {b if a == atom else a for edge in edges
                      for a, b in ((edge.a, edge.b),) if atom in (a, b)}
        if neighbours - points.keys():
            raise ValueError("missing projected neighbour inside point")
        neighbour_points = {neighbour: (points[neighbour] - lo)[::-1] for neighbour in neighbours}
        edges, _ = rewrite_edges(atom, edges, piece_ids, contacts, centroids, neighbour_points,
                                 internal_contacts=piece_contacts(pieces),
                                 ref_area=float(min(grid_xyz) ** 2))
        for label, new_id in piece_ids.items():
            xyz = np.argwhere(pieces == label)[:, ::-1] + lo
            points[new_id] = xyz[len(xyz) // 2]
        previous.append((lo, pieces, piece_ids))
        claimed[atom] = [piece_ids[label] for label in labels]
        if checkpoint:
            checkpoint()
    return edges, claimed


def claimed_components(edges, claimed, *, checkpoint=None):
    """Count graph components of claimed atoms after all claim/rest edges go."""
    claimed = set(map(int, claimed))
    adjacent = defaultdict(set)
    for edge in edges:
        if edge.a in claimed and edge.b in claimed:
            adjacent[edge.a].add(edge.b)
            adjacent[edge.b].add(edge.a)
    remaining, result = set(claimed), []
    while remaining:
        if checkpoint:
            checkpoint()
        node = min(remaining)
        remaining.remove(node)
        stack, component = [node], []
        while stack:
            current = stack.pop()
            component.append(current)
            if checkpoint and len(component) % 256 == 0:
                checkpoint()
            for neighbour in adjacent[current] & remaining:
                remaining.remove(neighbour)
                stack.append(neighbour)
        result.append(sorted(component))
    return result


def projected_steps(mode, target, root_leaves, root_claims, edges, snapshots, claims,
                    inside_points, background_count, *, grid_xyz=(16, 16, 16), checkpoint=None):
    """Return the planned publication and native step identities.

    Root maps and edge values must come from a stable prepublication graph
    snapshot. Native merges are numbered slots because their execution order
    depends on live contact selection, but their count follows the projected
    connected components. Synthetic atom IDs are never returned.
    """
    if mode not in ('add', 'erase') or int(background_count) < 0:
        raise ValueError("invalid projected manual edit")
    root_leaves = {int(root): set(map(int, atoms)) for root, atoms in root_leaves.items()}
    root_claims = {int(root): set(map(int, atoms)) for root, atoms in root_claims.items()}
    if not set(root_claims) <= set(root_leaves):
        raise ValueError("claimed root has no leaf snapshot")
    for root, atoms in root_claims.items():
        if not atoms or not atoms <= root_leaves[root]:
            raise ValueError("claimed atoms differ from the root snapshot")
    edges, projected = project_refinements(edges, snapshots, claims, inside_points,
                                            grid_xyz=grid_xyz, checkpoint=checkpoint)
    steps = [(f'refine-{atom}', 'refinement') for atom in sorted(map(int, claims))]
    if background_count:
        if mode != 'add':
            raise ValueError("erase cannot allocate background")
        steps.append(('allocation', 'allocation'))
    if mode == 'erase':
        if int(target) not in root_claims or set(root_claims) != {int(target)}:
            raise ValueError("erase must claim its target only")
        steps.append(('split-target', 'split'))
        return steps
    merge_count = int(background_count)
    for root in sorted(root_claims):
        if root == int(target):
            raise ValueError("add must exclude target atoms")
        original = root_claims[root]
        partial = original & set(map(int, claims))
        if partial or original != root_leaves[root]:
            steps.append((f'split-{root}', 'split'))
        projected_claim = set()
        for atom in original:
            projected_claim.update(projected.get(atom, [atom]))
        merge_count += len(claimed_components(edges, projected_claim, checkpoint=checkpoint))
    steps.extend((f'merge-{index}', 'merge') for index in range(merge_count))
    return steps


def plan_manual_steps(cg, mode, target, classified, view, spec, *, data_dir='/data', deadline=None):
    """Build an exact prospective step list from a stable graph snapshot.

    Native edits may continue concurrently. Before returning, all roots and
    level-2 rows read by discovery must still match their original identities.
    A later change is handled by the ordinary per-operation preconditions.
    """
    from supervoxel_history import snapshot_read, load_atom_tables
    from supervoxel_paint_service import active_manual_edges
    from supervoxel_refine import _discover, validate_preconditions
    from supervoxel_split import background_components
    from supervoxel_paint import check_deadline
    def read():
        check_deadline(deadline)
        points = np.asarray(classified['effective_voxels'], np.int64)
        atoms = np.asarray(classified['effective_atoms'], np.uint64)
        roots = np.asarray(classified['effective_roots'], np.uint64)
        if load_atom_tables(data_dir).generation != view.tables.generation:
            raise ValueError("atom generation changed before manual planning")
        if not np.array_equal(np.asarray(view.atoms_at(points), np.uint64), atoms):
            raise ValueError("painted atoms changed before manual planning")
        partial = sorted(map(int, classified['partial_atoms']))
        root_claims = defaultdict(set)
        atom_roots = {}
        for atom, root in zip(map(int, atoms), map(int, roots)):
            if atom:
                root_claims[root].add(atom)
                if atom in atom_roots and atom_roots[atom] != root:
                    raise ValueError("painted atom has inconsistent recorded roots")
                atom_roots[atom] = root
        if atom_roots:
            ids = np.asarray(sorted(atom_roots), np.uint64)
            actual_roots = cg.get_roots(ids)
            if list(map(int, actual_roots)) != [atom_roots[int(atom)] for atom in ids]:
                raise ValueError("painted roots changed before manual planning")
        wanted_roots = sorted(root_claims)
        root_leaves, edge_pairs, snapshots = {}, set(), {}
        for root in wanted_roots:
            check_deadline(deadline)
            root_leaves[root] = set(map(int, view.leaves(root)))
            edge_pairs.update(map(tuple, active_manual_edges(cg, root)))
        for atom in partial:
            check_deadline(deadline)
            snapshots[atom] = _discover(cg, atom, data_dir, view.tables)
        for atom, snapshot in snapshots.items():
            if snapshot['root'] != atom_roots[atom]:
                raise ValueError("painted atom changed root while planning")
        weights = {}
        for snapshot in snapshots.values():
            for edge in snapshot['edges']:
                pair = (edge.a, edge.b)
                if pair in weights and weights[pair].affinity != edge.affinity:
                    raise ValueError("conflicting active edge affinities during projection")
                weights[pair] = edge
        edges = []
        for pair in sorted(edge_pairs):
            if pair not in weights and set(pair) & set(partial):
                raise ValueError("active refinement edge missing from its discovery snapshot")
            edges.append(weights.get(pair, Edge(pair[0], pair[1], float(np.finfo(np.float32).tiny))))
        involved = {atom for pair in edge_pairs for atom in pair} | set(atom_roots)
        inside = {}
        for atom in involved:
            check_deadline(deadline)
            pos = int(np.searchsorted(view.tables.ids, np.uint64(atom)))
            if pos >= len(view.tables.ids) or int(view.tables.ids[pos]) != atom:
                raise ValueError("active graph atom absent from the atom table")
            inside[atom] = list(map(int, view.tables.index[pos, 2:5]))
        claims = {}
        for atom, snapshot in snapshots.items():
            lo = np.asarray(snapshot['lo'], np.int64)
            claims[atom] = ((points[atoms == atom] - lo)[:, ::-1]).tolist()
        background = points[atoms == 0]
        background_count = len(background_components(background, spec['graph_chunk_xyz'])) if len(background) else 0
        steps = projected_steps(mode, target, root_leaves, root_claims, edges, snapshots, claims,
                                inside, background_count,
                                grid_xyz=spec['supervoxel_split']['grid_xyz'],
                                checkpoint=lambda: check_deadline(deadline))
        for snapshot in snapshots.values():
            validate_preconditions(cg, snapshot)
        view.ensure_current(sorted(set(wanted_roots) | {int(target)}))
        check_deadline(deadline)
        return steps
    return snapshot_read(read, data_dir=data_dir)


def check_expected_merges(journal, count):
    """Refuse before merging if the observed graph disagrees with the plan."""
    from supervoxel_paint import PaintError
    if not journal.data.get('planned_steps_sealed'):
        raise PaintError('object_changed', 'Manual edit has no sealed operation plan.')
    steps = journal.data['steps']
    pending_other = [step for step in steps
                     if step['kind'] != 'merge' and step.get('status') != 'complete']
    pending_merges = [step for step in steps
                      if step['kind'] == 'merge' and step.get('status') == 'planned']
    if pending_other or len(pending_merges) != int(count):
        raise PaintError('object_changed', 'Observed topology differs from the recorded manual operation plan.')


def check_plan_complete(journal):
    """Prevent a successful result when any sealed planned step was skipped."""
    from supervoxel_paint import PaintError
    if (not journal.data.get('planned_steps_sealed')
            or any(step.get('status') != 'complete' for step in journal.data['steps'])):
        raise PaintError('object_changed', 'Manual operation plan did not complete as recorded.')
