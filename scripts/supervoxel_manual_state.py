"""Witness-based reconciliation helpers for manual paint records.

The view is a read-only adapter over the atomic volume, graph and durable
journals. Keeping the calculation here makes the success and retry paths use
the same role rules.
"""
from collections import Counter
import base64
import zlib

import numpy as np
from scipy.spatial import cKDTree


def pack_voxels(points):
    """Store bounded XYZ voxel evidence compactly in a JSON record."""
    points = np.asarray(points, dtype='<i8').reshape(-1, 3)
    return {'count': len(points), 'zlib_base64': base64.b64encode(zlib.compress(points.tobytes())).decode('ascii')}


def unpack_voxels(value, *, maximum=200000):
    """Decode voxel evidence, rejecting oversized or malformed records."""
    if not isinstance(value, dict):
        points = np.asarray(value, dtype=np.int64).reshape(-1, 3)
        if len(points) > maximum:
            raise ValueError('Paint record exceeds voxel limit')
        return points
    count = value.get('count')
    if type(count) is not int or not 0 <= count <= maximum:
        raise ValueError('Paint record exceeds voxel limit')
    raw = base64.b64decode(value['zlib_base64'], validate=True)
    decoder = zlib.decompressobj()
    data = decoder.decompress(raw, count * 24 + 1)
    if len(data) != count * 24 or not decoder.eof or decoder.unused_data:
        raise ValueError('Invalid compressed paint evidence')
    return np.frombuffer(data, dtype='<i8').reshape(-1, 3).copy()


def edit_state(record, view):
    """Resolve roles from durable witnesses and current graph/volume data.

    ``view`` supplies atoms_at(points), roots(atoms), atom_size(atom),
    leaves(root), successors(root), and steps(record). Coordinates are voxel
    XYZ. Successors are current roots, including the root itself if current.
    """
    points = unpack_voxels(record['effective_voxels'], maximum=record.get('max_paint_voxels', 200000))
    resolution = np.asarray(record['resolution_nm_xyz'], dtype=float)
    target = np.asarray(record['target_witnesses'], dtype=np.int64).reshape(-1, 3)
    foreign = np.asarray(record.get('foreign_witnesses', []), dtype=np.int64).reshape(-1, 3)
    if not len(target):
        raise ValueError('Manual paint record has no target witness')

    painted_atoms = np.asarray(view.atoms_at(points), dtype=np.uint64)
    if len(painted_atoms) != len(points):
        raise ValueError('Atomic lookup returned the wrong number of voxels')
    counts = Counter(map(int, painted_atoms))
    fully_painted = {atom for atom, count in counts.items() if atom and view.atom_size(atom) == count}
    pending = sum(count for atom, count in counts.items() if atom not in fully_painted)

    def roots_for(atoms):
        atoms = sorted(set(int(atom) for atom in atoms if atom))
        values = list(map(int, view.roots(atoms))) if atoms else []
        if len(values) != len(atoms):
            raise ValueError('Graph lookup returned the wrong number of roots')
        return dict(zip(atoms, values))

    witnesses = np.concatenate([target, foreign])
    witness_atoms = np.asarray(view.atoms_at(witnesses), dtype=np.uint64)
    if len(witness_atoms) != len(witnesses) or np.any(witness_atoms == 0):
        raise ValueError('A recorded witness does not resolve to an atom')
    atom_roots = roots_for(set(map(int, witness_atoms)) | fully_painted)
    target_roots = [atom_roots[int(atom)] for atom in witness_atoms[:len(target)]]
    remainder = set(target_roots)
    foreign_roots = {atom_roots[int(atom)] for atom in witness_atoms[len(target):]} - remainder
    painted_roots = {atom_roots[atom] for atom in fully_painted}

    reference = record.get('anchor_nm')
    positions_nm = (target.astype(float) + .5) * resolution
    if reference is not None:
        anchor = np.asarray(reference, dtype=float)
        positions_nm[np.all(target == np.floor(anchor / resolution).astype(np.int64), axis=1)] = anchor
    if reference is None:
        if not len(points):
            raise ValueError('Manual paint record has no effective voxels')
        distances = cKDTree((points.astype(float) + .5) * resolution).query(positions_nm)[0]
    else:
        distances = np.linalg.norm(positions_nm - np.asarray(reference, float), axis=1)
    by_root = {}
    for root, position, distance in zip(target_roots, positions_nm, distances):
        candidate = (float(distance), tuple(map(float, position)))
        if root not in by_root or candidate < by_root[root]:
            by_root[root] = candidate
    entries = [{'root_id': str(root), 'point_nm': list(value[1])}
               for root, value in by_root.items()]
    if reference is None:
        entries.sort(key=lambda entry: int(entry['root_id']))
    else:
        entries.sort(key=lambda entry: (by_root[int(entry['root_id'])][0], int(entry['root_id'])))

    steps = view.steps(record)
    applied = [str(step['operation_id']) for step in steps
               if step['kind'] in ('split', 'merge') and step.get('durable_status') == 'applied']
    ambiguous = [str(step['operation_id']) for step in steps
                 if step['kind'] in ('split', 'merge') and step.get('durable_status') == 'ambiguous']
    refinement = [str(step['operation_id']) for step in steps
                  if step['kind'] == 'refinement' and step.get('operation_id')]
    allocations = [str(step['operation_id']) for step in steps
                   if step['kind'] == 'allocation' and step.get('operation_id')]
    recorded_roots = {int(root) for root in record.get('roots', [])}
    for step in steps:
        recorded_roots.update(map(int, step.get('current_recorded_roots', [])))
    replaced, successors = {}, set()
    for root in sorted(recorded_roots):
        current = set(map(int, view.successors(root)))
        successors.update(current)
        if current != {root}:
            replaced[str(root)] = list(map(str, sorted(current)))
    witnessed = remainder | foreign_roots
    others = set()
    for root in successors - witnessed:
        leaves = set(map(int, view.leaves(root)))
        if not leaves or not leaves.issubset(fully_painted):
            others.add(root)
    # Native edits do not advance the volume-publication epoch. Verify the
    # roots from this read are still current together before returning roles.
    # A caller can retry a failed state read rather than emitting stale roles.
    if hasattr(view, 'ensure_current'):
        view.ensure_current(sorted(successors | witnessed | painted_roots))
    root_values = lambda values: list(map(str, sorted(values)))
    return {'record': str(record['request_id']), 'mode': record['mode'],
            'refinement_operation_ids': refinement,
            'allocation_operation_id': allocations[0] if allocations else None,
            'applied_operation_ids': applied, 'ambiguous_operation_ids': ambiguous,
            'steps': steps, 'failed_step': record.get('failed_step'),
            # A sealed projected plan includes future, unstarted steps. Older
            # records without that plan cannot supply an exact remaining count.
            'remaining_steps': (None if record.get('failed_step') == 'plan-mismatch' else
                                sum(step.get('durable_status') not in ('verified', 'done', 'applied')
                                    for step in steps) if record.get('planned_steps_sealed')
                                else 0 if record.get('state') == 'completed' else None),
            'pending_voxels': pending,
            'roots': {'replaced': replaced, 'remainder_root_ids': root_values(remainder),
                      'painted_root_ids': root_values(painted_roots),
                      'foreign_remainder_root_ids': root_values(foreign_roots),
                      'other_successor_root_ids': root_values(others)},
            'remainders': entries}


def success_roles(state):
    """Use exactly the state roles when producing an HTTP success response."""
    roots = state['roots']
    remainder = roots['remainder_root_ids']
    return {'roots': roots, 'remainders': state['remainders'],
            'remainder_root_ids': (remainder if state['mode'] == 'erase'
                                   else roots['foreign_remainder_root_ids']),
            'fragment_root_ids': roots['painted_root_ids'] if state['mode'] == 'erase' else [],
            'target_root_id': remainder[0] if len(remainder) == 1 else None}
