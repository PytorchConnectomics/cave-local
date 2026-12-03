"""Building blocks for manual paint native operations.

The HTTP route must remain disabled until allocation and the full request
orchestrator are implemented and verified together.
"""
import numpy as np
import time

from supervoxel_manual_planning import (boundary_edges, rest_witness_atoms, classify,
                                       operation_bound)
from supervoxel_manual_state import pack_voxels, unpack_voxels
from supervoxel_paint import PaintError
from supervoxel_paint_service import active_manual_edges, manual_native_operation, validate_manual_split


def _settle_native(deadline):
    # History translates undo at the operation timestamp minus 100 ms. A later
    # operation must not precede visibility of its predecessor at that time.
    ready = time.monotonic() + 0.101
    if deadline is not None and ready > deadline:
        raise PaintError('deadline', 'Manual edit deadline expired while settling the native operation.')
    while time.monotonic() < ready:
        time.sleep(min(.02, max(0.0, ready - time.monotonic())))


def get_manual_state(cg, record_id, spec, limits, *, data_dir='/data', deadline=None):
    """Resolve a manual record from persistent data without writing to it."""
    from supervoxel_history import snapshot_read
    from supervoxel_manual_state import edit_state
    from supervoxel_manual_view import ManualStateView
    from supervoxel_paint_history import ManualJournal
    def read():
        record = ManualJournal.open(data_dir, record_id).data
        current_view = ManualStateView(cg, data_dir, resolution_nm_xyz=spec['resolution_nm_xyz'],
                                       max_object_atoms=limits['max_object_atoms'], deadline=deadline)
        result = edit_state(record, current_view)
        background = unpack_voxels(record.get('background_voxels', []),
                                   maximum=record.get('max_paint_voxels', 200000))
        atoms = set(map(int, current_view.atoms_at(background))) - {0}
        result['allocated_root_ids'] = (list(map(str, sorted(set(map(int, current_view.roots(sorted(atoms)))))))
                                        if atoms else [])
        all_current = set(map(int, result['allocated_root_ids']))
        for key, roots in result['roots'].items():
            if key == 'replaced':
                for successors in roots.values():
                    all_current.update(map(int, successors))
            else:
                all_current.update(map(int, roots))
        current_view.ensure_current(sorted(all_current))
        return result
    return snapshot_read(read, data_dir=data_dir)


def prepare_manual(cg, paint, voxels, view, spec, limits, data_dir='/data', *, deadline=None):
    """Classify and persist all initial witnesses before any publication.

    Caller must hold paint_lock for this call and all later edit phases.
    """
    from scipy.ndimage import label, generate_binary_structure
    from supervoxel_paint_history import ManualJournal
    from supervoxel_split import background_components
    target = int(paint.target)
    if int(cg.get_chunk_layer(np.uint64(target))) != int(cg.meta.layer_count):
        raise PaintError('bad_target', 'Manual paint target is not a current root.')
    latest = np.asarray(cg.is_latest_roots(np.asarray([target], np.uint64)), dtype=bool)
    if latest.shape != (1,) or not latest[0]:
        raise PaintError('bad_target', 'Manual paint target is not a current root.')
    voxels = np.asarray(voxels, np.int64).reshape(-1, 3)
    atoms = np.asarray(view.atoms_at(voxels), np.uint64)
    unique = sorted({int(atom) for atom in atoms if atom})
    roots = list(map(int, cg.get_roots(np.asarray(unique, np.uint64)))) if unique else []
    if len(roots) != len(unique):
        raise PaintError('object_changed', 'Could not resolve painted supervoxel roots.')
    classified = classify(paint.mode, target, voxels, atoms, dict(zip(unique, roots)), limits)
    effective = classified['effective_voxels']
    classified['partial_atoms'] = [atom for atom in sorted({int(a) for a in classified['effective_atoms'] if a})
                                   if int(np.count_nonzero(classified['effective_atoms'] == atom)) < view.atom_size(atom)]
    target_witness = view.unpainted_witness(target, effective, paint.anchor_nm)
    if target_witness is None:
        raise PaintError('whole_object', 'Erase would leave no target voxels.')
    foreign_witnesses = []
    for root in classified['foreign_roots']:
        witness = view.unpainted_witness(root, effective)
        if witness is not None:
            foreign_witnesses.append(witness)
    # Each six-connected claimed component can become a separate merge node.
    # A tight box per atom bounds work by the already limited paint extent.
    piece_count = 0
    for atom in sorted({int(atom) for atom in classified['effective_atoms'] if atom}):
        points = effective[classified['effective_atoms'] == atom]
        lo, hi = points.min(0), points.max(0) + 1
        shape = hi - lo
        if int(np.prod(shape, dtype=object)) > int(limits['max_paint_voxels']):
            # Sparse distant points: number of points is a conservative bound.
            piece_count += len(points)
        else:
            mask = np.zeros(tuple(shape), bool)
            indices = points - lo
            mask[tuple(indices.T)] = True
            piece_count += label(mask, structure=generate_binary_structure(3, 1))[1]
    bg_points = effective[classified['effective_atoms'] == 0]
    background = background_components(bg_points, spec['graph_chunk_xyz']) if len(bg_points) else []
    if paint.mode == 'add':
        operation_bound(classified['foreign_roots'], piece_count, len(background), limits['max_edit_operations'])
    elif limits['max_edit_operations'] < 1:
        raise PaintError('limit', 'Manual edit exceeds max_edit_operations.')
    from supervoxel_manual_projection import plan_manual_steps
    try:
        planned_steps = plan_manual_steps(cg, paint.mode, target, classified, view, spec,
                                          data_dir=data_dir, deadline=deadline)
    except ValueError as error:
        raise PaintError('object_changed', 'Cannot establish a stable manual operation plan: ' + str(error)) from error
    record = {'paint': paint.original, 'mode': paint.mode, 'target': str(target),
              'anchor_nm': paint.anchor_nm, 'effective_voxels': pack_voxels(effective),
              'background_voxels': pack_voxels(bg_points),
              'max_paint_voxels': int(limits['max_paint_voxels']),
              'resolution_nm_xyz': spec['resolution_nm_xyz'],
              'target_witnesses': [target_witness], 'foreign_witnesses': foreign_witnesses,
              'foreign_roots': list(map(str, classified['foreign_roots'])),
              'roots': [target] + classified['foreign_roots'], 'voxels': classified['voxels']}
    return ManualJournal.create(data_dir, record, planned_steps=planned_steps), classified


def refine_manual(cg, journal, classified, spec, limits, *, data_dir='/data', max_seconds=None):
    """Publish exact-mask refinements with each operation bound before staging."""
    from supervoxel_refine import refine
    points = classified['effective_voxels']
    atoms = classified['effective_atoms']
    outputs = []
    deadline = None if max_seconds is None else time.monotonic() + max_seconds
    for atom in classified['partial_atoms']:
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            raise PaintError('deadline', 'Manual paint deadline expired before refinement.')
        # `claim_vox` is local ZYX relative to the existing table bounds.
        from supervoxel_history import load_atom_tables
        tables = load_atom_tables(data_dir)
        pos = int(np.searchsorted(tables.ids, np.uint64(atom)))
        if pos >= len(tables.ids) or int(tables.ids[pos]) != atom:
            raise PaintError('object_changed', 'A painted supervoxel is no longer current.')
        lo = np.asarray(tables.bounds[pos, :3], np.int64)
        local = (points[atoms == atom] - lo)[:, ::-1]
        step = 'refine-' + str(atom)
        journal.intent(step, 'refinement', atom=str(atom))
        def bind(bound_atom, operation_id):
            if int(bound_atom) != atom:
                raise ValueError('Refinement bound the wrong painted atom')
            journal.bind_publication(step, operation_id)
        result = refine(cg, [{'atom': atom, 'claim_vox': local.tolist()}],
                        grid_xyz=spec['supervoxel_split']['grid_xyz'], reason='manual_paint',
                        data_dir=data_dir, max_seconds=remaining, bind_operation=bind)
        if result.operation_ids:
            journal.result(step, new_ids=result.new_ids, claimed_ids=result.claimed_ids)
        outputs.append(result)
    return outputs


def recheck_after_refine(cg, classified, view):
    """Bind claimed pieces to the exact roots classified before publication."""
    voxels = classified['effective_voxels']
    original_roots = np.asarray(classified['effective_roots'], np.uint64)
    atoms = np.asarray(view.atoms_at(voxels), np.uint64)
    unique = sorted({int(atom) for atom in atoms if atom})
    current = list(map(int, cg.get_roots(np.asarray(unique, np.uint64)))) if unique else []
    if len(current) != len(unique):
        raise PaintError('object_changed', 'Could not resolve refined supervoxels.')
    by_atom = dict(zip(unique, current))
    roots = np.asarray([by_atom[int(atom)] if atom else 0 for atom in atoms], np.uint64)
    if not np.array_equal(roots, original_roots):
        raise PaintError('object_changed', 'Painted voxels changed roots after refinement.')
    grouped = {}
    for atom in unique:
        positions = atoms == atom
        if int(positions.sum()) != view.atom_size(atom):
            raise PaintError('object_changed', 'Painted supervoxel remains only partly claimed.')
        grouped.setdefault(by_atom[atom], set()).add(atom)
    return grouped, voxels[atoms == 0]


def execute_split(cg, journal, step_id, expected_root, claimed, view, user_id, *, data_dir='/data', deadline=None):
    """Apply one claim/rest boundary split with durable witness and intent.

    The caller supplies the root ID bound by this request's preceding step.
    Return None when no split is needed. Other native edits are caught again
    inside the native root lock by validate_manual_split.
    """
    expected_root = int(expected_root)
    claimed = set(map(int, claimed))
    if not claimed:
        raise PaintError('empty_label', 'No claimed supervoxels remain to split.')
    current = np.asarray(cg.get_roots(np.asarray(sorted(claimed), np.uint64)), np.uint64)
    if len(current) != len(claimed) or np.any(current != expected_root):
        raise PaintError('object_changed', 'Claimed supervoxels left their expected root.')
    leaves = set(map(int, view.leaves(expected_root)))
    if not claimed <= leaves:
        raise PaintError('object_changed', 'Claimed supervoxels left their expected root.')
    edges = active_manual_edges(cg, expected_root)
    boundary = boundary_edges(edges, claimed)
    if not boundary:
        if claimed != leaves:
            raise PaintError('object_changed', 'Claimed set has no boundary in the expected root.')
        return None
    evidence = {tuple(map(int, p)) for p in unpack_voxels(journal.data['effective_voxels'],
                  maximum=journal.data.get('max_paint_voxels', 200000))}
    rest_atoms = rest_witness_atoms(edges, claimed)
    points = []
    for atom in rest_atoms:
        pos = int(np.searchsorted(view.tables.ids, np.uint64(atom)))
        if pos >= len(view.tables.ids) or int(view.tables.ids[pos]) != atom:
            raise PaintError('object_changed', 'A split boundary supervoxel is no longer current.')
        point = tuple(map(int, view.tables.index[pos, 2:5]))
        if point in evidence or int(view.atoms_at([point])[0]) != atom:
            raise PaintError('object_changed', 'A split boundary witness is no longer valid.')
        points.append(list(point))
    witness_key = 'target_witnesses' if journal.data['mode'] == 'erase' else 'foreign_witnesses'
    previous = journal.data.get(witness_key, [])
    seen = {tuple(map(int, p)) for p in previous}
    witnesses = list(previous) + [point for point in points if tuple(point) not in seen]
    journal.update(**{witness_key: witnesses})
    journal.intent(step_id, 'split', expected_root=str(expected_root),
                   claimed=sorted(map(str, claimed)), edges=[[str(a), str(b)] for a, b in boundary],
                   witnesses=points)
    def validate(operation):
        validate_manual_split(operation, expected_root, claimed, boundary, data_dir=data_dir)
    # Python list is required here: the pinned fork checks `if not atomic_edges`.
    pairs = [(np.uint64(a), np.uint64(b)) for a, b in boundary]
    with manual_native_operation(journal, step_id, validate):
        result = cg.remove_edges(str(user_id), atomic_edges=pairs, mincut=False)
    from supervoxel_refine import fixture_fault
    fixture_fault('manual_native_committed', data_dir, record=journal.request_id,
                  operation_id=str(getattr(result, 'operation_id', '')), step=step_id)
    fixture_fault('manual_state_error_test', data_dir, record=journal.request_id, step=step_id)
    new_roots = list(map(int, result.new_root_ids))
    journal.result(step_id, new_root_ids=list(map(str, new_roots)))
    journal.update(roots=sorted(set(map(int, journal.data.get('roots', []))) | set(new_roots)))
    _settle_native(deadline)
    return result


def execute_merges(cg, journal, nodes, target_root, view, spec, limits, user_id, *, data_dir='/data', deadline=None):
    """Merge one bound node at a time, refusing changes to any pending root."""
    from supervoxel_manual_planning import choose_merge
    from supervoxel_paint_service import validate_manual_merge
    nodes = {int(root): set(map(int, atoms)) for root, atoms in nodes.items()}
    target_root = int(target_root)
    no_contact = []
    target_witness = journal.data['target_witnesses'][0]
    effective = unpack_voxels(journal.data['effective_voxels'],
                              maximum=journal.data.get('max_paint_voxels', 200000))
    serial = 0
    while nodes:
        if deadline is not None and time.monotonic() >= deadline:
            raise PaintError('deadline', 'Manual paint deadline expired before a merge.')
        target_atom = int(view.atoms_at([target_witness])[0])
        if not target_atom or int(cg.get_roots(np.asarray([target_atom], np.uint64))[0]) != target_root:
            raise PaintError('object_changed', 'The target changed before a manual merge.')
        for expected, atoms in nodes.items():
            actual = cg.get_roots(np.asarray(sorted(atoms), np.uint64))
            if any(int(root) != expected for root in actual):
                raise PaintError('object_changed', 'A pending manual merge node changed.')
        selected, node_atom, target_atom, node_xyz, target_xyz, contact = choose_merge(
            nodes, target_root, view, effective, spec['resolution_nm_xyz'],
            max_contact_voxels=limits['max_contact_voxels'])
        step = 'merge-' + str(serial)
        serial += 1
        journal.intent(step, 'merge', node_root=str(selected), target_root=str(target_root),
                       node_atom=str(node_atom), target_atom=str(target_atom),
                       node_xyz=list(map(int, node_xyz)), target_xyz=list(map(int, target_xyz)),
                       contact=bool(contact))
        def contact_check():
            actual = view.atoms_at([node_xyz, target_xyz])
            return (len(actual) == 2 and list(map(int, actual)) == [node_atom, target_atom]
                    and np.abs(np.asarray(node_xyz) - np.asarray(target_xyz)).sum() == 1)
        def validate(operation):
            validate_manual_merge(operation, selected, target_root, data_dir=data_dir,
                                  contact_check=contact_check if contact else None)
        resolution = np.asarray(spec['resolution_nm_xyz'], float)
        node_nm = ((np.asarray(node_xyz, float) + .5) * resolution).tolist()
        target_nm = ((np.asarray(target_xyz, float) + .5) * resolution).tolist()
        with manual_native_operation(journal, step, validate):
            result = cg.add_edges(str(user_id), [(np.uint64(node_atom), np.uint64(target_atom))],
                                  source_coords=[node_xyz], sink_coords=[target_xyz])
        from supervoxel_refine import fixture_fault
        fixture_fault('manual_native_committed', data_dir, record=journal.request_id,
                      operation_id=str(getattr(result, 'operation_id', '')), step=step)
        roots = list(map(int, result.new_root_ids))
        if len(roots) != 1:
            raise RuntimeError('Native manual merge did not return exactly one root')
        target_root = roots[0]
        journal.result(step, new_root_ids=list(map(str, roots)))
        journal.update(roots=sorted(set(map(int, journal.data.get('roots', []))) | set(roots)))
        fixture_fault('manual_merge_recorded', data_dir, record=journal.request_id,
                      operation_id=str(getattr(result, 'operation_id', '')), step=step)
        _settle_native(deadline)
        if not contact:
            no_contact.append({'from_nm': node_nm, 'to_nm': target_nm})
        del nodes[selected]
    return target_root, no_contact


def bind_nodes(cg, view, claims, bound_roots, whole_roots=()):
    """Bind only roots produced by this request and reject adopted members."""
    ids = sorted({int(atom) for atom in claims})
    roots = list(map(int, cg.get_roots(np.asarray(ids, np.uint64)))) if ids else []
    if len(roots) != len(ids):
        raise PaintError('object_changed', 'Could not resolve the claimed nodes.')
    grouped = {}
    for atom, root in zip(ids, roots):
        if root not in set(map(int, bound_roots)):
            raise PaintError('object_changed', 'A claimed node changed after its own edit.')
        grouped.setdefault(root, set()).add(atom)
    for root, atoms in grouped.items():
        if root not in set(map(int, whole_roots)) and set(map(int, view.leaves(root))) != atoms:
            raise PaintError('object_changed', 'A claimed node gained unpainted supervoxels.')
    return grouped


def run_manual(cg, paint, voxels, spec, limits, user_id, *, data_dir='/data', deadline=None):
    """Execute a manual edit; callers must keep HTTP dispatch disabled until qualified."""
    from supervoxel_manual_state import success_roles
    from supervoxel_manual_view import ManualStateView
    from supervoxel_paint_history import paint_lock
    from supervoxel_refine import allocate_background, fixture_fault, PreconditionsChanged
    from supervoxel_manual_projection import check_expected_merges, check_plan_complete
    def remaining():
        if deadline is None:
            return None
        value = deadline - time.monotonic()
        if value <= 0:
            raise PaintError('deadline', 'Manual paint request exceeded its time limit.')
        return value
    def view():
        return ManualStateView(cg, data_dir, resolution_nm_xyz=spec['resolution_nm_xyz'],
                               max_object_atoms=limits['max_object_atoms'], deadline=deadline)
    def state(record_id):
        return get_manual_state(cg, record_id, spec, limits, data_dir=data_dir, deadline=deadline)
    journal = None
    stage = 'planning'
    with paint_lock(data_dir):
        try:
            remaining()
            journal, classified = prepare_manual(cg, paint, voxels, view(), spec, limits, data_dir,
                                                 deadline=deadline)
            stage = 'refinement'
            refine_manual(cg, journal, classified, spec, limits, data_dir=data_dir, max_seconds=remaining())
            stage = 'recheck'
            remaining()
            current_view = view()
            grouped, background = recheck_after_refine(cg, classified, current_view)
            target = int(paint.target)
            allocated_atoms = []
            allocated_roots = []
            if len(background):
                stage = 'allocation'
                journal.intent(stage, 'allocation', voxels=len(background))
                allocation = allocate_background(cg, background, data_dir=data_dir, max_seconds=remaining(),
                    bind_operation=lambda operation_id: journal.bind_publication('allocation', operation_id))
                allocated_atoms = list(map(int, allocation.atom_ids))
                allocated_roots = list(map(int, allocation.root_ids))
                journal.result('allocation', atom_ids=allocated_atoms, root_ids=allocated_roots)
                journal.update(roots=sorted(set(map(int, journal.data['roots'])) | set(allocated_roots)))
                remaining()
                current_view = view()
            no_contact = []
            if paint.mode == 'erase':
                stage = 'split-target'
                execute_split(cg, journal, stage, target, grouped.get(target, set()), current_view,
                              user_id, data_dir=data_dir, deadline=deadline)
            else:
                bound, whole, claims = set(allocated_roots), set(), set(allocated_atoms)
                for root in classified['foreign_roots']:
                    stage = 'split-' + str(root)
                    selected = grouped.get(root, set())
                    result = execute_split(cg, journal, stage, root, selected, current_view,
                                           user_id, data_dir=data_dir, deadline=deadline)
                    claims.update(selected)
                    if result is None:
                        whole.add(int(root))
                        bound.add(int(root))
                    else:
                        bound.update(map(int, result.new_root_ids))
                    remaining()
                    current_view = view()
                stage = 'bind-nodes'
                nodes = bind_nodes(cg, current_view, claims, bound, whole)
                stage = 'plan-mismatch'
                check_expected_merges(journal, len(nodes))
                stage = 'merges'
                target, no_contact = execute_merges(cg, journal, nodes, target, current_view,
                                                    spec, limits, user_id, data_dir=data_dir, deadline=deadline)
            remaining()
            stage = 'plan-mismatch'
            check_plan_complete(journal)
            stage = 'response'
            fixture_fault('manual_before_response', data_dir, record=journal.request_id)
            journal.finish()
            applied = state(journal.request_id)
            response = {'operation_ids': applied['applied_operation_ids'],
                        'refinement_operation_ids': applied['refinement_operation_ids'],
                        'allocation_operation_id': applied['allocation_operation_id'],
                        'allocated_root_ids': applied['allocated_root_ids'],
                        'new_root_ids': sorted({str(root) for step in applied['steps']
                            if step['kind'] in ('split', 'merge') and step['durable_status'] == 'applied'
                            for root in step.get('current_recorded_roots', [])}),
                        'voxels': classified['voxels'], 'refined': sum(
                            bool(step.get('operation_id')) for step in applied['steps'] if step['kind'] == 'refinement'),
                        'no_contact_edges': no_contact}
            response.update(success_roles(applied))
            return response, journal.request_id
        except Exception as caught:
            error = (PaintError('object_changed', str(caught))
                     if isinstance(caught, PreconditionsChanged) else caught)
            if journal is not None:
                try:
                    if journal.data.get('state') == 'pending':
                        journal.update(failed_step=stage)
                        journal.finish(error=error)
                    fixture_fault('manual_state_error_test', data_dir, record=journal.request_id, step=stage)
                    error.paint_edit_state = state(journal.request_id)
                except Exception as state_error:
                    error.paint_edit_state = {'record': journal.request_id, 'state_error': str(state_error)}
            if error is not caught:
                raise error from caught
            raise
