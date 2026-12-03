"""Opt-in connected-component split using PCG's native exact edge removal."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import functools
import math
from pathlib import Path
import time

import numpy as np
from supervoxel_paint import PaintError, check_deadline, components
from supervoxel_paint_service import _pairs

GROW_LIMITS = {'enabled': False, 'max_object_atoms': 100000, 'max_box_voxels': 67108864,
               'max_removed_edges': 2000, 'max_seconds': 60, 'max_request_bytes': 4096}
active_grow = ContextVar('cave_active_grow', default=None)


class GrowCommitError(Exception):
    def __init__(self, message, grow):
        super().__init__(message)
        self.grow = grow
        self.payload = {'error': str(message), 'grow': grow}


def parse_grow(body, spec):
    if any(k in body for k in ('paint', 'sources', 'sinks')):
        raise PaintError('limit', 'grow cannot be combined with paint or point seeds')
    grow = body.get('grow')
    if not isinstance(grow, dict):
        raise PaintError('limit', 'grow must be an object')
    if set(grow) - {'point_nm', 'root_id'}:
        raise PaintError('limit', 'unknown grow field')
    point = grow.get('point_nm')
    try:
        valid_point = isinstance(point, list) and len(point) == 3 and all(
            not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) for v in point)
    except OverflowError:
        valid_point = False
    if not valid_point:
        raise PaintError('limit', 'point_nm must contain three finite numbers')
    vox = np.floor(np.asarray(point, float) / np.asarray(spec['resolution_nm_xyz'], float))
    if np.any(vox < 0) or np.any(vox >= np.asarray(spec['shape_xyz'])):
        raise PaintError('limit', 'point_nm lies outside the volume')
    root = grow.get('root_id')
    if 'root_id' in grow:
        if isinstance(root, bool) or not (isinstance(root, int) and root >= 0 or
                                           isinstance(root, str) and root.isascii() and root.isdecimal()):
            raise PaintError('limit', 'root_id must be a nonnegative integer or decimal string')
        root = int(root)
    return vox.astype(np.int64), root


def grown_component(labels_zyx, origin_xyz, point_xyz, atoms):
    import cc3d
    atoms = set(map(int, atoms))
    xyz = np.asarray(point_xyz, np.int64) - np.asarray(origin_xyz, np.int64)
    if np.any(xyz < 0) or np.any(xyz >= np.asarray(labels_zyx.shape[::-1])):
        raise PaintError('background', 'Point does not lie on the object.')
    mask = np.isin(labels_zyx, np.asarray(sorted(atoms), np.uint64))
    point = tuple(xyz[::-1])
    if not mask[point]:
        raise PaintError('background', 'Point is background.')
    labels = cc3d.connected_components(mask, connectivity=6)
    chosen = labels == labels[point]
    inside = set(map(int, np.unique(labels_zyx[chosen])))
    outside = set(map(int, np.unique(labels_zyx[mask & ~chosen])))
    overlap = inside & outside
    if overlap:
        positions = []
        for atom in sorted(overlap):
            for selection in (chosen, mask & ~chosen):
                positions.append((np.argwhere(selection & (labels_zyx == atom))[0][::-1] + origin_xyz).tolist())
        raise PaintError('not_certified', 'a supervoxel is not connected', locations_nm=positions,
                         supervoxels=sorted(overlap))
    if inside | outside != atoms:
        raise PaintError('not_certified', 'Some object supervoxels are absent from their bounding boxes.',
                         supervoxels=sorted(atoms - inside - outside))
    if not outside:
        raise PaintError('nothing_to_split', 'this segment is already one connected piece')
    return inside, outside, int(np.count_nonzero(chosen))


def boundary_edges(graph_edges, inside):
    return [edge for edge in _pairs(list(graph_edges)) if (edge[0] in inside) != (edge[1] in inside)]


def predicted_partition(graph_edges, removed, inside, outside, locations=None):
    cut = set(_pairs(removed))
    groups = {frozenset(x) for x in components([e for e in _pairs(list(graph_edges)) if e not in cut], inside | outside)}
    if frozenset(inside) not in groups:
        inside_groups = sorted((group & inside for group in groups if group & inside), key=min)
        positions = [locations[min(group)] for group in inside_groups] if locations else []
        raise PaintError('not_certified', 'the clicked piece is not one object in the graph',
                         locations_nm=positions, supervoxels=sorted(inside))
    return groups


def graph_snapshot(cg, root, *, oriented=False):
    from functools import reduce
    from pychunkedgraph.graph.edges import Edges
    aggs, edge_sets = cg.get_subgraph(np.uint64(root))
    atoms = set(map(int, np.concatenate([agg.supervoxels for agg in aggs.values()]))) if aggs else set()
    edges = reduce(lambda x, y: x + y, edge_sets, Edges([], []))
    keep = np.isin(edges.node_ids1, list(atoms)) & np.isin(edges.node_ids2, list(atoms))
    raw = np.stack((edges.node_ids1[keep], edges.node_ids2[keep]), axis=1)
    pairs = set(_pairs(raw))
    if oriented:
        # PCG's undo existence check compares directed pairs. Keep an actual
        # subgraph orientation for each undirected edge in the native log.
        orientations = {}
        for a, b in raw:
            pair = (int(a), int(b))
            orientations.setdefault(tuple(sorted(pair)), pair)
        return atoms, pairs, orientations
    return atoms, pairs


def validate_snapshot(op, root, atoms, edges, removed, deadline=None):
    check_deadline(deadline)
    if op.parent_ts is not None or set(_pairs(op.removed_edges)) != set(_pairs(list(removed))):
        raise PaintError('object_changed', 'The native split no longer matches the grow snapshot.')
    # Pinned PCG execute resolves root IDs, acquires their RootLock, then calls
    # _apply. A latest-root read here detects even an edit between resolution
    # and lock acquisition; if it equals R, the held lock protects current R.
    endpoints = np.asarray(sorted({x for e in removed for x in e}), np.uint64)
    roots = op.cg.get_roots(endpoints)  # deliberately latest, never parent_ts
    if len(roots) != len(endpoints) or set(map(int, roots)) != {int(root)}:
        raise PaintError('object_changed', 'The object changed before the grow lock.')
    current_atoms, current_edges = graph_snapshot(op.cg, root)
    check_deadline(deadline)
    if current_atoms != set(atoms) or current_edges != set(edges):
        raise PaintError('object_changed', 'The object graph changed before the grow lock.')


@dataclass
class GrowContext:
    validator: object
    data_dir: str
    error: object = None
    operation_id: object = None
    applied: bool = False
    captured: object = None


def install_grow_hooks():
    from pychunkedgraph.graph import operation
    from pychunkedgraph.graph.exceptions import PreconditionError
    native = operation.SplitOperation._apply
    if not getattr(native, '_cave_grow', False):
        @functools.wraps(native)
        def apply(op, *, operation_id, timestamp):
            ctx = active_grow.get()
            if ctx is None:
                return native(op, operation_id=operation_id, timestamp=timestamp)
            ctx.operation_id = operation_id
            try:
                ctx.validator(op)
            except PaintError as error:
                ctx.error = error
                raise PreconditionError(str(error)) from error
            result = native(op, operation_id=operation_id, timestamp=timestamp)
            ctx.applied = True
            return result
        apply._cave_grow = True
        operation.SplitOperation._apply = apply
    native_update = operation.SplitOperation._update_root_ids
    if not getattr(native_update, '_cave_grow', False):
        @functools.wraps(native_update)
        def update(op):
            result = native_update(op)
            ctx = active_grow.get()
            if ctx is not None:
                from supervoxel_refine import fixture_fault
                fixture_fault('grow_after_root_ids', data_dir=ctx.data_dir)
            return result
        update._cave_grow = True
        operation.SplitOperation._update_root_ids = update
    native_write = operation.GraphEditOperation._write
    if not getattr(native_write, '_cave_grow_write', False):
        @functools.wraps(native_write)
        def write(op, lock, timestamp, new_root_ids, new_lvl2_ids, affected_records, old_root_ids):
            ctx = active_grow.get()
            if ctx is not None:
                ctx.captured = (lock.operation_id, new_root_ids, new_lvl2_ids, old_root_ids)
            return native_write(op, lock, timestamp, new_root_ids, new_lvl2_ids, affected_records, old_root_ids)
        write._cave_grow_write = True
        operation.GraphEditOperation._write = write


@contextmanager
def grow_context(validator, data_dir='/data'):
    install_grow_hooks()
    ctx = GrowContext(validator, data_dir)
    token = active_grow.set(ctx)
    try:
        yield ctx
    finally:
        active_grow.reset(token)


def _log(cg, operation_id):
    from pychunkedgraph.graph import attributes
    record, _ = cg.client.read_log_entry(operation_id)
    return record, record.get(attributes.OperationLogs.OperationTimeStamp)


def verify_partition(cg, ret, inside, outside, predicted):
    """Read exactly at operation T, refusing to guess if T does not isolate it."""
    summary = {'verified': None, 'verification_error': None, 'grown_root': None,
               'remainder_roots': None, 'changed_since': False}
    try:
        _, timestamp = _log(cg, ret.operation_id)
        if timestamp is None:
            raise ValueError('Operation log has no operation timestamp.')
        ids = np.asarray(sorted(inside | outside), np.uint64)
        # PCG get_parents requests end_time_inclusive=True. Never advance T:
        # if the returned roots are not this edit's roots the bound cannot be
        # certified (it may be exclusive or include a same-timestamp edit).
        roots = list(map(int, cg.get_roots(ids, time_stamp=timestamp)))
        expected_roots = set(map(int, ret.new_root_ids))
        if len(roots) != len(ids) or not set(roots) <= expected_roots or set(roots) != expected_roots:
            raise ValueError('The read at the operation timestamp did not isolate its new roots.')
        by_root = {}
        for atom, root in zip(map(int, ids), roots):
            by_root.setdefault(root, set()).add(atom)
        actual = {frozenset(group) for group in by_root.values()}
        summary['verified'] = actual == predicted and len(by_root) == len(predicted)
        inside_roots = {roots[i] for i, atom in enumerate(ids) if int(atom) in inside}
        if len(inside_roots) == 1:
            summary['grown_root'] = str(next(iter(inside_roots)))
        groups = sorted((g for g in predicted if g != frozenset(inside)), key=min)
        atom_roots = dict(zip(map(int, ids), roots))
        summary['remainder_roots'] = [str(atom_roots[min(group)]) for group in groups]
        latest = list(map(int, cg.get_roots(ids)))
        summary['changed_since'] = latest != roots
    except Exception as error:
        summary.update(verified=None, verification_error=str(error), grown_root=None, remainder_roots=None)
    return summary


def _lookup(cg, spec, point, expected, limits, deadline, data_dir):
    from cloudvolume import CloudVolume
    from supervoxel_history import load_atom_tables, snapshot_read
    def read():
        check_deadline(deadline)
        cv = CloudVolume('file://' + str(Path(data_dir) / 'atomic'), cache=False, progress=False)
        slices = tuple(slice(int(x), int(x) + 1) for x in point)
        atom = int(np.asarray(cv[slices])[0, 0, 0, 0])
        if not atom:
            raise PaintError('background', 'Point is background.')
        root = int(cg.get_root(np.uint64(atom)))
        if expected is not None and expected != root:
            raise PaintError('object_changed', 'Point no longer belongs to the expected root.')
        atoms, edges, orientations = graph_snapshot(cg, root, oriented=True)
        if len(atoms) > limits['max_object_atoms']:
            raise PaintError('limit', 'Object has too many supervoxels for point grow.')
        if not atoms or atom not in atoms:
            raise PaintError('not_certified', 'Point supervoxel is absent from the object graph.')
        tables = load_atom_tables(data_dir)
        ids = np.asarray(sorted(atoms), np.uint64)
        pos = np.searchsorted(tables.ids, ids)
        if np.any(pos >= len(tables.ids)) or not np.array_equal(tables.ids[pos], ids):
            raise PaintError('not_certified', 'A supervoxel has no current bounding box.')
        bounds = np.asarray(tables.bounds[pos], np.int64)
        lo, hi = bounds[:, :3].min(0), bounds[:, 3:].max(0)
        if np.any(hi <= lo) or math.prod(map(int, hi - lo)) > limits['max_box_voxels']:
            raise PaintError('limit', 'object too large for point grow')
        check_deadline(deadline)
        labels = np.asarray(cv[tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))][..., 0]).transpose(2, 1, 0)
        check_deadline(deadline)
        try:
            inside, outside, count = grown_component(labels, lo, point, atoms)
        except PaintError as error:
            # Pure flood returns voxel positions; the API reports voxel centers in nm.
            error.locations_nm = [((np.asarray(p) + .5) * spec['resolution_nm_xyz']).tolist()
                                  for p in error.locations_nm]
            raise
        representatives = {}
        values, indexes = np.unique(labels, return_index=True)
        for value, index in zip(values, indexes):
            if int(value) in inside:
                xyz = np.asarray(np.unravel_index(index, labels.shape))[::-1] + lo
                representatives[int(value)] = ((xyz + .5) * spec['resolution_nm_xyz']).tolist()
        return root, atoms, edges, orientations, inside, outside, count, representatives
    return snapshot_read(read, data_dir=data_dir)


def grow_split(table_id, spec, body, *, data_dir='/data', started=None):
    from flask import current_app, g, request
    from pychunkedgraph.app import app_utils
    from pychunkedgraph.app.segmentation import common
    from pychunkedgraph.graph import attributes, exceptions, operation
    from supervoxel_paint_history import paint_lock, recover_paint
    from supervoxel_refine import fixture_fault
    from supervoxel_service import fixture_configuration
    started = time.monotonic() if started is None else started
    options = spec.get('supervoxel_split', {})
    limits = {**GROW_LIMITS, **options.get('grow', {})}
    point, expected = parse_grow(body, spec)
    if not options.get('enabled') or not limits['enabled']:
        raise PaintError('disabled', 'Point grow is disabled for this deployment.')
    if table_id != spec['graph_id']:
        raise PaintError('other_object', 'Point grow belongs to another graph.')
    if spec.get('test_fixture'):
        limits.update(fixture_configuration(data_dir).get('grow_limits', {}))
    deadline = started + limits['max_seconds']
    check_deadline(deadline)
    with paint_lock(data_dir):
        cg = app_utils.get_cg(table_id, skip_cache=True)
        recover_paint(cg, data_dir)
        root, atoms, edges, orientations, inside, outside, count, representatives = _lookup(cg, spec, point, expected, limits, deadline, data_dir)
        removed = [orientations[pair] for pair in boundary_edges(edges, inside)]
        if len(removed) > limits['max_removed_edges']:
            raise PaintError('limit', 'The cut removes too many edges.')
        if not removed:
            raise PaintError('not_certified', 'No graph edges connect the pieces.')
        predicted = predicted_partition(edges, removed, inside, outside, representatives)
        check_deadline(deadline)
        fixture_fault('grow_before_edit', data_dir=data_dir)
        user_id = str(g.auth_user.get('id', getattr(current_app, 'user_id', '')))
        warning = None
        with grow_context(lambda op: validate_snapshot(op, root, atoms, edges, removed, deadline), data_dir) as ctx:
            try:
                ret = cg.remove_edges(user_id, atomic_edges=removed, mincut=False,
                                      source_coords=[point], sink_coords=[point])
            except Exception as error:
                if ctx.error is not None:
                    raise ctx.error from error
                if not ctx.applied:
                    if isinstance(error, exceptions.LockingError):
                        raise exceptions.InternalServerError(error) from error
                    if isinstance(error, exceptions.PreconditionError):
                        raise exceptions.BadRequest(str(error)) from error
                    raise
                g.grow_operation_id = str(ctx.operation_id)
                # A failing native _write does not clear its pre-write cache.
                # Never use that cache for commit classification or verification.
                cg.cache = None
                try:
                    log, _ = _log(cg, ctx.operation_id)
                    status = log.get(attributes.OperationLogs.Status)
                    name = attributes.OperationLogs.StatusCodes(status).name
                except Exception:
                    log, name = {}, None
                if name == 'SUCCESS':
                    if ctx.captured is None:
                        raise GrowCommitError(str(error), {'operation_id': str(ctx.operation_id), 'commit': 'committed',
                            'new_root_ids': [str(int(x)) for x in log.get(attributes.OperationLogs.RootID, [])],
                            'publication': {'status': 'not_attempted'}}) from error
                    op_id, new_roots, new_l2, old_roots = ctx.captured
                    ret = operation.GraphEditOperation.Result(op_id, new_roots, new_l2, old_roots)
                    warning = str(error)
                else:
                    raise GrowCommitError(str(error), {'operation_id': str(ctx.operation_id),
                                          'commit': 'uncertain', 'log_status': name}) from error
        g.grow_operation_id = str(ret.operation_id)
        try:
            current_app.operation_id = ret.operation_id
        except Exception:
            pass  # the native response still carries the operation id
        publication = {'status': 'skipped'}
        try:
            if len(ret.new_lvl2_ids):
                common.publish_edit(table_id, user_id, ret,
                    is_priority=request.args.get('priority', True, type=common.str2bool),
                    remesh=request.args.get('remesh', True, type=common.str2bool))
                publication = {'status': 'published'}
        except Exception as error:
            publication = {'status': 'failed', 'error': str(error)}
        try:
            fixture_fault('grow_before_verify', data_dir=data_dir, operation_id=int(ret.operation_id))
            summary = {'operation_id': str(ret.operation_id), 'point_root': str(root),
                       'grown_supervoxels': len(inside), 'grown_voxels': count,
                       'removed_edges': len(removed), 'publication': publication}
            summary.update(verify_partition(cg, ret, inside, outside, predicted))
            if warning is not None:
                summary['commit_warning'] = warning
            g.grow_summary = summary
        except Exception as error:
            g.grow_summary = {'operation_id': str(ret.operation_id), 'summary_error': str(error)}
        return ret
