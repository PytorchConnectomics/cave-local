"""Read-only graph, atomic-volume and journal adapter for manual edit state."""
from pathlib import Path
import json

import numpy as np

from supervoxel_history import load_atom_tables
from supervoxel_paint_history import ManualJournal, _status
from supervoxel_paint import PaintError, check_deadline
from supervoxel_refine import _read_xyz, _volume


class ManualStateView:
    """Resolve a record against current persistent data without performing writes.

    One view holds one atom-table generation; callers must bracket the entire
    state calculation with the existing publication-epoch reader protocol.
    """
    def __init__(self, cg, data_dir='/data', *, volume=None, tables=None,
                 resolution_nm_xyz=None, max_object_atoms=100000, deadline=None):
        self.cg = cg
        self.data_dir = Path(data_dir)
        self.volume = volume if volume is not None else _volume(self.data_dir)
        self.tables = tables if tables is not None else load_atom_tables(self.data_dir)
        self.resolution = np.asarray(resolution_nm_xyz if resolution_nm_xyz is not None
                                     else cg.segmentation_resolution, dtype=float)
        if self.resolution.shape != (3,) or not np.all(np.isfinite(self.resolution)) or np.any(self.resolution <= 0):
            raise ValueError('Resolution must be three positive finite numbers')
        if type(max_object_atoms) is not int or max_object_atoms <= 0:
            raise ValueError('max_object_atoms must be a positive integer')
        self.max_object_atoms = max_object_atoms
        self.deadline = deadline
        self._sizes = {}
        bounds = self.volume.bounds
        self.lo = np.asarray(bounds.minpt, dtype=np.int64)
        self.hi = np.asarray(bounds.maxpt, dtype=np.int64)
        self.chunk_size = np.asarray(self.volume.info['scales'][0]['chunk_sizes'][0], dtype=np.int64)
        if self.lo.shape != (3,) or self.hi.shape != (3,) or self.chunk_size.shape != (3,):
            raise ValueError('Atomic volume bounds and chunk size must be XYZ triples')
        if np.any(self.hi <= self.lo) or np.any(self.chunk_size <= 0):
            raise ValueError('Atomic volume bounds and chunk size must be positive')

    def _boxes(self, lo, hi):
        """Yield aligned bounded reads, with memory independent of atom extent."""
        first = (lo - self.lo) // self.chunk_size
        last = (hi - 1 - self.lo) // self.chunk_size
        for x in range(int(first[0]), int(last[0]) + 1):
            for y in range(int(first[1]), int(last[1]) + 1):
                for z in range(int(first[2]), int(last[2]) + 1):
                    check_deadline(self.deadline)
                    base = self.lo + np.asarray([x, y, z], np.int64) * self.chunk_size
                    yield np.maximum(lo, base), np.minimum(hi, base + self.chunk_size)

    def atoms_at(self, points):
        check_deadline(self.deadline)
        points = np.asarray(points, dtype=np.int64).reshape(-1, 3)
        if np.any(points < self.lo) or np.any(points >= self.hi):
            raise ValueError('Recorded voxel lies outside the atomic volume')
        result = np.empty(len(points), dtype=np.uint64)
        groups = {}
        for index, key in enumerate((points - self.lo) // self.chunk_size):
            groups.setdefault(tuple(map(int, key)), []).append(index)
        for key, indices in groups.items():
            check_deadline(self.deadline)
            lo = self.lo + np.asarray(key, np.int64) * self.chunk_size
            hi = np.minimum(lo + self.chunk_size, self.hi)
            crop = _read_xyz(self.volume, lo, hi)
            check_deadline(self.deadline)
            offsets = points[indices] - lo
            result[indices] = crop[offsets[:, 0], offsets[:, 1], offsets[:, 2]]
        return result

    def roots(self, atoms):
        check_deadline(self.deadline)
        atoms = np.asarray(atoms, dtype=np.uint64)
        if not len(atoms):
            return np.empty(0, dtype=np.uint64)
        roots = np.asarray(self.cg.get_roots(atoms, assert_roots=True), dtype=np.uint64)
        check_deadline(self.deadline)
        return roots

    def ensure_current(self, root_ids):
        """Fail a state read if a native edit superseded any reported root."""
        check_deadline(self.deadline)
        roots = np.asarray(sorted(set(map(int, root_ids))), dtype=np.uint64)
        if not len(roots):
            return
        current = np.asarray(self.cg.is_latest_roots(roots), dtype=bool)
        check_deadline(self.deadline)
        if current.shape != roots.shape or not np.all(current):
            raise RuntimeError('Native edit changed roots during manual state lookup')

    def atom_size(self, atom):
        check_deadline(self.deadline)
        atom = int(atom)
        if atom not in self._sizes:
            position = int(np.searchsorted(self.tables.ids, np.uint64(atom)))
            if position >= len(self.tables.ids) or int(self.tables.ids[position]) != atom:
                raise ValueError(f'Current atom {atom} is absent from the atom table')
            lo = np.asarray(self.tables.bounds[position, :3], dtype=np.int64)
            hi = np.asarray(self.tables.bounds[position, 3:], dtype=np.int64)
            if np.any(lo < self.lo) or np.any(hi > self.hi) or np.any(hi <= lo):
                raise ValueError('Atom bounds lie outside the atomic volume')
            size = 0
            for a, b in self._boxes(lo, hi):
                block = _read_xyz(self.volume, a, b)
                check_deadline(self.deadline)
                size += int(np.count_nonzero(block == atom))
            if not size:
                raise ValueError(f'Current atom {atom} has no voxels in its bounds')
            self._sizes[atom] = size
        return self._sizes[atom]

    def unpainted_witness(self, root, effective_voxels, anchor_nm=None):
        """Find a voxel in root outside the effective paint, or None if whole.

        The anchor is preferred, then known atom inside points, then a
        chunk-bounded scan. The root's leaf count is limited before scanning.
        """
        check_deadline(self.deadline)
        root = int(root)
        painted = {tuple(map(int, point)) for point in np.asarray(effective_voxels, np.int64).reshape(-1, 3)}
        if anchor_nm is not None:
            anchor = np.asarray(anchor_nm, float)
            if anchor.shape != (3,) or not np.all(np.isfinite(anchor)):
                raise ValueError('Anchor must be a finite XYZ point')
            voxel = np.floor(anchor / self.resolution).astype(np.int64)
            if (np.all(voxel >= self.lo) and np.all(voxel < self.hi)
                    and tuple(map(int, voxel)) not in painted):
                atom = int(self.atoms_at([voxel])[0])
                if atom and int(self.roots([atom])[0]) == root:
                    return voxel.tolist()
        check_deadline(self.deadline)
        leaves = sorted(map(int, self.leaves(root)))
        check_deadline(self.deadline)
        if len(leaves) > self.max_object_atoms:
            raise PaintError('limit', 'Object exceeds max_object_atoms during witness search')
        for atom in leaves:
            check_deadline(self.deadline)
            position = int(np.searchsorted(self.tables.ids, np.uint64(atom)))
            if position >= len(self.tables.ids) or int(self.tables.ids[position]) != atom:
                raise ValueError(f'Current atom {atom} is absent from the atom table')
            inside = tuple(map(int, self.tables.index[position, 2:5]))
            if inside not in painted and int(self.atoms_at([inside])[0]) == atom:
                return list(inside)
        for atom in leaves:
            check_deadline(self.deadline)
            position = int(np.searchsorted(self.tables.ids, np.uint64(atom)))
            lo = np.asarray(self.tables.bounds[position, :3], np.int64)
            hi = np.asarray(self.tables.bounds[position, 3:], np.int64)
            if np.any(lo < self.lo) or np.any(hi > self.hi) or np.any(hi <= lo):
                raise ValueError('Atom bounds lie outside the atomic volume')
            for a, b in self._boxes(lo, hi):
                block = _read_xyz(self.volume, a, b)
                check_deadline(self.deadline)
                for index, point in enumerate(np.argwhere(block == atom) + a):
                    if index % 256 == 0:
                        check_deadline(self.deadline)
                    if tuple(map(int, point)) not in painted:
                        return point.tolist()
        return None

    def leaves(self, root):
        check_deadline(self.deadline)
        leaves = self.cg.get_subgraph_leaves(np.uint64(root))
        check_deadline(self.deadline)
        return leaves

    def iter_root_voxels(self, root, budget):
        """Yield ``(atom, XYZ points)`` in chunks, charging scanned box voxels.

        ``budget`` is a one-element list shared by the caller's other reads.
        A box is charged before it is read, including voxels outside the atom.
        """
        check_deadline(self.deadline)
        if (not isinstance(budget, list) or len(budget) != 1
                or type(budget[0]) is not int or budget[0] < 0):
            raise ValueError('Voxel scan budget must be a nonnegative integer in a one-element list')
        leaves = sorted(set(map(int, self.leaves(root))))
        if len(leaves) > self.max_object_atoms:
            raise PaintError('limit', 'Object exceeds max_object_atoms during voxel scan')
        for atom in leaves:
            check_deadline(self.deadline)
            position = int(np.searchsorted(self.tables.ids, np.uint64(atom)))
            if position >= len(self.tables.ids) or int(self.tables.ids[position]) != atom:
                raise PaintError('object_changed', 'A target supervoxel is absent from the atom table')
            lo = np.asarray(self.tables.bounds[position, :3], dtype=np.int64)
            hi = np.asarray(self.tables.bounds[position, 3:], dtype=np.int64)
            if np.any(lo < self.lo) or np.any(hi > self.hi) or np.any(hi <= lo):
                raise ValueError('Atom bounds lie outside the atomic volume')
            found = False
            for a, b in self._boxes(lo, hi):
                count = int(np.prod(b - a, dtype=np.int64))
                if count > budget[0]:
                    raise PaintError('limit', 'Object voxel scan exceeds max_contact_voxels')
                budget[0] -= count
                points = np.argwhere(_read_xyz(self.volume, a, b) == atom) + a
                check_deadline(self.deadline)
                if len(points):
                    found = True
                    yield atom, points
            if not found:
                raise PaintError('object_changed', 'A target supervoxel has no current voxels')

    def successors(self, root):
        # Native lineage traverses NewParent edges forward, including paths
        # that merge and subsequently split an unrelated object back out.
        from pychunkedgraph.graph import attributes
        parent = attributes.Hierarchy.NewParent
        child = attributes.Hierarchy.Child
        pending, visited, latest = [int(root)], set(), set()
        while pending:
            check_deadline(self.deadline)
            node_id = pending.pop()
            if node_id in visited:
                continue
            visited.add(node_id)
            row = self.cg.client.read_node(np.uint64(node_id), properties=[parent, child])
            if parent in row:
                pending.extend(map(int, row[parent][0].value))
            elif child in row:
                latest.add(node_id)
            else:
                raise ValueError(f'Root lineage node {node_id} does not exist')
        if not latest:
            raise ValueError('Root lineage has no current successor')
        return sorted(latest)

    def steps(self, record):
        # Refuse a torn read if a live request updates the record during this
        # state query. step_statuses only reads journal files and native logs.
        journal = ManualJournal.open(self.data_dir, record['request_id'])
        if journal.data != record:
            raise RuntimeError('Manual record changed during state lookup')
        result = journal.step_statuses(self.cg)
        for step in result:
            operation_id = step.get('operation_id')
            roots = set(map(int, step.get('current_recorded_roots', [])))
            saved = step.get('result') or {}
            roots.update(map(int, saved.get('new_root_ids', [])))
            roots.update(map(int, saved.get('allocation_roots', [])))
            if operation_id and step['kind'] in ('split', 'merge') and step['durable_status'] == 'applied':
                from pychunkedgraph.graph import attributes
                log, status, _ = _status(self.cg, operation_id)
                if status != 'SUCCESS' or attributes.OperationLogs.RootID not in log:
                    raise RuntimeError('Native success log changed during state lookup')
                roots.update(map(int, np.asarray(log[attributes.OperationLogs.RootID]).reshape(-1)))
            elif (operation_id and step['kind'] == 'allocation'
                  and step['durable_status'] in ('published', 'verified', 'done')):
                path = self.data_dir / 'supervoxel_splits' / 'journal' / str(operation_id) / 'journal.json'
                if path.is_symlink() or not path.is_file():
                    raise RuntimeError('Allocation publication journal disappeared')
                publication = json.loads(path.read_text())
                if str(publication.get('operation_id')) != str(operation_id):
                    raise RuntimeError('Allocation journal does not match its operation id')
                if 'allocation_roots' not in publication:
                    raise RuntimeError('Allocation journal has no root ids')
                roots.update(map(int, publication['allocation_roots']))
            step['current_recorded_roots'] = list(map(str, sorted(roots)))
        if ManualJournal.open(self.data_dir, record['request_id']).data != record:
            raise RuntimeError('Manual record changed during state lookup')
        return result
