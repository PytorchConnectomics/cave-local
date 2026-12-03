import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from supervoxel_manual_state import edit_state, pack_voxels, success_roles, unpack_voxels


class View:
    def __init__(self):
        self.voxels = {(0, 0, 0): 1, (1, 0, 0): 2, (2, 0, 0): 3,
                       (3, 0, 0): 4, (4, 0, 0): 5}
        self.atom_root = {1: 10, 2: 10, 3: 10, 4: 20, 5: 20}
        self.sizes = {1: 1, 2: 1, 3: 1, 4: 2, 5: 1}
        self.lineage = {10: [10], 20: [20]}
        self.durable_steps = []

    def atoms_at(self, points):
        return [self.voxels[tuple(p)] for p in points]

    def roots(self, atoms):
        return [self.atom_root[a] for a in atoms]

    def atom_size(self, atom):
        return self.sizes[atom]

    def leaves(self, root):
        return [a for a, r in self.atom_root.items() if r == root]

    def successors(self, root):
        return self.lineage[root]

    def steps(self, record):
        return self.durable_steps


def record(mode='erase'):
    return {'request_id': 'abc', 'mode': mode, 'resolution_nm_xyz': [2, 2, 2],
            'effective_voxels': [[1, 0, 0], [3, 0, 0]],
            'target_witnesses': [[0, 0, 0], [2, 0, 0]],
            'foreign_witnesses': [[4, 0, 0]], 'anchor_nm': [0.25, 0.5, 0.5],
            'roots': [10, 20]}


def test_partial_atom_is_pending_and_roles_can_overlap():
    state = edit_state(record(), View())
    assert state['pending_voxels'] == 1
    assert state['roots']['remainder_root_ids'] == ['10']
    assert state['roots']['painted_root_ids'] == ['10']
    assert state['roots']['foreign_remainder_root_ids'] == ['20']
    assert state['remainders'][0]['point_nm'] == [0.25, 0.5, 0.5]


def test_success_after_intervening_split_uses_the_same_witness_roles():
    view = View()
    view.atom_root.update({1: 11, 2: 12, 3: 13})
    view.lineage[10] = [11, 12, 13, 14]
    view.atom_root[6] = 14  # an unrelated object merged and later split off
    view.durable_steps = [{'kind': 'split', 'operation_id': '100', 'durable_status': 'applied'}]
    state = edit_state(record(), view)
    response = success_roles(state)
    assert state['roots']['remainder_root_ids'] == ['11', '13']
    assert state['roots']['painted_root_ids'] == ['12']
    assert state['roots']['other_successor_root_ids'] == ['14']
    assert response['roots'] == state['roots']
    assert response['remainder_root_ids'] == ['11', '13']
    assert response['fragment_root_ids'] == ['12']
    assert response['target_root_id'] is None
    assert state['applied_operation_ids'] == ['100']


def test_add_reconciliation_keeps_multiple_target_witness_roots():
    view = View()
    view.atom_root[3] = 13
    view.lineage[10] = [10, 13]
    state = edit_state(record('add'), view)
    response = success_roles(state)
    assert state['roots']['remainder_root_ids'] == ['10', '13']
    assert response['target_root_id'] is None
    assert response['remainder_root_ids'] == ['20']


def test_publication_and_operation_ids_use_durable_step_statuses():
    view = View()
    view.durable_steps = [
        {'kind': 'refinement', 'operation_id': '20', 'durable_status': 'done'},
        {'kind': 'allocation', 'operation_id': '21', 'durable_status': 'publishing'},
        {'kind': 'merge', 'operation_id': '22', 'durable_status': 'ambiguous'},
    ]
    state = edit_state(record('add'), view)
    assert state['refinement_operation_ids'] == ['20']
    assert state['allocation_operation_id'] == '21'
    assert state['ambiguous_operation_ids'] == ['22']
    assert state['remaining_steps'] is None  # later steps have not all been planned durably


def test_sealed_plan_counts_unfinished_steps_across_publication_and_native_crashes():
    view = View()
    view.durable_steps = [
        {'kind': 'refinement', 'operation_id': '20', 'durable_status': 'verified'},
        {'kind': 'allocation', 'operation_id': '21', 'durable_status': 'done'},
        {'kind': 'split', 'operation_id': '22', 'durable_status': 'applied'},
        {'kind': 'merge', 'durable_status': 'planned'},
        {'kind': 'merge', 'durable_status': 'planned'},
    ]
    sealed = record('add')
    sealed['planned_steps_sealed'] = True
    assert edit_state(sealed, view)['remaining_steps'] == 2
    view.durable_steps[-2].update(operation_id='23', durable_status='applied')
    assert edit_state(sealed, view)['remaining_steps'] == 1
    view.durable_steps[-1].update(operation_id='24', durable_status='ambiguous')
    assert edit_state(sealed, view)['remaining_steps'] == 1


def test_plan_mismatch_reports_unknown_remaining_work():
    view = View()
    view.durable_steps = [{'kind': 'merge', 'durable_status': 'planned'}]
    sealed = record('add')
    sealed.update(planned_steps_sealed=True, failed_step='plan-mismatch', state='failed')
    assert edit_state(sealed, view)['remaining_steps'] is None
    sealed['failed_step'] = 'merges'
    assert edit_state(sealed, view)['remaining_steps'] == 1


def test_compressed_evidence_has_bounded_lossless_decoding():
    points = [[0, 4, 8], [100, 24, 16]]
    packed = pack_voxels(points)
    assert unpack_voxels(packed).tolist() == points
    import pytest
    with pytest.raises(ValueError):
        unpack_voxels(packed, maximum=1)
    item = record()
    item['effective_voxels'] = pack_voxels(item['effective_voxels'])
    assert edit_state(item, View())['pending_voxels'] == 1
