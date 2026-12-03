"""Manual edit durable step binding and operation lock hand-off."""
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import supervoxel_paint_history as history


class Status(Enum):
    SUCCESS = 0
    CREATED = 1
    EXCEPTION = 2
    WRITE_STARTED = 3


@pytest.fixture
def graph(monkeypatch):
    attrs = SimpleNamespace(OperationLogs=SimpleNamespace(Status='status', StatusCodes=Status))
    monkeypatch.setattr(history, '_attributes', lambda: attrs)
    statuses = {}
    graph = SimpleNamespace(client=SimpleNamespace(read_log_entry=lambda op: ({'status': statuses[int(op)]}, None)))
    return graph, statuses


def test_publication_ids_and_status_survive_missing_postpublication_update(tmp_path, graph):
    cg, _ = graph
    with history.paint_lock(tmp_path):
        record = history.ManualJournal.create(tmp_path, {'mode': 'add'}, request_id='record')
        for step, kind, op in [('refine', 'refinement', 11), ('allocate', 'allocation', 12)]:
            record.intent(step, kind, witnesses=[[1, 2, 3]])
            record.bind_publication(step, op)
            # Simulate successful publication followed by process death before
            # record.result: the durable journal is the source of status.
            path = tmp_path / 'supervoxel_splits' / 'journal' / str(op)
            path.mkdir(parents=True)
            history.atomic_json(path / 'journal.json', {'version': 1, 'state': 'done'})
    fresh = history.ManualJournal.open(tmp_path, 'record')
    steps = fresh.step_statuses(cg)
    assert [(s['operation_id'], s['durable_status']) for s in steps] == [('11', 'done'), ('12', 'done')]
    assert all(s['witnesses'] == [[1, 2, 3]] and 'result' not in s for s in steps)
    assert json.loads(fresh.path.read_text())['state'] == 'pending'


def test_native_binding_distinguishes_unwritten_applied_and_ambiguous(tmp_path, graph):
    cg, statuses = graph
    record = history.ManualJournal.create(tmp_path, {}, request_id='record')
    for step, op in [('unwritten', 101), ('success', 102), ('uncertain', 103), ('exception', 104)]:
        record.intent(step, 'split', edges=[[1, 2]]).bind_native(step, op)
    record.hand_off('success').hand_off('uncertain').hand_off('exception')
    statuses.update({102: 0, 103: 3, 104: 2})
    steps = history.ManualJournal.open(tmp_path, 'record').step_statuses(cg)
    assert [(s['operation_id'], s['durable_status']) for s in steps] == [
        ('101', 'not_applied'), ('102', 'applied'), ('103', 'ambiguous'), ('104', 'not_applied')]


def test_archived_aborted_publication_is_not_reported_unpublished(tmp_path, graph):
    cg, _ = graph
    record = history.ManualJournal.create(tmp_path, {}, request_id='record')
    record.intent('refine', 'refinement').bind_publication('refine', 11)
    path = tmp_path / 'supervoxel_splits' / 'journal' / 'aborted' / '11'
    path.mkdir(parents=True)
    # A rename can succeed even if the transition's fsync fails.
    history.atomic_json(path / 'journal.json', {'version': 1, 'state': 'prepared'})
    assert record.step_statuses(cg)[0]['durable_status'] == 'aborted'


def test_refinement_rebinds_only_when_prior_publication_is_not_active(tmp_path, graph):
    cg, _ = graph
    record = history.ManualJournal.create(tmp_path, {}, request_id='retry')
    record.intent('refine', 'refinement').bind_publication('refine', 11)
    record.bind_publication('refine', 12)
    step = history.ManualJournal.open(tmp_path, 'retry').step_statuses(cg)[0]
    assert step['operation_id'] == '12' and step['previous_operation_ids'] == ['11']
    active = tmp_path / 'supervoxel_splits' / 'journal' / '12'
    active.mkdir(parents=True)
    history.atomic_json(active / 'journal.json', {'version': 1, 'state': 'publishing'})
    with pytest.raises(history.PaintHistoryError, match='Conflicting'):
        record.bind_publication('refine', 13)
    assert record.step_statuses(cg)[0]['operation_id'] == '12'
    record.intent('allocate', 'allocation').bind_publication('allocate', 21)
    with pytest.raises(history.PaintHistoryError, match='Conflicting'):
        record.bind_publication('allocate', 22)


def test_sealed_plan_persists_all_unstarted_steps_and_refuses_unplanned_work(tmp_path, graph):
    cg, statuses = graph
    planned = [('refine-100', 'refinement'), ('allocation', 'allocation'),
               ('split-200', 'split'), ('merge-0', 'merge'), ('merge-1', 'merge')]
    record = history.ManualJournal.create(tmp_path, {}, request_id='record', planned_steps=planned)
    fresh = history.ManualJournal.open(tmp_path, 'record')
    assert [(s['step_id'], s['durable_status']) for s in fresh.step_statuses(cg)] == [
        (step, 'planned') for step, _ in planned]
    record.intent('refine-100', 'refinement', atom='100').bind_publication('refine-100', 11)
    path = tmp_path / 'supervoxel_splits' / 'journal' / '11'
    path.mkdir(parents=True)
    history.atomic_json(path / 'journal.json', {'version': 1, 'state': 'done'})
    record.intent('split-200', 'split').bind_native('split-200', 12).hand_off('split-200')
    statuses[12] = 0
    statuses_now = [step['durable_status'] for step in history.ManualJournal.open(tmp_path, 'record').step_statuses(cg)]
    assert statuses_now == ['done', 'planned', 'applied', 'planned', 'planned']
    assert sum(status not in ('done', 'applied') for status in statuses_now) == 3
    with pytest.raises(history.PaintHistoryError, match='absent from its durable plan'):
        record.intent('merge-2', 'merge')
    with pytest.raises(history.PaintHistoryError, match='Duplicate'):
        record.intent('merge-0', 'split')


def test_version_one_paint_waits_for_manual_edit_lock(tmp_path, monkeypatch):
    pytest.importorskip('pychunkedgraph')
    import threading
    import supervoxel_paint_service as service
    invoked = threading.Event()
    def handler(*args, **kwargs):
        invoked.set()
        return 'finished'
    monkeypatch.setattr(service, '_painted_split_locked', handler)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with history.paint_lock(tmp_path):
            future = executor.submit(service.painted_split, None, 'table', {}, {}, data_dir=tmp_path)
            assert not invoked.wait(0.1)
        assert future.result(timeout=5) == 'finished'
    assert invoked.is_set()


@pytest.mark.parametrize('kind', ['refinement', 'allocation'])
def test_publication_binding_survives_process_exit_before_result(tmp_path, graph, kind):
    cg, _ = graph
    script = '''
import os, sys
from pathlib import Path
import supervoxel_paint_history as history
folder, kind = Path(sys.argv[1]), sys.argv[2]
record = history.ManualJournal.create(folder, {'mode':'add'}, request_id='crash')
record.intent('publish', kind).bind_publication('publish', 99)
journal = folder / 'supervoxel_splits' / 'journal' / '99'
journal.mkdir(parents=True)
history.atomic_json(journal / 'journal.json', {'version':1, 'state':'done'})
os._exit(86)
'''
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'scripts'))
    process = subprocess.run([sys.executable, '-c', script, str(tmp_path), kind], env=env, check=False)
    assert process.returncode == 86
    state = history.ManualJournal.open(tmp_path, 'crash').step_statuses(cg)
    assert state[0]['operation_id'] == '99' and state[0]['durable_status'] == 'done'
    assert 'result' not in state[0]


def test_manual_hook_validates_then_binds_before_native_apply(tmp_path, monkeypatch):
    pytest.importorskip('pychunkedgraph')
    from pychunkedgraph.graph import operation
    import supervoxel_paint_service as service
    events = []
    def native(op, *, operation_id, timestamp):
        disk = json.loads(record.path.read_text())
        events.append(('native', disk['steps'][0]['operation_id'], disk['steps'][0]['status']))
        return 'applied'
    def create_log(op, **kwargs):
        disk = json.loads(record.path.read_text())
        events.append(('first_row', disk['steps'][0]['operation_id'], disk['steps'][0]['status']))
        return 'created row'
    monkeypatch.setattr(operation.SplitOperation, '_apply', native)
    monkeypatch.setattr(operation.MergeOperation, '_apply', native)
    monkeypatch.setattr(operation.SplitOperation, '_create_log_record', create_log)
    monkeypatch.setattr(operation.MergeOperation, '_create_log_record', create_log)
    record = history.ManualJournal.create(tmp_path, {}, request_id='record')
    record.intent('split', 'split', edges=[[1, 2]])
    with service.manual_native_operation(record, 'split', lambda op: events.append(('validate',))):
        operation.SplitOperation._create_log_record(SimpleNamespace(), operation_id=np.uint64(4),
                timestamp=None, operation_ts=None, new_root_ids=[], status=1)
        assert operation.SplitOperation._apply(SimpleNamespace(), operation_id=np.uint64(4), timestamp=None) == 'applied'
    assert events == [('first_row', '4', 'bound'), ('validate',), ('native', '4', 'handed_off')]
