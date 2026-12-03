"""Paint acceptance on one explicitly assigned disposable cave-pkg fixture.

Every selected case records its actual outcome. Unselected cases remain pending;
an unavailable fault, missing geometry, or unmet assertion fails verification.
"""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import requests

from verify_supervoxel_split import Verifier, Probe


CASES = {
    "pa": "neck paint refines only its two-label atom and records provenance",
    "pb": "multiple painted supervoxels separate with no refinement",
    "pc": "stray cut refuses before graph persistence",
    "pd": "seam-aware split or refusal followed by repaint inside one seam piece",
    "pd2": "outside-box bypass is separated or conservatively refused",
    "pc2": "distant real contact refuses despite nearby atom bounds",
    "pc3": "fake edge locality follows the creating merge coordinates",
    "pe": "validation refusals leave graph and refinement unchanged",
    "pf": "paint undo and redo restore partitions and historical roots",
    "pg": "merge between refinement and native call cannot use stale object",
    "ph": "paint disabled refuses while point splits remain available",
    "pj": "one deadline bounds raster, graph read, solve and check",
    "pj2": "binding delay expires before persistence",
    "pj3": "marker delay remains ambiguous with zero write entries",
    "pj4": "both post-lock deadline gates prevent all row mutations",
    "pk": "retirement after remapping is rechecked under the native root lock",
    "pl": "body/stroke/point/work limits precede graph reads",
    "pi": "process crashes preserve bound provenance and native repair",
    "pi2": "ordinary write failures never become not_applied",
    "px": "manual isolated foreign paint splits and merges with grouped undo/redo",
    "py": "manual erase of two disconnected voxels reports both fragments",
    "pz": "manual background allocation across a chunk face and grouped undo/redo",
    "panchor": "manual erase of anchored bisect and fragment/remainder mesh bounds",
    "ps": "manual requests hold the shared lock in sequence",
    "pwholepartial": "manual erase of a whole atom and part of another",
    "pforeignbisect": "manual foreign add with two remainder roots",
    "perasefailure": "manual bisecting erase failure state follows a witness",
    "ppresplitfailure": "manual pre-split failure retains target and foreign witnesses",
    "pstateerror": "manual state-read failure can be queried again",
    "pnc": "manual native commit survives worker exit before record result",
    "pp": "manual partial merge failure reports and undoes applied work",
    "pmr": "manual whole-object, bad-target and disabled refusals leave data unchanged",
    "pm": "manual version-2 erase, background add, state query and native undo/redo smoke",
    "pn": "manual publication crashes retain operation ids, statuses and remaining work",
    "po": "manual response reconciles an intervening native merge and undo",
    "pr": "manual split result changed by a concurrent merge is refused",
    "grow_split_merged": "grow separates a fake merge and verifies the operation timestamp against a subsequent edit",
    "grow_undo_redo": "native undo and redo restore the grown partition",
    "grow_bridge": "grow of a bridge reports every remainder root",
    "grow_refusals": "connected, background, stale, mixed and bounded requests do not edit",
    "grow_race": "a committed merge before the grow edit invalidates its snapshot",
    "grow_after_root_ids": "a committed merge after root resolution invalidates its snapshot",
    "pi3": "partial graph rows without WRITE_STARTED retain guarded ambiguous recovery",
}


def _internal(request):
    """Diagnostics, recovery, or an explicit native merge in assigned PCG."""
    sys.path.insert(0, "/workspace/scripts")
    from pychunkedgraph.graph import attributes
    from pychunkedgraph.graph.chunkedgraph import ChunkedGraph
    from supervoxel_history import install_history
    from supervoxel_refine import install_fence
    from supervoxel_paint_history import recover_paint
    spec = json.loads(Path("/workspace/deployment.json").read_text())
    assert spec.get("test_fixture") is True
    assert spec["project_name"] == request["project"]
    assert spec["project_name"].startswith("cave-pkg-")
    install_fence()
    install_history()
    cg = ChunkedGraph(graph_id=spec["graph_id"])
    action = request["action"]
    if action == "recover_paint":
        result = recover_paint(cg, request_id=request.get("request_id"))
    elif action == "logs":
        result = {}
        for operation_id, record in cg.client.read_log_entries().items():
            versions = cg.client.read_node(np.uint64(operation_id), properties=attributes.OperationLogs.Status)
            result[str(int(operation_id))] = {
                "status": int(record[attributes.OperationLogs.Status]),
                "status_versions": sorted({int(cell.value) for cell in versions})}
    elif action == "operation":
        operation_id = np.uint64(request["operation_id"])
        record, timestamp = cg.client.read_log_entry(operation_id)
        versions = cg.client.read_node(operation_id, properties=attributes.OperationLogs.Status)
        roots = request.get("roots", [])
        result = {"operation_id": int(operation_id), "status": int(record[attributes.OperationLogs.Status]),
                  "status_versions": sorted({int(cell.value) for cell in versions}),
                  "timestamp": timestamp.isoformat() if timestamp else None,
                  "latest_roots": list(map(bool, cg.is_latest_roots(np.asarray(roots, np.uint64)))) if roots else [],
                  "indefinite_locks": {}}
        for root in roots:
            cells = cg.client.read_node(np.uint64(root), properties=attributes.Concurrency.IndefiniteLock)
            result["indefinite_locks"][str(root)] = [int(cell.value) for cell in cells]
    elif action == "graph_state":
        rows = cg.client._table.read_rows()
        rows.consume_all()
        cells = []
        names = {b"children", b"parents", b"former_parents", b"new_parents", b"fake_edges",
                 b"affinities", b"areas"}
        for key, row in rows.rows.items():
            for family, columns in row.cells.items():
                if family not in ("0", "3"):
                    continue
                for column, versions in columns.items():
                    if column in names or column.startswith(b"atomic_cross_edges_"):
                        cells.extend((key.hex(), family, column.hex(), cell.timestamp.isoformat(), cell.value.hex())
                                     for cell in versions)
        result = {"graph_sha256": hashlib.sha256(json.dumps(sorted(cells)).encode()).hexdigest(),
                  "graph_cell_versions": len(cells)}
    elif action == "grow_snapshot":
        operation_id = np.uint64(request['operation_id'])
        record, timestamp = cg.client.read_log_entry(operation_id)
        atoms = np.asarray(request['atoms'], np.uint64)
        at_t = cg.get_roots(atoms, time_stamp=timestamp)
        latest = cg.get_roots(atoms)
        result = {'timestamp': timestamp.isoformat(), 'at_t': list(map(int, at_t)),
                  'latest': list(map(int, latest)),
                  'log_roots': list(map(int, np.asarray(record[attributes.OperationLogs.RootID]).reshape(-1)))}
    elif action == "grow_leaves":
        result = {str(root): sorted(map(int, cg.get_subgraph_leaves(np.uint64(root))))
                  for root in request['roots']}
    elif action == "removed_edge_evidence":
        operation_id = np.uint64(request["operation_id"])
        record, _ = cg.client.read_log_entry(operation_id)
        removed = np.asarray(record[attributes.OperationLogs.RemovedEdge], np.uint64).reshape(-1, 2)
        chunks = np.unique(cg.get_chunk_ids_from_node_ids(removed.ravel()))
        stored = cg.read_chunk_edges(chunks)
        weights = {}
        for edges in stored.values():
            for pair, affinity in zip(edges.get_pairs(), edges.affinities):
                key = tuple(sorted(map(int, pair)))
                weights.setdefault(key, []).append(float(affinity))
        result = {"removed_edges": removed.tolist(),
                  "affinities": [weights.get(tuple(sorted(map(int, pair))), []) for pair in removed]}
    elif action == "merge_bridge":
        # One ordinary locked native merge adds a path through an external
        # component between both painted sides. Its two endpoints occupy
        # separate chunks, so each retains a separate reverse fake-edge cell.
        # The graph assertion below ensures
        # this race would invalidate a cut computed before the merge.
        source, sink, bridge_source, bridge_sink = map(int, request["atoms"])
        assert len({source, sink, bridge_source, bridge_sink}) == 4
        roots = cg.get_roots(np.asarray(request["atoms"], np.uint64))
        assert roots[0] == roots[1] and roots[2] == roots[3] and roots[0] != roots[2], roots
        assert cg.get_chunk_id(bridge_source) != cg.get_chunk_id(bridge_sink)
        edges = np.asarray([[source, bridge_source], [sink, bridge_sink]], np.uint64)
        source_point, sink_point, bridge_source_point, bridge_sink_point = request["points"]
        operation = cg.add_edges(user_id="paint-verifier-bridge", atomic_edges=edges,
            source_coords=[source_point, sink_point], sink_coords=[bridge_source_point, bridge_sink_point])
        current = cg.get_roots(np.asarray(request["atoms"], np.uint64))
        assert len(set(map(int, current))) == 1, current
        active = {tuple(sorted(map(int, edge))) for edge in cg.get_subgraph_edges(current[0])}
        assert all(tuple(sorted(map(int, edge))) in active for edge in edges), (edges, active)
        result = {"operation_id": int(operation.operation_id), "bridge_edges": edges.tolist(),
                  "new_root_ids": list(map(int, operation.new_root_ids))}
    else:
        raise ValueError("Unknown paint internal probe: " + action)
    print("PAINT_VERIFY_RESULT=" + json.dumps(result, default=lambda value: int(value)), flush=True)


class PaintProbe(Probe):
    def finish(self, expected=0, timeout=300):
        code = self.process.wait(timeout=timeout)
        self.output.close()
        text = self.path.read_text()
        if code != expected:
            raise RuntimeError(f"Paint probe exit {code}; log {self.path}:\n{text[-6000:]}")
        found = [line.split("=", 1)[1] for line in text.splitlines() if line.startswith("PAINT_VERIFY_RESULT=")]
        if not found:
            raise AssertionError("Paint probe emitted no result: " + str(self.path))
        return json.loads(found[-1])


def paint_body(geometry, resolution, *, radius_nm=None):
    spacing = np.asarray(resolution, float)
    radius_nm = float(spacing.min() * .4) if radius_nm is None else float(radius_nm)
    return {"paint": {"version": 1, **{
        name: [{"points_nm": [((np.asarray(point) + .5) * spacing).tolist()], "radius_nm": radius_nm}
               for point in geometry[name + "_vox"]]
        for name in ("sources", "sinks")}}}


def require_refusal(response, kind):
    assert response.status_code == 400, (response.status_code, response.text[:3000])
    value = response.json()
    assert value.get("paint_refusal", {}).get("kind") == kind, value
    assert isinstance(value.get("error"), str) and value["error"]
    assert len(value["paint_refusal"]["locations_nm"]) <= 20
    return value


def require_limit(response, name):
    value = require_refusal(response, "limit")
    assert name in value["error"], (name, value)
    return value


def manual_body(mode, root, point, resolution):
    point_nm = ((np.asarray(point, float) + .5) * np.asarray(resolution, float)).tolist()
    return {"paint": {"version": 2, "mode": mode, "target": str(root),
                      "strokes": [{"points_nm": [point_nm], "radius_nm": min(resolution) * .4}]}}


def manual_points_body(mode, root, points, resolution):
    body = manual_body(mode, root, points[0], resolution)
    body["paint"]["strokes"] = [manual_body(mode, root, point, resolution)["paint"]["strokes"][0]
                                  for point in points]
    return body


@contextmanager
def provenance_lock(paint_dir, timeout=30):
    """Exclude startup recovery while measuring a disabled request."""
    descriptor = os.open(paint_dir / '.lock', os.O_RDWR | os.O_NOFOLLOW)
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Timed out waiting for paint provenance lock')
                time.sleep(.05)
        try:
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def require_manual_refusal(response, kind):
    """A plannable refusal must not create a manual record or edit state."""
    value = require_refusal(response, kind)
    assert "paint_edit_state" not in value
    assert not response.headers.get("X-Cave-Paint-Record")
    return value


def require_manual_state(response, state, mode):
    """A success and read-only state query must agree on witness roles."""
    assert state["mode"] == mode
    assert response["roots"] == state["roots"] and response["remainders"] == state["remainders"]
    assert response["operation_ids"] == state["applied_operation_ids"]
    assert response["refinement_operation_ids"] == state["refinement_operation_ids"]
    target = state["roots"]["remainder_root_ids"]
    assert response["target_root_id"] == (target[0] if len(target) == 1 else None)
    if mode == "erase":
        assert response["remainder_root_ids"] == target
        assert response["fragment_root_ids"] == state["roots"]["painted_root_ids"]
    else:
        assert response["remainder_root_ids"] == state["roots"]["foreign_remainder_root_ids"]
        assert response["fragment_root_ids"] == []


def require_manual_publication_crash(record, publication, state, kind):
    """Check durable binding and state after death before the result update."""
    intended = [step for step in record['steps'] if step['kind'] == kind]
    assert len(intended) == 1 and intended[0].get('operation_id')
    operation = str(intended[0]['operation_id'])
    assert 'result' not in intended[0]
    assert str(publication['operation_id']) == operation
    assert publication['state'] in ('verified', 'done')
    reported = [step for step in state['steps'] if step['kind'] == kind]
    assert len(reported) == 1 and str(reported[0]['operation_id']) == operation
    assert reported[0]['durable_status'] in ('verified', 'done')
    assert state['remaining_steps'] == 1
    if kind == 'refinement':
        assert state['refinement_operation_ids'] == [operation]
        assert state['roots']['remainder_root_ids'] == state['roots']['painted_root_ids']
    else:
        assert state['allocation_operation_id'] == operation
        assert set(state['allocated_root_ids']) == set(map(str, publication['allocation_roots']))
        assert set(state['roots']['painted_root_ids']).isdisjoint(state['roots']['remainder_root_ids'])
    assert state['pending_voxels'] == 0
    assert state['applied_operation_ids'] == []
    return operation


def require_manual_interleaving(response, state, remainder, fragment, other):
    """Success and query retain witness roles despite an intervening edit."""
    require_manual_state(response, state, 'erase')
    roots = state['roots']
    remainder, fragment, other = str(remainder), str(fragment), str(other)
    assert remainder in roots['remainder_root_ids'] and remainder not in roots['other_successor_root_ids']
    assert fragment in roots['painted_root_ids'] and fragment not in roots['remainder_root_ids']
    assert other in roots['other_successor_root_ids'] and other not in roots['remainder_root_ids']
    assert other not in roots['painted_root_ids']
    assert response['target_root_id'] == remainder
    assert state['remainders'][0]['root_id'] == remainder


def require_seam_location(refusal, face_vox, resolution):
    locations = np.asarray(refusal["paint_refusal"]["locations_nm"], float).reshape(-1, 3)
    offsets = locations / np.asarray(resolution, float) - (np.asarray(face_vox, float) + .5)
    assert np.any(np.all(np.abs(offsets) <= 1, axis=1)), (locations.tolist(), face_vox)


class PaintVerifier(Verifier):
    def __init__(self, destination):
        super().__init__(destination)
        assert self.spec["supervoxel_split"].get("paint", {}).get("enabled") is True
        self.compose = ["docker", "compose", "--project-name", self.spec["project_name"],
                        "--project-directory", str(self.dest), "--env-file", str(self.dest / ".env"),
                        "-f", str(self.dest / "compose.yml")]
        expected = json.loads((Path(self.spec["source_dir"]) / "expected.json").read_text())
        self.geometry = expected["paint_geometry"]
        self.grow_geometry = expected["grow_geometry"]
        self.paint_dir = self.dest / "data/supervoxel_splits/paint"
        self.report_path = self.folder / ("paint-report-" + self.run_id + ".json")
        self.report = {"passed": False, "project": self.spec["project_name"], "graph": self.spec["graph_id"],
                       "run_id": self.run_id, "candidate_sha256": self.candidate,
                       "cases": {key: {"description": value, "status": "pending"} for key, value in CASES.items()}}

    def candidate_hashes(self):
        result = super().candidate_hashes()
        source = Path(__file__).resolve().parent
        for name in ("supervoxel_paint.py", "supervoxel_paint_service.py", "supervoxel_paint_history.py",
                     "supervoxel_manual_service.py", "supervoxel_manual_projection.py",
                     "supervoxel_manual_planning.py", "supervoxel_manual_state.py", "supervoxel_manual_view.py",
                     "supervoxel_grow.py"):
            expected = hashlib.sha256((source / name).read_bytes()).hexdigest()
            assert hashlib.sha256((self.dest / "scripts" / name).read_bytes()).hexdigest() == expected, name
            result[name] = expected
        result["verify_supervoxel_paint.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return result

    def paint_probe(self, action, **values):
        request = {"action": action, "project": self.spec["project_name"], **values}
        # Verifiers run on the host and are deliberately not deployed as service
        # modules. Supply the base helper module in-memory with this probe.
        base_source = Path(__file__).with_name("verify_supervoxel_split.py").read_text()
        source = ("import sys, types\nsys.path.insert(0, '/workspace/scripts')\n"
                  "_base = types.ModuleType('verify_supervoxel_split')\n"
                  "_base.__file__ = '/workspace/scripts/verify_supervoxel_split.py'\n"
                  "exec(" + repr(base_source) + ", _base.__dict__)\n"
                  "sys.modules['verify_supervoxel_split'] = _base\n"
                  "__name__ = 'paint_internal'\n" + Path(__file__).read_text())
        source += "\n_internal(" + repr(request) + ")\n"
        path = self.folder / (self.name("paint-" + action) + ".log")
        output = path.open("w")
        process = subprocess.Popen(self.compose + ["exec", "-T", "pcg", "python", "-"],
                                   stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT)
        process.stdin.write(source.encode())
        process.stdin.close()
        return PaintProbe(process, output, path).finish()

    def body(self, name="multi", **kwargs):
        return paint_body(self.geometry[name], self.spec["resolution_nm_xyz"], **kwargs)

    def records(self):
        return {value["request_id"]: value for path in self.paint_dir.rglob("*.json")
                if path.is_file() and not path.name.startswith(".")
                for value in [json.loads(path.read_text())]}

    def one_record(self, before):
        added = set(self.records()) - set(before)
        assert len(added) == 1, ("Expected one new paint record", added)
        return self.records()[added.pop()]

    @contextmanager
    def limits(self, **values):
        self.set_fault("paint_options", action="none", paint_limits=values)
        try:
            yield
        finally:
            self.clear_fault()

    def split_paint(self, body=None, *, expected=200):
        return self.post("/split", self.body() if body is None else body, expected=expected)

    def separated(self, name="multi", *, expected=True):
        geometry = self.geometry[name]
        return self.separated_points(geometry["sources_vox"], geometry["sinks_vox"], expected=expected)

    def separated_points(self, source_points, sink_points, *, expected=True):
        source = self.at_points(source_points)
        sink = self.at_points(sink_points)
        actual = not ({value["root"] for value in source} & {value["root"] for value in sink})
        assert actual is expected
        return {"sources": source, "sinks": sink, "separated": actual}

    def assert_unchanged(self, snapshot, graph=None):
        result = self.probe("compare", name=snapshot["snapshot"], partition=True)
        after = self.snapshot("paint-unchanged")
        assert after["generation"] == snapshot["generation"]
        assert after["atomic_sha256"] == snapshot["atomic_sha256"]
        if graph is not None:
            assert self.paint_probe("graph_state") == graph, "Refusal persisted graph records"
        return result

    def operation(self, operation_id, roots=()):
        return self.paint_probe("operation", operation_id=int(operation_id), roots=list(roots))

    def _fault_request(self, point, *, action="raise", body=None, **values):
        before = self.records()
        self.set_fault("paint_" + point, action=action, **values)
        future = self.executor.submit(self.split_paint, body, expected=None)
        try:
            marker = self.wait_marker()
            try:
                response = future.result(timeout=300)
            except requests.RequestException as error:
                if action != "exit":
                    raise
                response = {"transport_error": str(error)}
        finally:
            self.clear_fault()
        return response, marker, self.one_record(before) if set(self.records()) - set(before) else None

    def _await_recovery(self, record):
        expires = record["start_time"] + record["deadline_seconds"] + record["lock_lifetime_seconds"] + .2
        while time.time() < expires:
            remaining = expires - time.time()
            print(f"paint recovery {record['request_id']}: waiting {remaining:.1f}s for deadline and lease", flush=True)
            time.sleep(min(remaining, 30))
        reports = self.paint_probe("recover_paint", request_id=record["request_id"])
        return self.records()[record["request_id"]], reports

    def _repair(self, operation_id, *, expected_error=None):
        result = subprocess.run([str(Path(__file__).resolve().parents[1] / "bin/cave"), "svsplit", "repair",
                                 str(self.dest), "--pcg-repair", str(operation_id)],
                                capture_output=True, text=True)
        path = self.folder / (self.name("paint-native-repair") + ".log")
        path.write_text(result.stdout + result.stderr)
        if expected_error is not None:
            assert result.returncode != 0, "Unsafe native repair unexpectedly succeeded"
            assert expected_error in path.read_text(), path.read_text()[-6000:]
            return {"operation_id": operation_id, "command_log": str(path),
                    "refused": expected_error, "returncode": result.returncode}
        assert result.returncode == 0, path.read_text()[-6000:]
        assert self.operation(operation_id)["status"] == 0
        return {"operation_id": operation_id, "command_log": str(path)}

    def _repair_report(self, record):
        result = subprocess.run([str(Path(__file__).resolve().parents[1] / "bin/cave"), "svsplit", "repair",
                                 str(self.dest)], capture_output=True, text=True)
        path = self.folder / (self.name("paint-repair-report") + ".log")
        path.write_text(result.stdout + result.stderr)
        assert result.returncode == 0, path.read_text()[-6000:]
        assert record["request_id"] in result.stdout
        reports = self.paint_probe("recover_paint", request_id=record["request_id"])
        assert len(reports) == 1 and reports[0]["state"] == record["state"]
        return {"command_log": str(path), "report": reports[0]}

    def case_pa(self):
        geometry = self.geometry["neck"]
        old_atom = self.at_points(geometry["sources_vox"])[0]["atom"]
        before = self.snapshot("paint-neck-before")
        records = self.records()
        value = self.body("neck", radius_nm=min(self.spec["resolution_nm_xyz"]) * 1.2)
        response = self.split_paint(value)
        assert response.headers["X-Cave-Supervoxels-Refined"] == "1"
        assert len(response.headers["X-Cave-Paint-Voxels"].split(",")) == 2
        operation_id = int(response.json()["operation_id"])
        assert int(response.headers["X-Cave-Paint-Record"]) == operation_id
        record = self.one_record(records)
        assert record["operation_id"] == operation_id and record["paint"] == value["paint"]
        assert record["state"] == "completed"
        assert response.headers["X-Cave-Paint-Voxels"] == ",".join(map(str, record["rasterized_counts"]))
        assert all(int(count) > 1 for count in record["rasterized_counts"]), "Neck case must paint voxel masks"
        assert len(record["refinement_operation_ids"]) == 1
        after = self.snapshot("paint-neck-after")
        previous = np.load(self.folder / (before["snapshot"] + ".npz"))
        current = np.load(self.folder / (after["snapshot"] + ".npz"))
        changed = previous["atomic"] != current["atomic"]
        assert changed.any() and not np.any(changed & (previous["atomic"] != old_atom))
        sides = self.separated("neck")
        self.saved["neck"] = (before, response.json())
        return {"operation": response.json(), "record": record, "sides": sides,
                "changed_voxels": int(changed.sum())}

    def case_pb(self):
        before = self.snapshot("paint-multi-before")
        response = self.split_paint()
        assert response.headers["X-Cave-Supervoxels-Refined"] == "0"
        assert self.snapshot("paint-multi-after")["generation"] == before["generation"]
        result = {"operation": response.json(), "sides": self.separated()}
        self.undo(response.json()["operation_id"])
        self.probe("compare", name=before["snapshot"], partition=True)
        points = self.geometry["multi"]["sources_vox"] + self.geometry["multi"]["sinks_vox"]
        geometry = {"sources_vox": points[::2], "sinks_vox": points[1::2]}
        alternating = self.split_paint(paint_body(geometry, self.spec["resolution_nm_xyz"]))
        sides = self.separated_points(geometry["sources_vox"], geometry["sinks_vox"])
        assert len({atom["root"] for atom in sides["sources"]}) == 2
        assert len({atom["root"] for atom in sides["sinks"]}) == 2
        assert alternating.headers["X-Cave-Supervoxels-Refined"] == "0"
        self.undo(alternating.json()["operation_id"])
        self.probe("compare", name=before["snapshot"], partition=True)
        result["disconnected_labels"] = {"operation": alternating.json(), "sides": sides}
        return result

    def _stray(self, name, distance):
        before, graph, records = self.snapshot("paint-stray-before"), self.paint_probe("graph_state"), self.records()
        old_logs = self.paint_probe("logs")
        with self.limits(max_cut_distance_nm=distance):
            response = self.split_paint(self.body(name), expected=400)
        refusal = require_refusal(response, "stray_cut")
        assert refusal["paint_refusal"]["locations_nm"]
        self.assert_unchanged(before, graph)
        record = self.one_record(records)
        assert record["state"] == "not_applied"
        current_logs = self.paint_probe("logs")
        attempts = {key: value for key, value in current_logs.items() if key not in old_logs}
        assert attempts and all(value["status_versions"] == [1] for value in attempts.values()), attempts
        return {"refusal": refusal, "record": record, "attempt_logs": attempts}

    def case_pc(self):
        return self._stray("multi", 1)

    def case_pc2(self):
        return self._stray("distant_contact", self.geometry["distant_contact"]["max_cut_distance_nm"])

    def case_pd(self):
        before, graph = self.snapshot("paint-seam-before"), self.paint_probe("graph_state")
        records = self.records()
        original = self.at_points(self.geometry["seam"]["sources_vox"] + self.geometry["seam"]["sinks_vox"])
        assert len({atom["root"] for atom in original}) == 1
        response = self.split_paint(self.body("seam"), expected=None)
        if response.status_code == 200:
            operation = response.json()
            operation_id = int(operation["operation_id"])
            record = self.one_record(records)
            assert record["state"] == "completed" and int(record["operation_id"]) == operation_id
            refinements = record["refinement_operation_ids"]
            assert refinements and int(response.headers["X-Cave-Supervoxels-Refined"]) == len(refinements)
            journal_root = self.dest / "data/supervoxel_splits/journal"
            journals = [json.loads((journal_root / str(item) / "journal.json").read_text()) for item in refinements]
            assert any(item["reason"] == "painted-seam" and item["state"] == "done" for item in journals)
            edges = self.paint_probe("removed_edge_evidence", operation_id=operation_id)
            expected = {tuple(sorted(map(int, edge))) for edge in record["removed_edges"]}
            actual = {tuple(sorted(map(int, edge))) for edge in edges["removed_edges"]}
            assert expected and actual == expected and len(edges["affinities"]) == len(edges["removed_edges"])
            assert all(values and all(np.isfinite(value) for value in values) for values in edges["affinities"])
            sides = self.separated("seam")
            after = self.snapshot("paint-seam-split")
            before_voxels = np.load(self.folder / (before["snapshot"] + ".npz"))["atomic"]
            after_voxels = np.load(self.folder / (after["snapshot"] + ".npz"))["atomic"]
            changed = before_voxels != after_voxels
            seam_atoms = np.asarray([atom["atom"] for atom in original], dtype=np.uint64)
            assert changed.any() and not np.any(changed & ~np.isin(before_voxels, seam_atoms))
            assert self.paint_probe("graph_state") != graph
            undo = self.undo(operation_id).json()
            self.probe("compare", name=before["snapshot"], partition=True)
            assert self.snapshot("paint-seam-undo")["atomic_sha256"] == after["atomic_sha256"]
            redo = self.redo(operation_id).json()
            self.probe("compare", name=after["snapshot"], partition=True)
            assert self.snapshot("paint-seam-redo")["atomic_sha256"] == after["atomic_sha256"]
            self.undo(redo["operation_id"])
            self.probe("compare", name=before["snapshot"], partition=True)
            return {"operation": operation, "record": record, "refinements": refinements,
                    "removed_edges": edges, "sides": sides, "undo": undo, "redo": redo}
        refusal = require_refusal(response, "seam")
        require_seam_location(refusal, self.geometry["seam"]["face_vox"], self.spec["resolution_nm_xyz"])
        self.assert_unchanged(before, graph)
        geometry = {name: self.geometry["seam"]["repaint_" + name] for name in ("sources_vox", "sinks_vox")}
        response = self.split_paint(paint_body(geometry, self.spec["resolution_nm_xyz"]))
        assert int(response.headers["X-Cave-Supervoxels-Refined"]) == 1
        atoms = self.at_points(geometry["sources_vox"] + geometry["sinks_vox"])
        assert atoms[0]["root"] != atoms[1]["root"]
        return {"refusal": refusal, "repaint": response.json()}

    def case_pd2(self):
        before, graph = self.snapshot("paint-bypass-before"), self.paint_probe("graph_state")
        value = self.body("bypass")
        value["bb_offset"] = [1, 1, 4]
        response = self.split_paint(value, expected=None)
        if response.status_code == 200:
            result = {"operation": response.json(), "sides": self.separated("bypass")}
            self.undo(response.json()["operation_id"])
        else:
            result = {"refusal": require_refusal(response, "not_certified")}
            self.assert_unchanged(before, graph)
        return result

    def case_pc3(self):
        geometry = self.geometry["fake_edge"]
        results = {}
        for where in ("far", "near"):
            points = geometry[where + "_merge_vox"]
            atoms = self.at_points(points)
            nodes = [[str(atom["atom"]), *((np.asarray(point) + .5) * self.spec["resolution_nm_xyz"]).tolist()]
                     for atom, point in zip(atoms, points)]
            merge = self.post("/merge", nodes).json()
            if where == "far":
                results[where] = self._stray("fake_edge", geometry["max_cut_distance_nm"])
                self.undo(merge["operation_id"])
            else:
                # An inactive fake edge can be reactivated without a new cell;
                # use a pristine, equivalent pair to test a near creating merge.
                near_geometry = {"sources_vox": geometry["near_sources_vox"],
                                 "sinks_vox": geometry["near_sinks_vox"]}
                with self.limits(max_cut_distance_nm=geometry["max_cut_distance_nm"]):
                    response = self.split_paint(paint_body(near_geometry, self.spec["resolution_nm_xyz"]))
                results[where] = {"operation": response.json(),
                                 "sides": self.separated_points(near_geometry["sources_vox"],
                                                                near_geometry["sinks_vox"])}
        return results

    def case_pe(self):
        variants = []
        value = self.body(); value["paint"]["sinks"] = deepcopy(value["paint"]["sources"])
        variants.append(("overlap", value, {}, None))
        value = self.body(); value["paint"]["sources"] = [{"points_nm": [[.5, .5, .5]], "radius_nm": .1}]
        variants.append(("empty_label", value, {}, None))
        value = self.body(); value["paint"]["sinks"] = self.body("neck")["paint"]["sources"]
        variants.append(("empty_label", value, {}, "After dropping the paint outside the main object"))
        value = self.body(); value["sources"] = [[1, 1, 1, 1]]
        variants.append(("limit", value, {}, "cannot be mixed"))
        for limits in ({"max_paint_voxels": 1}, {"max_box_voxels": [1, 1, 1]},
                       {"max_radius_nm": .01}, {"max_total_points": 1}):
            variants.append(("limit", self.body(), limits, next(iter(limits))))
        before, graph = self.snapshot("paint-validation-before"), self.paint_probe("graph_state")
        results = []
        for kind, value, limits, expected_error in variants:
            with self.limits(**limits):
                response = self.split_paint(value, expected=400)
                refusal = require_refusal(response, kind)
                if expected_error:
                    assert expected_error in refusal["error"], (expected_error, refusal)
                results.append(refusal)
            self.assert_unchanged(before, graph)
        return results

    def case_pf(self):
        before = self.snapshot("paint-history-before")
        response = self.split_paint()
        after = self.snapshot("paint-history-after")
        undo = self.undo(response.json()["operation_id"]).json()
        self.probe("compare", name=before["snapshot"], partition=True)
        redo = self.redo(response.json()["operation_id"]).json()
        self.probe("compare", name=after["snapshot"], partition=True)
        self.probe("compare", name=before["snapshot"], history=True)
        self.undo(redo["operation_id"])
        return {"split": response.json(), "undo": undo, "redo": redo}

    def case_ph(self):
        options = {**self.spec["supervoxel_split"]["paint"], "enabled": False}
        with self.temporary_options(paint=options):
            refusal = require_refusal(self.split_paint(expected=400), "disabled")
            source = self.at_points(self.geometry["multi"]["sources_vox"][:1])[0]
            sink = self.at_points(self.geometry["multi"]["sinks_vox"][-1:])[0]
            response = self.split(source, sink)
            self.undo(response.json()["operation_id"])
        return {"refusal": refusal, "point_split": response.json()}

    def _deadline(self, point, *, marked=False, gate=False):
        before, graph = self.snapshot("paint-deadline-before"), self.paint_probe("graph_state")
        response, marker, record = self._fault_request(point, action="pause", duration=1.2,
                                                      paint_limits={"max_seconds": 1})
        refusal = require_refusal(response, "deadline")
        self.assert_unchanged(before, graph)
        recovery = None
        if point == "binding":
            assert record is not None, "Binding deadline produced no paint record"
            assert marker.get("operation_id") is not None, "Binding deadline produced no operation id"
            assert record.get("operation_id") == marker["operation_id"], (record, marker)
            record, recovery = self._await_recovery(record)
        if marker.get("operation_id"):
            assert record is not None
            operation = self.operation(marker["operation_id"], record.get("roots", []))
            assert operation["status_versions"] == [1]
            assert not any(operation["indefinite_locks"].values())
        if marked:
            assert record is not None
            assert record["handed_to_write"] is True and record["state"] == "ambiguous"
            assert "write_calls" in record and "write_entries" in record, record
            assert record["write_calls"] == 0
            assert record["write_entries"] == int(gate)
            assert record["reason"] == ("deadline_at_persistence_gate" if gate else "deadline_after_marker")
            assert response.json()["paint_record_state"]["state"] == "ambiguous"
            report = self._repair_report(record)
            assert report["report"]["partition_equals_pre_cut"] is True
        elif record:
            assert record["state"] == "not_applied" and not record.get("handed_to_write")
        return {"refusal": refusal, "marker": marker, "record": record, "recovery": recovery}

    def case_pj(self):
        return {point: self._deadline(point) for point in ("raster", "graph_read", "solve", "check")}

    def case_pj2(self):
        return self._deadline("binding")

    def case_pj3(self):
        return self._deadline("marker", marked=True)

    def case_pj4(self):
        results = {point: self._deadline(point, marked=True, gate=True)
                   for point in ("indefinite_lock", "lock_renewal")}
        following = self.split_paint()
        self.undo(following.json()["operation_id"])
        results["following_edit"] = following.json()
        return results

    def case_pl(self):
        before, graph = self.snapshot("paint-request-limits-before"), self.paint_probe("graph_state")
        maximum = self.spec["supervoxel_split"]["paint"]["max_request_bytes"]
        response = requests.post(self.base + "/split", data=b'{"paint":{}}' + b" " * maximum,
                                 headers={"Content-Type": "application/json"}, timeout=30)
        results = [require_limit(response, "max_request_bytes")]
        self.assert_unchanged(before, graph)
        repeated = self.body()
        repeated["paint"]["sources"] *= 16
        for option, limit, value in (("max_strokes", 1, self.body()),
                                      ("max_total_points", 1, self.body()),
                                      ("max_raster_work", 33, repeated)):
            self.set_fault("paint_graph_read", action="raise", paint_limits={option: limit})
            try:
                results.append(require_limit(self.split_paint(value, expected=400), option))
                assert not self.marker.exists(), "Bound refusal reached graph read"
            finally:
                self.clear_fault()
            self.assert_unchanged(before, graph)
        # The unrepeated request must succeed at the exact same work bound;
        # otherwise the repeated-stroke test cannot establish repeat counting.
        with self.limits(max_raster_work=33):
            base = self.split_paint()
        self.separated()
        self.undo(base.json()["operation_id"])
        self.probe("compare", name=before["snapshot"], partition=True)
        results.append({"base_request_at_max_raster_work_33": base.json()})
        return results

    def case_pg(self):
        original = self.at_points(self.geometry["multi"]["sources_vox"][:1])[0]
        geometry = {"sources_vox": original["points"][:1], "sinks_vox": original["points"][1:]}
        before = self.snapshot("paint-race-refinement-before")
        bridge_source = self.at_points(self.geometry["fake_edge"]["sources_vox"][:1])[0]
        bridge_sink = self.at_points(self.geometry["fake_edge"]["near_sources_vox"][:1])[0]
        bridge_setup = self.post("/merge", [self.node(bridge_source), self.node(bridge_sink)]).json()
        self.set_fault("paint_after_refinement", action="pause")
        future = self.executor.submit(self.split_paint, paint_body(geometry, self.spec["resolution_nm_xyz"]),
                                      expected=None)
        try:
            marker = self.wait_marker()
            refined = self.snapshot("paint-race-refinement-published")
            assert refined["generation"] > before["generation"], "Race did not publish a painted refinement"
            source = self.at_points(geometry["sources_vox"])[0]
            sink = self.at_points(geometry["sinks_vox"])[0]
            merge = self.paint_probe("merge_bridge",
                atoms=[source["atom"], sink["atom"], bridge_source["atom"], bridge_sink["atom"]],
                points=[geometry["sources_vox"][0], geometry["sinks_vox"][0],
                        bridge_source["points"][0], bridge_sink["points"][0]])
            assert merge["bridge_edges"] == [[source["atom"], bridge_source["atom"]],
                                             [sink["atom"], bridge_sink["atom"]]]
        finally:
            self.clear_fault()
        response = future.result(timeout=300)
        if response.status_code == 200:
            self.separated_points(geometry["sources_vox"], geometry["sinks_vox"])
            self.undo(response.json()["operation_id"])
            outcome = response.json()
        else:
            outcome = require_refusal(response, "object_changed")
        self.undo(merge["operation_id"])
        self.undo(bridge_setup["operation_id"])
        self.probe("compare", name=before["snapshot"], partition=True)
        return {"marker": marker, "refinement_generation": refined["generation"],
                "bridge_setup": bridge_setup, "concurrent_merge": merge, "outcome": outcome}

    def case_pk(self):
        self.set_fault("paint_before_native", action="pause")
        future = self.executor.submit(self.split_paint, None, expected=None)
        try:
            marker = self.wait_marker()
            atom = self.at_points(self.geometry["multi"]["sources_vox"][:1])[0]
            refinement = self.refine(atom, grid=(2, 2, 2))
        finally:
            self.clear_fault()
        response = future.result(timeout=300)
        if response.status_code == 200:
            self.separated()
            # The base probe also checks every logged endpoint against the
            # current retired-id set, including SourceID/SinkID and edge pairs.
            log = self.probe("operation_log", operation_id=response.json()["operation_id"])
            assert "SourceID" in log and "SinkID" in log
            assert atom["atom"] not in log["SourceID"] + log["SinkID"]
            self.undo(response.json()["operation_id"])
            outcome = {"operation": response.json(), "current_endpoint_log": log}
        else:
            outcome = require_refusal(response, "object_changed")
        return {"marker": marker, "refinement": refinement, "outcome": outcome}

    def case_pi(self):
        results = {}
        baseline = self.split_paint()
        uninterrupted = self.snapshot("paint-uninterrupted-cut")
        self.undo(baseline.json()["operation_id"])
        results["uninterrupted"] = {"operation": baseline.json(), "snapshot": uninterrupted}
        # Identical later requests must never acquire the earlier request's id.
        response, marker, first = self._fault_request("before_native", action="exit",
                                                     paint_limits={"max_seconds": 2})
        self.restart()
        later = self.split_paint()
        second = self.records()[next(key for key, item in self.records().items()
                                     if item.get("operation_id") == int(later.json()["operation_id"]))]
        assert second["request_id"] != first["request_id"] and first.get("operation_id") is None
        self.undo(later.json()["operation_id"])
        results["before_native"] = {"first": first, "second": second}
        for point, expected in (("after_binding", "not_applied"),
                                ("after_mutate", "awaiting_pcg_repair"),
                                ("after_native", "completed")):
            before = self.snapshot("paint-crash-before")
            graph = self.paint_probe("graph_state") if point == "after_binding" else None
            response, marker, record = self._fault_request(point, action="exit",
                                                          paint_limits={"max_seconds": 2})
            self.restart()
            if expected != "completed":
                record, recovery = self._await_recovery(record)
            else:
                recovery = self.paint_probe("recover_paint", request_id=record["request_id"])
                record = self.records()[record["request_id"]]
            assert record["state"] == expected, record
            if expected == "not_applied":
                assert self.operation(record["operation_id"])["status_versions"] == [1]
                self.assert_unchanged(before, graph)
            elif expected == "awaiting_pcg_repair":
                operation = self.operation(record["operation_id"], record["roots"])
                assert operation["status"] == 3 and any(operation["indefinite_locks"].values())
                self._repair(record["operation_id"])
                record = self.records()[record["request_id"]]
                assert record["state"] == "completed", record
                self.separated()
                self.probe("compare", name=uninterrupted["snapshot"], partition=True)
                self.undo(record["operation_id"])
                self.probe("compare", name=before["snapshot"], partition=True)
            else:
                self.separated()
                self.undo(record["operation_id"])
            results[point] = {"marker": marker, "record": record, "recovery": recovery}
        first, _ = self._await_recovery(first)
        assert first["state"] == "not_applied" and first.get("operation_id") is None
        before = self.snapshot("paint-binding-failure-before")
        response, marker, record = self._fault_request("binding", action="raise")
        assert response.status_code == 400 and record["state"] == "not_applied"
        assert self.operation(marker["operation_id"])["status_versions"] == [1]
        self.probe("compare", name=before["snapshot"], partition=True)
        results["binding_failure"] = {"marker": marker, "record": record}
        return results

    def case_pi2(self):
        results = {}
        for point, expected in (("before_mutate", "ambiguous"), ("after_mutate", "awaiting_pcg_repair"),
                                ("before_success_mutate", "awaiting_pcg_repair")):
            before = self.snapshot("paint-write-failure-before")
            response, marker, record = self._fault_request(point, action="raise",
                                                          paint_limits={"max_seconds": 2})
            assert response.status_code >= 400
            assert record["state"] == expected and record["handed_to_write"] is True
            assert (self.paint_dir / "pending" / (record["request_id"] + ".json")).exists()
            assert response.json()["paint_record_state"]["state"] == expected
            repair_report = self._repair_report(record)
            guarded_repair, restore = None, None
            if expected == "awaiting_pcg_repair":
                # A caught native exception releases its indefinite locks.
                # Replaying that WRITE_STARTED log is therefore unsafe even
                # after its lease expires. Restore this fully written fixture
                # cut with a new ordinary locked merge instead.
                assert not any(self.operation(record["operation_id"], record["roots"])["indefinite_locks"].values())
                record, _ = self._await_recovery(record)
                graph = self.paint_probe("graph_state")
                guarded_repair = self._repair(record["operation_id"], expected_error="indefinite lock")
                assert self.paint_probe("graph_state") == graph
                self.separated()
                source = self.at_points(self.geometry["multi"]["sources_vox"][:1])[0]
                sink = self.at_points(self.geometry["multi"]["sinks_vox"][-1:])[0]
                restore = self.post("/merge", [self.node(source), self.node(sink)]).json()
            self.probe("compare", name=before["snapshot"], partition=True)
            results[point] = {"marker": marker, "record": record,
                              "response_status": response.status_code, "response_body": response.text[:3000],
                              "repair_report": repair_report, "guarded_repair": guarded_repair,
                              "restoring_native_merge": restore}
        return results

    def case_pi3(self):
        before = self.snapshot("paint-partial-baseline")
        baseline = self.split_paint()
        expected = self.snapshot("paint-partial-uninterrupted-cut")
        self.undo(baseline.json()["operation_id"])
        self.probe("compare", name=before["snapshot"], partition=True)
        response, marker, record = self._fault_request("partial_mutate", action="exit",
                                                      paint_limits={"max_seconds": 2})
        self.restart()
        record, recovery = self._await_recovery(record)
        assert record["state"] == "ambiguous" and record["handed_to_write"] is True
        operation = self.operation(record["operation_id"], record["roots"])
        assert operation["status_versions"] == [1]
        if not all(operation["latest_roots"]):
            graph = self.paint_probe("graph_state")
            repair = self._repair(record["operation_id"], expected_error="superseded recorded roots")
            assert self.paint_probe("graph_state") == graph
            retained = self.records()[record["request_id"]]
            assert retained["state"] == "ambiguous"
            return {"marker": marker, "record_before_explicit_repair": record, "recovery": recovery,
                    "guarded_repair": repair, "retained": retained, "uninterrupted": expected,
                    "reason": "Partial write superseded a recorded root; stale replay refused and fixture retained."}
        repair = self._repair(record["operation_id"])
        completed = self.records()[record["request_id"]]
        assert completed["state"] == "completed"
        assert not any(self.operation(record["operation_id"], record["roots"])["indefinite_locks"].values())
        self.probe("compare", name=expected["snapshot"], partition=True)
        self.undo(record["operation_id"])
        self.probe("compare", name=before["snapshot"], partition=True)
        return {"marker": marker, "record_before_explicit_repair": record, "recovery": recovery,
                "explicit_repair": repair, "completed": completed, "uninterrupted": expected}

    def case_pmr(self):
        """All three refusals must precede provenance and graph publication."""
        geometry = self.geometry["manual_smoke"]
        resolution = self.spec["resolution_nm_xyz"]
        before = self.snapshot("manual-refusals-before")
        graph = self.paint_probe("graph_state")
        records = self.records()
        target = self.at_points([geometry["erase_vox"]])[0]["root"]
        whole = manual_body("erase", target, geometry["erase_vox"], resolution)
        # The dedicated target is 8 x 8 x 4 voxels at [8, 8, 24] nm. This
        # radius encloses it from the recorded interior voxel.
        whole["paint"]["strokes"][0]["radius_nm"] = 100
        bad = manual_body("add", 1, geometry["target_vox"], resolution)
        disabled = manual_body("add", target, geometry["background_vox"], resolution)
        values = {}
        for name, request_body in (("whole_object", whole), ("bad_target", bad)):
            reply = self.split_paint(request_body, expected=400)
            values[name] = require_manual_refusal(reply, name)
            self.assert_unchanged(before, graph)
            assert self.records() == records, "Refusal created or changed paint provenance"
        options = {**self.spec["supervoxel_split"]["paint"], "manual_enabled": False}
        # temporary_options restarts only this verifier's guarded fixture PCG.
        with self.temporary_options(paint=options):
            # A ready worker can serve while other workers are still running
            # startup recovery. Exclude recovery across this exact comparison.
            with provenance_lock(self.paint_dir):
                after_restart = self.records()
                assert set(after_restart) == set(records), "Restart created paint provenance"
                reply = self.split_paint(disabled, expected=400)
                values["disabled"] = require_manual_refusal(reply, "disabled")
                after_request = self.records()
                changed = {key: sorted(field for field in set(after_restart.get(key, {})) |
                           set(after_request.get(key, {})) if after_restart.get(key, {}).get(field) !=
                           after_request.get(key, {}).get(field))
                           for key in set(after_restart) | set(after_request)
                           if after_restart.get(key) != after_request.get(key)}
                assert not changed, ("Disabled request changed paint provenance", changed)
            self.assert_unchanged(before, graph)
        self.assert_unchanged(before, graph)
        assert set(self.records()) == set(records), "Restart created paint provenance"
        return values

    def case_px(self):
        """A partial foreign object is carved, then merged by a fake edge."""
        resolution = self.spec['resolution_nm_xyz']
        target, claim, rest = [20, 4, 51], [5, 6, 51], [2, 3, 50]
        initial = self.at_points([target, claim, rest])
        assert initial[0]['root'] != initial[1]['root'] == initial[2]['root']
        before = self.snapshot('manual-foreign-before')
        reply = self.split_paint(manual_body('add', initial[0]['root'], claim, resolution))
        value = reply.json()
        assert len(value['operation_ids']) == 2 and len(value['no_contact_edges']) == 1
        current = self.at_points([target, claim, rest])
        assert current[0]['root'] == current[1]['root'] != current[2]['root']
        assert str(current[2]['root']) in value['remainder_root_ids']
        state = self.split_paint({'paint': {'version': 2, 'state_of': reply.headers['X-Cave-Paint-Record']}}).json()['paint_edit_state']
        require_manual_state(value, state, 'add')
        after = self.snapshot('manual-foreign-after')
        for op in reversed(value['operation_ids']):
            self.undo(op)
        self.probe('compare', name=before['snapshot'], partition=True)
        redo_ids = [self.redo(op).json()['operation_id'] for op in value['operation_ids']]
        self.probe('compare', name=after['snapshot'], partition=True)
        for op in reversed(redo_ids):
            self.undo(op)
        self.probe('compare', name=before['snapshot'], partition=True)
        return {'response': value, 'state': state}

    def case_py(self):
        """Two disconnected voxels have distinct reported fragment roots."""
        points = [[3, 4, 51], [7, 7, 52], [2, 3, 50]]
        initial = self.at_points(points)
        assert len({item['root'] for item in initial}) == 1
        before = self.snapshot('manual-two-blobs-before')
        response = self.split_paint(manual_points_body('erase', initial[0]['root'], points[:2],
                                                       self.spec['resolution_nm_xyz']))
        value = response.json()
        actual = self.at_points(points)
        assert len({item['root'] for item in actual}) == 3
        assert set(value['fragment_root_ids']) == {str(actual[0]['root']), str(actual[1]['root'])}
        assert str(actual[2]['root']) in value['remainder_root_ids']
        after = self.snapshot('manual-two-blobs-after')
        before_atomic = np.load(self.folder / (before['snapshot'] + '.npz'))['atomic']
        after_atomic = np.load(self.folder / (after['snapshot'] + '.npz'))['atomic']
        assert np.all(after_atomic[before_atomic != 0] != 0)
        assert len(value['operation_ids']) == 1
        self.undo(value['operation_ids'][0])
        self.probe('compare', name=before['snapshot'], partition=True)
        return {'response': value, 'points': actual}

    def case_pz(self):
        """Two zero voxels straddle a graph chunk face and join the target."""
        from verify_supervoxel_split import _canonical
        target, points = [20, 7, 51], [[31, 7, 51], [32, 7, 51]]
        before = self.snapshot('manual-cross-chunk-before')
        atomic = np.load(self.folder / (before['snapshot'] + '.npz'))['atomic']
        assert all(atomic[tuple(p)] == 0 for p in points)
        root = self.at_points([target])[0]['root']
        response = self.split_paint(manual_points_body('add', root, points, self.spec['resolution_nm_xyz']))
        value = response.json()
        assert len(value['operation_ids']) == 2 and len(value['no_contact_edges']) == 1
        current = self.at_points([target] + points)
        assert len({item['root'] for item in current}) == 1
        after = self.snapshot('manual-cross-chunk-after')
        changed = np.load(self.folder / (after['snapshot'] + '.npz'))['atomic']
        mask = atomic != changed
        assert int(mask.sum()) == 2 and all(mask[tuple(p)] for p in points)
        for op in reversed(value['operation_ids']):
            self.undo(op)
        undo = self.snapshot('manual-cross-chunk-undo')
        old = np.load(self.folder / (before['snapshot'] + '.npz'))
        restored = np.load(self.folder / (undo['snapshot'] + '.npz'))
        assert np.array_equal(restored['atomic'], changed)
        foreground = atomic != 0
        assert np.array_equal(_canonical(old['root_image'][foreground]), _canonical(restored['root_image'][foreground]))
        assert len({item['root'] for item in self.at_points([target] + points)}) == 3
        redo_ids = [self.redo(op).json()['operation_id'] for op in value['operation_ids']]
        self.probe('compare', name=after['snapshot'], partition=True)
        for op in reversed(redo_ids):
            self.undo(op)
        return {'response': value, 'after_undo': undo}

    def _manual_mesh_bounds(self, root, snapshot):
        """Require a nonempty viewer mesh matching this root's voxel bounds."""
        import DracoPy
        root = str(root)
        resolution = np.asarray(self.spec['resolution_nm_xyz'], float)
        roots = np.load(self.folder / (snapshot['snapshot'] + '.npz'))['root_image']
        positions = np.argwhere(roots == np.uint64(root))
        assert len(positions), root
        expected_low = positions.min(axis=0) * resolution
        expected_high = (positions.max(axis=0) + 1) * resolution
        origin = self.spec['local_url'].rstrip('/')
        manifest = requests.get(origin + '/meshing/api/v1/table/' + self.spec['graph_id'] +
                                '/manifest/' + root + ':0', timeout=180)
        assert manifest.status_code == 200, (manifest.status_code, manifest.text[:3000])
        fragments = manifest.json()['fragments']
        assert fragments, root
        arrays, faces = [], 0
        for fragment in fragments:
            payload = requests.get(origin + '/data/meshes/' + fragment, timeout=60)
            assert payload.status_code == 200 and payload.content, (payload.status_code, fragment)
            mesh = DracoPy.decode(payload.content)
            vertices = np.asarray(mesh.points)
            assert len(vertices) and len(mesh.faces) and np.all(np.isfinite(vertices))
            arrays.append(vertices)
            faces += len(mesh.faces)
        points = np.concatenate(arrays)
        low, high = points.min(axis=0), points.max(axis=0)
        assert np.all(np.abs(low - expected_low) <= resolution + .01), (low, expected_low)
        assert np.all(np.abs(high - expected_high) <= resolution + .01), (high, expected_high)
        return {'root': root, 'fragments': fragments, 'vertices': len(points), 'faces': faces,
                'bounds_nm': [low.tolist(), high.tolist()],
                'voxel_bounds_nm': [expected_low.tolist(), expected_high.tolist()]}

    def case_panchor(self):
        """Erase a plane through the anchor; follow a witnessed remainder."""
        resolution = np.asarray(self.spec['resolution_nm_xyz'], float)
        anchor = [21, 19, 51]
        left, right = [19, 17, 50], [24, 17, 50]
        prior = self.at_points([anchor, left, right])
        assert len({item['root'] for item in prior}) == 1
        before = self.snapshot('manual-anchor-before')
        points = [[21, y, z] for z in range(50, 54) for y in range(16, 24)]
        body = manual_points_body('erase', prior[0]['root'], points, resolution)
        body['paint']['anchor_nm'] = ((np.asarray(anchor) + .5) * resolution).tolist()
        response = self.split_paint(body)
        value = response.json()
        current = self.at_points([anchor, left, right])
        assert len({item['root'] for item in current}) == 3
        assert str(current[0]['root']) in value['fragment_root_ids']
        assert set(value['remainder_root_ids']) == {str(current[1]['root']), str(current[2]['root'])}
        assert value['target_root_id'] is None
        record = response.headers['X-Cave-Paint-Record']
        state = self.split_paint({'paint': {'version': 2, 'state_of': record}}).json()['paint_edit_state']
        require_manual_state(value, state, 'erase')
        selected = value['remainders'][0]
        assert selected['root_id'] in value['remainder_root_ids']
        point_nm = np.asarray(selected['point_nm'], float)
        voxel = np.floor(point_nm / resolution).astype(int).tolist()
        assert str(self.at_points([voxel])[0]['root']) == selected['root_id']
        lookup = self.post('/supervoxel_lookup', [[selected['root_id'], *point_nm.tolist()]]).json()
        assert len(lookup) == 1 and str(lookup[0]) == str(self.at_points([voxel])[0]['atom'])
        after = self.snapshot('manual-anchor-after')
        after_atomic = np.load(self.folder / (after['snapshot'] + '.npz'))['atomic']
        before_atomic = np.load(self.folder / (before['snapshot'] + '.npz'))['atomic']
        meshes = [self._manual_mesh_bounds(item['root'], after) for item in current]
        assert np.all(after_atomic[before_atomic != 0] != 0)
        assert len(value['operation_ids']) == 1
        self.undo(value['operation_ids'][0])
        self.probe('compare', name=before['snapshot'], partition=True)
        return {'response': value, 'anchor_root': str(current[0]['root']),
                'selected_remainder': selected, 'lookup_atom': str(lookup[0]), 'meshes': meshes}

    def case_ps(self):
        """Two independent manual edits serialize through the request lock."""
        import fcntl
        import threading
        geometry = self.geometry['manual_smoke']
        resolution = self.spec['resolution_nm_xyz']
        points = [geometry['erase_vox'], geometry['target_vox']]
        original = self.at_points(points)
        assert original[0]['root'] != original[1]['root']
        before = self.snapshot('manual-serial-before')
        previous = set(self.records())
        started = threading.Event()
        self.set_fault('manual_before_response', action='pause')
        first = self.executor.submit(self.split_paint,
            manual_body('erase', original[0]['root'], points[0], resolution), expected=None)
        second = None
        try:
            marker = self.wait_marker()
            first_record = str(marker['record'])
            assert set(self.records()) - previous == {first_record}
            # The verifier process is independent of the PCG worker. A failed
            # nonblocking acquisition shows that the worker holds this lock.
            lock_path = self.paint_dir / '.lock'
            descriptor = os.open(lock_path, os.O_RDWR | os.O_NOFOLLOW)
            try:
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
                    raise AssertionError('Paused edit did not hold paint request lock')
            finally:
                os.close(descriptor)
            def submit_second():
                started.set()
                return self.split_paint(manual_body('erase', original[1]['root'], points[1], resolution),
                                        expected=None)
            second = self.executor.submit(submit_second)
            assert started.wait(5), 'Second request did not start'
            time.sleep(1)
            assert not first.done() and not second.done(), 'An edit completed while the first held the lock'
            assert set(self.records()) - previous == {first_record}, 'Second edit wrote a record while first held lock'
            # Verify that the service can answer another request during this
            # interval, rather than inferring serialization from a dead server.
            current = self.at_points(points)
            assert current[0]['root'] != current[1]['root']
            assert not second.done(), 'Second edit completed while the first held the lock'
        finally:
            self.clear_fault()
        assert second is not None
        one, two = first.result(timeout=300), second.result(timeout=300)
        assert one.status_code == two.status_code == 200, (one.status_code, one.text, two.status_code, two.text)
        assert one.headers['X-Cave-Paint-Record'] == first_record
        second_record = two.headers['X-Cave-Paint-Record']
        assert second_record != first_record
        assert set(self.records()) - previous == {first_record, second_record}
        results = [one.json(), two.json()]
        assert all(len(value['operation_ids']) == 1 for value in results)
        for value in reversed(results):
            self.undo(value['operation_ids'][0])
        self.probe('compare', name=before['snapshot'], partition=True)
        return {'first_record': first_record, 'second_record': second_record,
                'first_operation': results[0]['operation_ids'][0],
                'second_operation': results[1]['operation_ids'][0],
                'lock_held_and_second_pending': True}

    def case_pr(self):
        """Reject adoption when another edit changes a freshly split claim."""
        target, claim, rest = [20, 4, 51], [5, 6, 51], [2, 3, 50]
        unrelated = self.geometry['fake_edge']['sources_vox'][0]
        points = [target, claim, rest, unrelated]
        initial = self.at_points(points)
        assert initial[0]['root'] != initial[1]['root'] == initial[2]['root']
        assert initial[3]['root'] not in {initial[0]['root'], initial[1]['root']}
        self.set_fault('manual_native_committed', action='pause')
        future = self.executor.submit(self.split_paint,
            manual_body('add', initial[0]['root'], claim, self.spec['resolution_nm_xyz']), expected=None)
        try:
            marker = self.wait_marker()
            assert marker['step'].startswith('split-'), marker
            after_split = self.at_points(points)
            assert after_split[1]['root'] != after_split[2]['root']
            assert len({after_split[i]['root'] for i in (0, 1, 3)}) == 3
            before_interleave = self.snapshot('manual-node-race-split')
            native = self.post('/merge', [self.node(after_split[1]), self.node(after_split[3])]).json()
            interleaved = self.at_points(points)
            assert interleaved[1]['root'] == interleaved[3]['root'] != interleaved[0]['root']
        finally:
            self.clear_fault()
        response = future.result(timeout=300)
        refusal = require_refusal(response, 'object_changed')
        state = response.json()['paint_edit_state']
        assert state['record'] == marker['record']
        assert state['applied_operation_ids'] == [str(marker['operation_id'])]
        assert not state['ambiguous_operation_ids']
        assert str(interleaved[1]['root']) in state['roots']['painted_root_ids']
        current = self.at_points(points)
        assert current[0]['root'] != current[1]['root'] == current[3]['root']
        readback = self.split_paint({'paint': {'version': 2, 'state_of': state['record']}}).json()['paint_edit_state']
        assert readback['roots'] == state['roots']
        assert readback['applied_operation_ids'] == state['applied_operation_ids']
        # Another edit intervened, so native undo can succeed or be refused.
        # Undo the manual operation before undoing the concurrent operation so
        # the former is tested against the actual interleaved graph.
        undos = []
        for operation in (marker['operation_id'], native['operation_id']):
            reply = self.undo(operation, expected=None)
            assert reply.ok or 400 <= reply.status_code < 500, (reply.status_code, reply.text)
            undos.append({'operation_id': str(operation), 'status': reply.status_code})
        after_undo = self.snapshot('manual-node-race-undo')
        assert after_undo['atomic_sha256'] == before_interleave['atomic_sha256']
        resolved = self.at_points(points)
        assert all(int(item['root']) != 0 for item in resolved)
        return {'marker': marker, 'refusal': refusal, 'state': state,
                'concurrent_operation': native['operation_id'], 'undo_outcomes': undos,
                'resolved_roots': [str(item['root']) for item in resolved]}

    def case_pwholepartial(self):
        """Erase one whole atom and one voxel of a second atom together."""
        resolution = self.spec['resolution_nm_xyz']
        anchor = [3, 8, 53]
        original = self.at_points([anchor])[0]
        # Prepare a singleton by a normal manual erase and undo. Refinement is
        # deliberately persistent, while the native undo restores membership.
        preparation = self.snapshot('manual-whole-partial-preparation-before')
        reply = self.split_paint(manual_body('erase', original['root'], anchor, resolution))
        prepared = reply.json()
        assert len(prepared['operation_ids']) == 1
        self.undo(prepared['operation_ids'][0])
        self.probe('compare', name=preparation['snapshot'], partition=True)
        before = self.snapshot('manual-whole-partial-before')
        old = np.load(self.folder / (before['snapshot'] + '.npz'))
        atom, roots = old['atomic'], old['root_image']
        whole = int(atom[tuple(anchor)])
        target = int(roots[tuple(anchor)])
        assert target != 0 and np.count_nonzero(atom == whole) == 1
        # Pick one voxel of another non-singleton atom in the same root, far
        # from the singleton. The entire volume is inspected, not sampled.
        candidates = []
        for atom_id in np.unique(atom[roots == target]):
            positions = np.argwhere((atom == atom_id) & (roots == target))
            if int(atom_id) != whole and len(positions) > 1:
                for xyz in positions:
                    if np.abs(xyz - anchor).sum() >= 4:
                        candidates.append((len(positions), int(atom_id), xyz.tolist()))
        assert candidates, 'No separate partial atom remains in target'
        _, partial_atom, partial = max(candidates, key=lambda item: (item[0], item[1], item[2]))
        points = [anchor, partial]
        initial = self.at_points(points)
        assert initial[0]['atom'] == whole and initial[1]['atom'] == partial_atom
        assert initial[0]['root'] == initial[1]['root'] == target
        response = self.split_paint(manual_points_body('erase', target, points, resolution))
        value = response.json()
        assert len(value['operation_ids']) == 1 and int(value['refined']) >= 1
        current = self.at_points(points)
        fragments = set(value['fragment_root_ids'])
        assert all(str(item['root']) in fragments for item in current)
        after = self.snapshot('manual-whole-partial-after')
        now = np.load(self.folder / (after['snapshot'] + '.npz'))
        painted = np.zeros(atom.shape, dtype=bool)
        for xyz in points:
            painted[tuple(xyz)] = True
        assert np.array_equal(np.isin(now['root_image'], np.asarray(list(fragments), np.uint64)), painted)
        remainder_ids = np.asarray(value['remainder_root_ids'], np.uint64)
        assert len(remainder_ids)
        assert np.all(np.isin(now['root_image'][(roots == target) & ~painted], remainder_ids))
        assert np.array_equal(now['root_image'][roots != target], roots[roots != target])
        changed = now['atomic'] != atom
        assert changed.any() and np.all(atom[changed] == partial_atom)
        assert int(now['atomic'][tuple(anchor)]) == whole
        assert np.all(now['atomic'][atom != 0] != 0)
        self.undo(value['operation_ids'][0])
        self.probe('compare', name=before['snapshot'], partition=True)
        return {'response': value, 'whole_atom': str(whole), 'partial_atom': str(partial_atom),
                'painted_voxels': points}

    def case_pforeignbisect(self):
        """Claim a full plane from a foreign object, leaving two remainders."""
        target, left, right = [20, 5, 51], [3, 3, 50], [8, 3, 50]
        points = [[5, y, z] for y in range(2, 10) for z in range(50, 54)]
        # Grow a one-voxel background bridge from the target to the plane's
        # y=2 face. Undoing this preparatory add leaves allocated background
        # objects, so the final restoration check compares original foreground.
        from verify_supervoxel_split import _canonical
        pre_bridge = self.snapshot('manual-foreign-bisect-pre-bridge')
        pre_data = np.load(self.folder / (pre_bridge['snapshot'] + '.npz'))
        bridge = [[x, 1, 51] for x in range(5, 21)]
        assert all(pre_data['atomic'][tuple(xyz)] == 0 for xyz in bridge)
        target_before = self.at_points([target])[0]['root']
        prep_reply = self.split_paint(manual_points_body('add', target_before, bridge,
                                                          self.spec['resolution_nm_xyz']))
        prep = prep_reply.json()
        assert prep['operation_ids'] and not prep['no_contact_edges']
        assert len({item['root'] for item in self.at_points([target] + bridge)}) == 1
        initial = self.at_points([target, left, right] + points)
        target_root, foreign = initial[0]['root'], initial[1]['root']
        assert target_root != foreign and all(item['root'] == foreign for item in initial[1:])
        before = self.snapshot('manual-foreign-bisect-before')
        old = np.load(self.folder / (before['snapshot'] + '.npz'))
        roots, atom = old['root_image'], old['atomic']
        foreign_mask = np.zeros(atom.shape, dtype=bool)
        foreign_mask[2:10, 2:10, 50:54] = True
        assert np.array_equal(roots == foreign, foreign_mask), 'Foreign target geometry changed'
        target_mask = roots == target_root
        painted = np.zeros(atom.shape, dtype=bool)
        for xyz in points:
            painted[tuple(xyz)] = True
        assert int(painted.sum()) == 32 and np.all(foreign_mask[painted])
        response = self.split_paint(manual_points_body('add', target_root, points,
                                                       self.spec['resolution_nm_xyz']))
        value = response.json()
        # One split and one merge: all claimed pieces share one split root.
        assert len(value['operation_ids']) == 2 and not value['no_contact_edges'], value
        actual = self.at_points([target, left, right] + points)
        grown, first, second = (actual[i]['root'] for i in range(3))
        assert len({grown, first, second}) == 3
        assert all(item['root'] == grown for item in actual[3:])
        assert set(value['remainder_root_ids']) == {str(first), str(second)}
        assert str(grown) == value['target_root_id']
        after = self.snapshot('manual-foreign-bisect-after')
        now = np.load(self.folder / (after['snapshot'] + '.npz'))
        assert np.array_equal(now['root_image'] == grown, target_mask | painted)
        low = foreign_mask.copy()
        low[5:, :, :] = False
        high = foreign_mask.copy()
        high[:6, :, :] = False
        assert np.array_equal(now['root_image'] == first, low)
        assert np.array_equal(now['root_image'] == second, high)
        untouched = ~(foreign_mask | target_mask)
        assert np.array_equal(now['root_image'][untouched], roots[untouched])
        assert np.all(now['atomic'][atom != 0] != 0)
        state = self.split_paint({'paint': {'version': 2, 'state_of':
                                response.headers['X-Cave-Paint-Record']}}).json()['paint_edit_state']
        require_manual_state(value, state, 'add')
        for operation in reversed(value['operation_ids']):
            self.undo(operation)
        self.probe('compare', name=before['snapshot'], partition=True)
        for operation in reversed(prep['operation_ids']):
            self.undo(operation)
        final = self.snapshot('manual-foreign-bisect-after-bridge-undo')
        final_data = np.load(self.folder / (final['snapshot'] + '.npz'))
        foreground = pre_data['atomic'] != 0
        assert np.array_equal(_canonical(pre_data['root_image'][foreground]),
                              _canonical(final_data['root_image'][foreground]))
        assert np.all(final_data['atomic'][tuple(np.asarray(bridge).T)] != 0)
        return {'response': value, 'state': state, 'painted_voxels': points,
                'preparatory_bridge_operations': prep['operation_ids']}

    def case_perasefailure(self):
        """A post-split failure keeps an erased anchor off both remainders."""
        resolution = np.asarray(self.spec['resolution_nm_xyz'], float)
        anchor, left, right = [5, 5, 51], [3, 3, 50], [8, 3, 50]
        original = self.at_points([anchor, left, right])
        assert len({item['root'] for item in original}) == 1
        before = self.snapshot('manual-bisect-failure-before')
        points = [[5, y, z] for z in range(50, 54) for y in range(2, 10)]
        body = manual_points_body('erase', original[0]['root'], points, resolution)
        body['paint']['anchor_nm'] = ((np.asarray(anchor) + .5) * resolution).tolist()
        self.set_fault('manual_native_committed', action='raise')
        future = self.executor.submit(self.split_paint, body, expected=None)
        try:
            marker = self.wait_marker()
            response = future.result(timeout=300)
        finally:
            self.clear_fault()
        assert response.status_code >= 400, (response.status_code, response.text)
        state = response.json()['paint_edit_state']
        assert state['record'] == str(marker['record'])
        assert marker['step'] == 'split-target'
        assert state['failed_step'] == 'split-target'
        assert state['applied_operation_ids'] == [str(marker['operation_id'])]
        assert not state['ambiguous_operation_ids']
        current = self.at_points([anchor, left, right])
        fragment, remainder_a, remainder_b = (str(item['root']) for item in current)
        assert len({fragment, remainder_a, remainder_b}) == 3
        assert set(state['roots']['painted_root_ids']) == {fragment}
        assert set(state['roots']['remainder_root_ids']) == {remainder_a, remainder_b}
        assert fragment not in state['roots']['remainder_root_ids']
        assert {entry['root_id'] for entry in state['remainders']} == {remainder_a, remainder_b}
        # The documented rule cannot follow the erased anchor. It falls back
        # to the first witness entry; every point must resolve to its own root.
        selected = state['remainders'][0]
        assert selected['root_id'] != fragment
        for entry in state['remainders']:
            point = np.floor(np.asarray(entry['point_nm'], float) / resolution).astype(int).tolist()
            assert str(self.at_points([point])[0]['root']) == entry['root_id']
        query = self.split_paint({'paint': {'version': 2, 'state_of': state['record']}}).json()['paint_edit_state']
        assert query['roots'] == state['roots'] and query['remainders'] == state['remainders']
        assert query['applied_operation_ids'] == state['applied_operation_ids']
        after = self.snapshot('manual-bisect-failure-after')
        old = np.load(self.folder / (before['snapshot'] + '.npz'))['atomic']
        new = np.load(self.folder / (after['snapshot'] + '.npz'))['atomic']
        assert np.all(new[old != 0] != 0)
        self.undo(state['applied_operation_ids'][0])
        self.probe('compare', name=before['snapshot'], partition=True)
        return {'marker': marker, 'state': state, 'anchor_root': fragment,
                'selected_remainder': selected, 'response_status': response.status_code}

    def case_ppresplitfailure(self):
        """A publication failure reports witnesses before either native split."""
        resolution = self.spec['resolution_nm_xyz']
        target_point, foreign_point = [20, 4, 51], [2, 3, 50]
        target, foreign = self.at_points([target_point, foreign_point])
        assert target['root'] != foreign['root']
        results = []
        for mode, expected_root in (('erase', target['root']), ('add', target['root'])):
            before = self.snapshot('manual-presplit-' + mode + '-before')
            old = np.load(self.folder / (before['snapshot'] + '.npz'))
            root_image, atomic = old['root_image'], old['atomic']
            painted_root = expected_root if mode == 'erase' else foreign['root']
            # Select a voxel inside a non-singleton atom so an exact-mask
            # refinement definitely reaches the verified publication fault.
            candidates = []
            for atom in np.unique(atomic[root_image == painted_root]):
                positions = np.argwhere((atomic == atom) & (root_image == painted_root))
                if int(atom) and len(positions) > 1:
                    candidates.append((len(positions), int(atom), positions[0].tolist()))
            assert candidates, ('No partially paintable atom', mode)
            _, _, painted = max(candidates)
            previous = self.records()
            self.set_fault('verified', action='raise_once')
            future = self.executor.submit(self.split_paint,
                manual_body(mode, expected_root, painted, resolution), expected=None)
            try:
                marker = self.wait_marker()
                response = future.result(timeout=300)
            finally:
                self.clear_fault()
            assert response.status_code >= 400, (response.status_code, response.text)
            state = response.json()['paint_edit_state']
            record = self.one_record(previous)
            assert state['record'] == record['request_id'] and state['failed_step'] == 'refinement'
            assert state['refinement_operation_ids'] == [str(marker['operation_id'])]
            assert not state['applied_operation_ids'] and not state['ambiguous_operation_ids']
            assert state['pending_voxels'] == 0
            assert state['roots']['remainder_root_ids'] == [str(expected_root)]
            assert len(state['remainders']) == 1 and state['remainders'][0]['root_id'] == str(expected_root)
            if mode == 'erase':
                assert state['roots']['painted_root_ids'] == [str(expected_root)]
            else:
                assert state['roots']['painted_root_ids'] == [str(foreign['root'])]
                assert state['roots']['foreign_remainder_root_ids'] == [str(foreign['root'])]
                witnesses = record['foreign_witnesses']
                assert witnesses and all(str(item['root']) == str(foreign['root'])
                                         for item in self.at_points(witnesses))
            assert self.at_points([painted])[0]['root'] == painted_root
            self.probe('compare', name=before['snapshot'], partition=True)
            self.restart()
            query = self.split_paint({'paint': {'version': 2, 'state_of': state['record']}}).json()['paint_edit_state']
            assert query['roots'] == state['roots'] and query['remainders'] == state['remainders']
            assert query['refinement_operation_ids'] == state['refinement_operation_ids']
            assert query['applied_operation_ids'] == []
            results.append({'mode': mode, 'marker': marker, 'state': state,
                            'response_status': response.status_code})
        return {'failures': results}

    def case_pstateerror(self):
        """Retry state after the failure response cannot read edit state."""
        resolution = np.asarray(self.spec['resolution_nm_xyz'], float)
        anchor, left, right = [5, 5, 51], [3, 3, 50], [8, 3, 50]
        original = self.at_points([anchor, left, right])
        assert len({item['root'] for item in original}) == 1
        before = self.snapshot('manual-state-error-before')
        points = [[5, y, z] for z in range(50, 54) for y in range(2, 10)]
        body = manual_points_body('erase', original[0]['root'], points, resolution)
        body['paint']['anchor_nm'] = ((np.asarray(anchor) + .5) * resolution).tolist()
        self.set_fault('manual_state_error_test', action='raise')
        try:
            response = self.split_paint(body, expected=None)
            marker = self.wait_marker()
        finally:
            self.clear_fault()
        assert response.status_code == 500, (response.status_code, response.text)
        error_state = response.json()['paint_edit_state']
        assert set(error_state) == {'record', 'state_error'} and error_state['state_error']
        assert str(marker['record']) == error_state['record']
        retry = self.split_paint({'paint': {'version': 2, 'state_of': error_state['record']}})
        state = retry.json()['paint_edit_state']
        assert state['record'] == error_state['record'] and state['failed_step'] == 'split-target'
        assert len(state['applied_operation_ids']) == 1 and not state['ambiguous_operation_ids']
        current = self.at_points([anchor, left, right])
        fragment, remainder_a, remainder_b = (str(item['root']) for item in current)
        assert len({fragment, remainder_a, remainder_b}) == 3
        assert set(state['roots']['painted_root_ids']) == {fragment}
        assert set(state['roots']['remainder_root_ids']) == {remainder_a, remainder_b}
        assert {entry['root_id'] for entry in state['remainders']} == {remainder_a, remainder_b}
        assert state['remainders'][0]['root_id'] != fragment
        for entry in state['remainders']:
            xyz = np.floor(np.asarray(entry['point_nm'], float) / resolution).astype(int).tolist()
            assert str(self.at_points([xyz])[0]['root']) == entry['root_id']
        after = self.snapshot('manual-state-error-after')
        old = np.load(self.folder / (before['snapshot'] + '.npz'))['atomic']
        new = np.load(self.folder / (after['snapshot'] + '.npz'))['atomic']
        assert np.all(new[old != 0] != 0)
        self.undo(state['applied_operation_ids'][0])
        self.probe('compare', name=before['snapshot'], partition=True)
        return {'error_state': error_state, 'retry_state': state,
                'response_status': response.status_code}

    def case_pnc(self):
        """A killed worker leaves the committed native ID recoverable and undoable."""
        point, rest = [6, 4, 52], [2, 3, 50]
        root = self.at_points([point])[0]['root']
        before = self.snapshot('manual-native-crash-before')
        previous = self.records()
        self.set_fault('manual_native_committed', action='exit')
        future = self.executor.submit(self.split_paint,
            manual_body('erase', root, point, self.spec['resolution_nm_xyz']), expected=None)
        try:
            marker = self.wait_marker()
            try:
                response = future.result(timeout=300)
                assert response.status_code >= 500, (response.status_code, response.text)
            except requests.RequestException:
                pass
        finally:
            self.clear_fault()
        record = self.one_record(previous)
        op = str(marker['operation_id'])
        step = next(item for item in record['steps'] if item.get('operation_id') == op)
        assert step['kind'] == 'split' and 'result' not in step
        self.restart()
        state = self.split_paint({'paint': {'version': 2, 'state_of': record['request_id']}}).json()['paint_edit_state']
        assert state['applied_operation_ids'] == [op] and not state['ambiguous_operation_ids']
        assert self.at_points([point, rest])[0]['root'] != self.at_points([point, rest])[1]['root']
        self.undo(op)
        self.probe('compare', name=before['snapshot'], partition=True)
        return {'marker': marker, 'state': state}

    def case_pp(self):
        """A failed two-merge add reports the applied and pending components."""
        from verify_supervoxel_split import _canonical
        target, painted = [20, 8, 51], [[28, 8, 51], [37, 8, 51]]
        before = self.snapshot('manual-partial-merge-before')
        source = np.load(self.folder / (before['snapshot'] + '.npz'))
        assert all(source['atomic'][tuple(p)] == 0 for p in painted)
        root = self.at_points([target])[0]['root']
        self.set_fault('manual_merge_recorded', action='raise')
        future = self.executor.submit(self.split_paint,
            manual_points_body('add', root, painted, self.spec['resolution_nm_xyz']), expected=None)
        try:
            marker = self.wait_marker()
            response = future.result(timeout=300)
        finally:
            self.clear_fault()
        assert response.status_code >= 400, (response.status_code, response.text)
        state = response.json()['paint_edit_state']
        assert state['applied_operation_ids'] == [str(marker['operation_id'])]
        current = self.at_points([target] + painted)
        target_root = str(current[0]['root'])
        painted_roots = {str(item['root']) for item in current[1:]}
        assert len(painted_roots) == 2 and target_root in painted_roots
        assert state['roots']['remainder_root_ids'] == [target_root]
        assert set(state['roots']['painted_root_ids']) == painted_roots
        assert target_root in state['roots']['replaced'][str(root)]
        query = self.split_paint({'paint': {'version': 2, 'state_of': state['record']}}).json()['paint_edit_state']
        assert query['roots'] == state['roots'] and query['remainders'] == state['remainders']
        self.undo(state['applied_operation_ids'][0])
        after = self.snapshot('manual-partial-merge-undo')
        result = np.load(self.folder / (after['snapshot'] + '.npz'))
        foreground = source['atomic'] != 0
        assert np.array_equal(_canonical(source['root_image'][foreground]), _canonical(result['root_image'][foreground]))
        assert len({item['root'] for item in self.at_points([target] + painted)}) == 3
        return {'marker': marker, 'state': state, 'response_status': response.status_code}

    def case_pm(self):
        """Limited live smoke; broader manual acceptance is a separate gate."""
        from verify_supervoxel_split import _canonical
        geometry = self.geometry["manual_smoke"]
        resolution = self.spec["resolution_nm_xyz"]
        erase_point, rest_point = geometry["smoke_erase_vox"], geometry["erase_remainder_vox"]
        target_point, background_point = geometry["target_vox"], geometry["background_vox"]
        start = self.snapshot("manual-erase-before")
        start_points = self.at_points([erase_point, rest_point, target_point])
        assert start_points[0]["root"] == start_points[1]["root"] != start_points[2]["root"]
        source_before = np.load(self.folder / (start["snapshot"] + ".npz"))["atomic"]
        assert np.count_nonzero(source_before == start_points[0]["atom"]) > 1, "Smoke erase needs a partially painted atom"
        assert source_before[tuple(background_point)] == 0
        erase = self.split_paint(manual_body("erase", start_points[0]["root"], erase_point, resolution))
        er = erase.json()
        assert len(er["operation_ids"]) == 1 and erase.headers["X-Cave-Paint-Record"]
        erase_id = erase.headers["X-Cave-Paint-Record"]
        erase_state = self.split_paint({"paint": {"version": 2, "state_of": erase_id}}).json()["paint_edit_state"]
        require_manual_state(er, erase_state, "erase")
        current = self.at_points([erase_point, rest_point])
        assert str(current[0]["root"]) in er["fragment_root_ids"]
        assert str(current[1]["root"]) in er["remainder_root_ids"]
        assert current[0]["root"] != current[1]["root"]
        after_erase = self.snapshot("manual-erase-after")
        erase_data = np.load(self.folder / (after_erase["snapshot"] + ".npz"))["atomic"]
        changed = source_before != erase_data
        assert changed.any() and not np.any(changed & (source_before != start_points[0]["atom"]))
        assert np.all(erase_data[source_before != 0] != 0)
        self.undo(er["operation_ids"][0])
        self.probe("compare", name=start["snapshot"], partition=True)
        redone = self.redo(er["operation_ids"][0]).json()
        self.probe("compare", name=after_erase["snapshot"], partition=True)
        self.undo(redone["operation_id"])
        self.probe("compare", name=start["snapshot"], partition=True)
        background_before = self.snapshot("manual-background-before")
        previous = np.load(self.folder / (background_before["snapshot"] + ".npz"))
        target = self.at_points([target_point])[0]["root"]
        add = self.split_paint(manual_body("add", target, background_point, resolution))
        ar, add_id = add.json(), add.headers["X-Cave-Paint-Record"]
        assert len(ar["operation_ids"]) == 1 and add_id
        manual_record = self.paint_dir / "manual" / (add_id + ".json")
        saved_record = manual_record.read_bytes()
        graph = self.paint_probe("graph_state")
        state = self.split_paint({"paint": {"version": 2, "state_of": add_id}}).json()["paint_edit_state"]
        assert manual_record.read_bytes() == saved_record and self.paint_probe("graph_state") == graph
        require_manual_state(ar, state, "add")
        after_add = self.snapshot("manual-background-after")
        added = np.load(self.folder / (after_add["snapshot"] + ".npz"))
        mask = previous["atomic"] != added["atomic"]
        assert int(mask.sum()) == 1 and bool(mask[tuple(background_point)])
        assert previous["atomic"][tuple(background_point)] == 0 and added["atomic"][tuple(background_point)] != 0
        points = self.at_points([target_point, background_point])
        assert points[0]["root"] == points[1]["root"] == int(ar["target_root_id"])
        self.undo(ar["operation_ids"][0])
        after_undo = self.snapshot("manual-background-undo")
        undo_data = np.load(self.folder / (after_undo["snapshot"] + ".npz"))
        assert np.array_equal(undo_data["atomic"], added["atomic"])
        old = previous["atomic"] != 0
        assert np.array_equal(_canonical(previous["root_image"][old]), _canonical(undo_data["root_image"][old]))
        detached = self.at_points([target_point, background_point])
        assert detached[0]["root"] != detached[1]["root"]
        undo_state = self.split_paint({"paint": {"version": 2, "state_of": add_id}}).json()["paint_edit_state"]
        assert undo_state["pending_voxels"] == 0
        assert set(undo_state["roots"]["painted_root_ids"]).isdisjoint(undo_state["roots"]["remainder_root_ids"])
        redo_add = self.redo(ar["operation_ids"][0]).json()
        self.probe("compare", name=after_add["snapshot"], partition=True)
        redo_state = self.split_paint({"paint": {"version": 2, "state_of": add_id}}).json()["paint_edit_state"]
        assert set(redo_state["roots"]["painted_root_ids"]) == set(redo_state["roots"]["remainder_root_ids"])
        self.undo(redo_add["operation_id"])
        detached_again = self.at_points([target_point, background_point])
        assert detached_again[0]["root"] != detached_again[1]["root"]
        return {"erase": er, "erase_state": erase_state, "add": ar, "add_state": state,
                "background_after_undo": after_undo, "scope": "live smoke only"}

    def _manual_publication_exit(self, point, body, kind):
        before = self.records()
        self.set_fault(point, action='exit')
        future = self.executor.submit(self.split_paint, body, expected=None)
        try:
            marker = self.wait_marker()
            try:
                response = future.result(timeout=300)
                assert response.status_code >= 500, (response.status_code, response.text)
                outcome = {'status': response.status_code}
            except requests.RequestException as error:
                outcome = {'transport_error': str(error)}
        finally:
            self.clear_fault()
        record = self.one_record(before)
        step = next(item for item in record['steps'] if item['kind'] == kind)
        operation = str(step['operation_id'])
        assert str(marker['operation_id']) == operation
        publication = json.loads((self.dest / 'data/supervoxel_splits/journal' / operation / 'journal.json').read_text())
        self.restart()
        queried = self.split_paint({'paint': {'version': 2, 'state_of': record['request_id']}})
        state = queried.json()['paint_edit_state']
        require_manual_publication_crash(record, publication, state, kind)
        return {'marker': marker, 'record': record, 'publication': publication,
                'state': state, 'outcome': outcome}

    def case_pn(self):
        """Exit after each publication before the caller can record results."""
        geometry = self.geometry['manual_smoke']
        resolution = self.spec['resolution_nm_xyz']
        target_point = geometry['publication_erase_vox']
        target_node = self.at_points([target_point])[0]
        target = target_node['root']
        before_refinement = self.snapshot('manual-refinement-crash-before')
        atomic = np.load(self.folder / (before_refinement['snapshot'] + '.npz'))['atomic']
        assert np.count_nonzero(atomic == target_node['atom']) > 1, 'Publication fault needs a partially painted atom'
        refinement = self._manual_publication_exit(
            'verified', manual_body('erase', target, target_point, resolution), 'refinement')
        target = self.at_points([target_point])[0]['root']
        background = list(geometry['background_vox'])
        background[0] += 1  # pm already allocated the original background voxel
        before = self.snapshot('manual-allocation-crash-before')
        atomic = np.load(self.folder / (before['snapshot'] + '.npz'))['atomic']
        assert atomic[tuple(background)] == 0
        allocation = self._manual_publication_exit(
            'allocation-published', manual_body('add', target, background, resolution), 'allocation')
        return {'refinement': refinement, 'allocation': allocation}

    def case_po(self):
        """Interleave a native edit after the final split and before response."""
        geometry = self.geometry['manual_smoke']
        erase_point = geometry['erase_remainder_vox']
        remainder_point = geometry['erase_vox']
        other_point = geometry['target_vox']
        original = self.at_points([erase_point, remainder_point, other_point])
        assert original[0]['root'] == original[1]['root'] != original[2]['root']
        self.set_fault('manual_before_response', action='pause')
        future = self.executor.submit(self.split_paint,
            manual_body('erase', original[0]['root'], erase_point, self.spec['resolution_nm_xyz']), expected=None)
        try:
            marker = self.wait_marker()
            after_split = self.snapshot('manual-before-response-interleave')
            target, other = self.at_points([remainder_point, other_point])
            assert target['root'] != other['root']
            merge = self.post('/merge', [self.node(target), self.node(other)]).json()
            undone = self.undo(merge['operation_id']).json()
            post_edit = self.at_points([erase_point, remainder_point, other_point])
            assert len({item['root'] for item in post_edit}) == 3
        finally:
            self.clear_fault()
        response = future.result(timeout=300)
        assert response.status_code == 200, (response.status_code, response.text)
        value = response.json()
        record = response.headers['X-Cave-Paint-Record']
        assert marker['record'] == record
        state = self.split_paint({'paint': {'version': 2, 'state_of': record}}).json()['paint_edit_state']
        require_manual_interleaving(value, state, post_edit[1]['root'], post_edit[0]['root'], post_edit[2]['root'])
        assert self.snapshot('manual-after-response-interleave')['atomic_sha256'] == after_split['atomic_sha256']
        # Intervening edits void exact restoration; a native client refusal is
        # an accepted result and must not be converted into a server error.
        undo = self.undo(value['operation_ids'][0], expected=None)
        assert undo.ok or 400 <= undo.status_code < 500, (undo.status_code, undo.text)
        return {'marker': marker, 'response': value, 'state': state, 'intervening_merge': merge,
                'intervening_undo': undone, 'manual_undo_status': undo.status_code}

    def grow_body(self, point, **fields):
        point_nm = ((np.asarray(point, float) + .5) * self.spec['resolution_nm_xyz']).tolist()
        return {'grow': {'point_nm': point_nm, **fields}}

    def grow_merge(self, a, b):
        nodes = self.at_points([a, b])
        assert nodes[0]['root'] != nodes[1]['root']
        result = self.post('/merge', [self.node(nodes[0]), self.node(nodes[1])]).json()
        operation = self.operation(result['operation_id'])
        assert operation['status'] == 0, operation
        assert self.at_points([a])[0]['root'] != nodes[0]['root']
        return result

    def case_grow_split_merged(self):
        a, b, c = self.grow_geometry['points_vox']
        before = self.at_points([a, b, c])
        atoms = [value['atom'] for value in before]
        assert len({value['root'] for value in before}) == 3
        merge = self.grow_merge(a, b)
        self.set_fault('grow_before_verify', action='pause')
        future = self.executor.submit(self.split_paint, self.grow_body(a), expected=None)
        try:
            marker = self.wait_marker()
            interleaved = self.grow_merge(a, c)
        finally:
            self.clear_fault()
        response = future.result(timeout=300)
        assert response.status_code == 200, (response.status_code, response.text)
        value = response.json()
        summary = value['grow']
        assert summary['removed_edges'] == 1
        evidence = self.paint_probe('grow_snapshot', operation_id=value['operation_id'], atoms=atoms[:2])
        later = self.operation(interleaved['operation_id'])
        inclusive = set(evidence['at_t']) == set(map(int, value['new_root_ids'])) == set(evidence['log_roots'])
        isolated = (evidence['at_t'] != evidence['latest'] and
                    datetime.fromisoformat(later['timestamp']) > datetime.fromisoformat(evidence['timestamp']))
        evidence.update(includes_grow=inclusive, excludes_later_edit=isolated)
        leaves = {}
        if inclusive and isolated:
            assert summary['verified'] is True and summary['changed_since'] is True, summary
            assert len(summary['remainder_roots']) == 1
            leaves = self.paint_probe('grow_leaves', roots=evidence['at_t'])
            assert leaves[str(summary['grown_root'])] == [atoms[0]]
            assert leaves[str(summary['remainder_roots'][0])] == [atoms[1]]
        else:
            assert summary['verified'] is None and summary['verification_error'], (summary, evidence)
        self.undo(interleaved['operation_id'])
        self.saved['grow_merge'] = merge
        self.saved['grow_operation'] = value
        return {'merge': merge, 'grow': value, 'marker': marker, 'later_merge': interleaved,
                'later_operation': later, 'timestamp_evidence': evidence, 'leaves': leaves}

    def case_grow_undo_redo(self):
        a, b, _ = self.grow_geometry['points_vox']
        operation = self.saved['grow_operation']['operation_id']
        undo = self.undo(operation).json()
        assert self.at_points([a, b])[0]['root'] == self.at_points([a, b])[1]['root']
        redo = self.redo(operation).json()
        assert self.at_points([a, b])[0]['root'] != self.at_points([a, b])[1]['root']
        return {'undo': undo, 'redo': redo}

    def case_grow_bridge(self):
        a, b, c = self.grow_geometry['bridge_points_vox']
        initial = self.at_points([a, b, c])
        merge_ab, merge_bc = self.grow_merge(a, b), self.grow_merge(b, c)
        value = self.split_paint(self.grow_body(b)).json()
        summary = value['grow']
        assert summary['verified'] is True and len(summary['remainder_roots']) == 2, summary
        current = self.at_points([a, b, c])
        assert len({item['root'] for item in current}) == 3
        leaves = self.paint_probe('grow_leaves', roots=[item['root'] for item in current])
        for old, new in zip(initial, current):
            assert leaves[str(new['root'])] == [old['atom']]
        self.undo(value['operation_id'])
        self.undo(merge_bc['operation_id'])
        self.undo(merge_ab['operation_id'])
        return {'grow': value, 'leaves': leaves}

    def case_grow_refusals(self):
        a, b, _ = self.grow_geometry['points_vox']
        snapshot = self.snapshot('grow-refusals')
        logs = self.paint_probe('logs')
        point = self.grow_body(a)
        results = [require_refusal(self.split_paint(point, expected=None), 'nothing_to_split'),
                   require_refusal(self.split_paint(self.grow_body(self.grow_geometry['background_vox']), expected=None), 'background'),
                   require_refusal(self.split_paint(self.grow_body(a, root_id='1'), expected=None), 'object_changed'),
                   require_refusal(self.split_paint({**point, 'paint': {}}, expected=None), 'limit'),
                   require_refusal(self.split_paint({**point, 'sources': []}, expected=None), 'limit')]
        merge = self.grow_merge(a, b)
        with self.grow_limits(max_box_voxels=1):
            results.append(require_refusal(self.split_paint(point, expected=None), 'limit'))
        self.undo(merge['operation_id'])
        self.probe('compare', name=snapshot['snapshot'], partition=True)
        # The only operation log additions must be our merge and its undo.
        after = self.paint_probe('logs')
        assert len(after) == len(logs) + 2, (logs, after)
        return {'refusals': results}

    @contextmanager
    def grow_limits(self, **values):
        self.set_fault('grow_options', action='none', grow_limits=values)
        try:
            yield
        finally:
            self.clear_fault()

    def _grow_race(self, fault):
        a, b, c = self.grow_geometry['points_vox']
        setup = self.grow_merge(a, b)
        before = self.paint_probe('logs')
        root = self.at_points([a])[0]['root']
        self.set_fault(fault, action='pause')
        future = self.executor.submit(self.split_paint, self.grow_body(a), expected=None)
        try:
            marker = self.wait_marker()
            merge = self.grow_merge(a, c)
            assert self.at_points([a])[0]['root'] != root
        finally:
            self.clear_fault()
        response = future.result(timeout=300)
        if response.status_code == 400:
            outcome = require_refusal(response, 'object_changed')
        else:
            assert fault == 'grow_after_root_ids' and response.status_code in (500, 503), response.text
            assert 'lock' in response.text.lower(), ('Unexpected server error', response.text)
            outcome = {'status': response.status_code, 'body': response.text}
        after = self.paint_probe('logs')
        for op, value in after.items():
            if op not in before and op != str(merge['operation_id']):
                assert not ({0, 3} & set(value['status_versions'])), value
        assert len({item['root'] for item in self.at_points([a, b, c])}) == 1
        self.undo(merge['operation_id'])
        self.undo(setup['operation_id'])
        return {'marker': marker, 'merge': merge, 'outcome': outcome}

    def case_grow_race(self):
        return self._grow_race('grow_before_edit')

    def case_grow_after_root_ids(self):
        return self._grow_race('grow_after_root_ids')

    def run(self, cases=None):
        selected = list(CASES) if cases is None else list(cases)
        manual_disabled = (cases is None and hasattr(self, "spec") and not self.spec.get(
            "supervoxel_split", {}).get("paint", {}).get("manual_enabled", False))
        if manual_disabled:
            for name in ('px', 'py', 'pz', 'panchor', 'ps', 'pr', 'pwholepartial', 'pforeignbisect', 'perasefailure', 'ppresplitfailure', 'pstateerror', 'pnc', 'pp', 'pmr', 'pm', 'pn', 'po'):
                selected.remove(name)
                self.report['cases'][name].update(status='not_enabled', reason='manual paint is disabled')
        unknown = set(selected) - set(CASES)
        if unknown:
            raise ValueError("Unknown paint cases: " + ", ".join(sorted(unknown)))
        self.write_report()
        try:
            for case in selected:
                print(f"paint case {case}: {CASES[case]}", flush=True)
                began = time.monotonic()
                try:
                    details = getattr(self, "case_" + case)()
                except Exception as error:
                    self.report["cases"][case].update(status="failed", seconds=time.monotonic() - began,
                                                     error=str(error), traceback=traceback.format_exc())
                    self.write_report()
                    raise
                self.report["cases"][case].update(status="passed", seconds=time.monotonic() - began, details=details)
                self.write_report()
            assert self.candidate_hashes() == self.candidate, "candidate changed during paint acceptance"
            self.report["passed"] = all(value["status"] == "passed" or
                (key in ('px', 'py', 'pz', 'panchor', 'ps', 'pr', 'pwholepartial', 'pforeignbisect', 'perasefailure', 'ppresplitfailure', 'pstateerror', 'pnc', 'pp', 'pmr', 'pm', 'pn', 'po') and manual_disabled and value["status"] == "not_enabled")
                for key, value in self.report["cases"].items())
            self.report["manual_smoke_passed"] = self.report["cases"]["pm"]["status"] == "passed"
            self.report["manual_refusals_passed"] = self.report["cases"]["pmr"]["status"] == "passed"
            self.report["selected_cases_passed"] = True
        finally:
            self.clear_fault()
            self.write_report()
            self.executor.shutdown(wait=False, cancel_futures=True)
            print("Paint evidence: " + str(self.report_path), flush=True)
        return self.report


def verify(destination, cases=None):
    return PaintVerifier(destination).run(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cases", help="Comma-separated diagnostic subset; omitted cases stay pending")
    args = parser.parse_args()
    print(json.dumps(verify(args.destination, args.cases.split(",") if args.cases else None), indent=2))
