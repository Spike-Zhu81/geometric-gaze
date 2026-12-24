"""Private, single-owner guided-run audit and no-replace publication."""
import json
import os
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

from gaze_lab.calibration.io import save_profile
from gaze_lab.calibration.models import CalibrationTarget


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n"


class GuidedStore:
    def __init__(self, run_path, info):
        self.path = Path(run_path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.attempts_root = self.path / "attempts"
        self.attempts_root.mkdir()
        self._audit = self.path / "audit"
        self._audit.mkdir()
        self._candidate = self._audit / "candidate.json"
        self._prepared = self._published = False
        self._active = None
        self._count = 0
        self._last_global = self._last_time = -1
        self._commit(dict(info=info, status="running", attempts=[], selection={}, checks=[]))

    def _writable(self):
        if self._published:
            raise RuntimeError("run already published")

    def _commit(self, manifest):
        self._writable()
        payload = _json(manifest)
        with NamedTemporaryFile(dir=self.path, delete=False, mode="w",
                                encoding="utf-8") as stream:
            tmp = Path(stream.name)
            try:
                stream.write(payload)
                stream.flush()
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        try:
            tmp.replace(self.path / "run.json")
        finally:
            tmp.unlink(missing_ok=True)
        self._manifest = manifest

    def begin_attempt(self, target, number):
        target = CalibrationTarget(target)
        previous = sum(a["target"] == target.value for a in self._manifest["attempts"])
        if type(number) is not int or not 1 <= number <= 3 or number != previous + 1:
            raise ValueError("invalid attempt number")
        if self._active is not None:
            raise RuntimeError("another attempt is open")
        self._writable()
        ident = f"{target.value}-A{number:02d}"
        log = self._audit / f"{ident}.jsonl"
        log.touch(exist_ok=False)
        manifest = deepcopy(self._manifest)
        manifest["attempts"].append(dict(id=ident, target=target.value, number=number,
                                         status="running", frames_path=str(log.relative_to(self.path))))
        self._commit(manifest)
        self._active, self._count = ident, 0
        return ident

    def record_frame(self, attempt_id, local_index, global_index, timestamp_ms, status):
        self._writable()
        if (attempt_id is None or attempt_id != self._active or local_index != self._count or
            any(type(i) is not int for i in (local_index, global_index, timestamp_ms)) or
            global_index <= self._last_global or timestamp_ms <= self._last_time):
            raise ValueError("invalid frame provenance")
        entry = self._manifest["attempts"][-1]
        row = dict(attempt_id=attempt_id, local_index=local_index, global_index=global_index,
                   timestamp_ms=timestamp_ms, status=status)
        with (self.path / entry["frames_path"]).open("a", encoding="utf-8") as stream:
            stream.write(_json(row))
        self._last_global, self._last_time = global_index, timestamp_ms
        if not self._count:
            self._first_time = timestamp_ms
        self._count += 1

    def finish_attempt(self, attempt_id, frame_count, session_path):
        if (attempt_id is None or attempt_id != self._active or
                type(frame_count) is not int or frame_count != self._count):
            raise ValueError("invalid attempt completion")
        session = Path(session_path).resolve()
        relative = session.relative_to(self.attempts_root.resolve())
        if len(relative.parts) != 2 or relative.name != attempt_id or not session.is_dir():
            raise ValueError("invalid attempt session path")
        manifest = deepcopy(self._manifest)
        manifest["attempts"][-1].update(status="complete", frame_count=frame_count,
            start_ms=self._first_time if frame_count else None,
            end_ms=self._last_time if frame_count else None,
            session_path=str(Path("attempts") / relative))
        self._commit(manifest)
        self._active = None

    def record_check(self, assessment, selection):
        self._writable()
        complete = {a["id"]:a["target"] for a in self._manifest["attempts"]
                    if a["status"] == "complete"}
        if any(complete.get(i) != t for t,i in selection.items()):
            raise ValueError("selection contains an invalid attempt")
        manifest = deepcopy(self._manifest)
        relative = f"audit/quality-{len(manifest['checks'])+1:03d}.json"
        data = {k:v for k,v in assessment.items() if k != "profile"}
        payload = _json(dict(data, selection=selection))
        with (self.path / relative).open("x", encoding="utf-8") as stream:
            stream.write(payload)
        manifest["checks"].append(relative)
        manifest["selection"] = dict(selection)
        self._commit(manifest)

    def set_status(self, status, detail=None):
        self._commit(dict(self._manifest, status=status, detail=detail))

    def prepare_profile(self, profile):
        self._writable()
        self._prepared = False
        save_profile(profile, self._candidate)
        self._prepared = True
        return self._candidate

    def publish_profile(self):
        self._writable()
        if (not self._prepared or self._active is not None or
                self._manifest["status"] != "ready_to_publish"):
            raise RuntimeError("run not ready for publication")
        dest = self.path / "profile.json"
        os.link(self._candidate, dest)
        self._published = True
        return dest
