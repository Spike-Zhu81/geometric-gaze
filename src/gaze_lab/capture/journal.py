"""Capture audit trail. Partial runs remain visible and never become completed by default."""
import json
from contextlib import ExitStack
from pathlib import Path


class PairJournal:
    def __init__(self, directory: Path, info: dict):
        self.path = directory/'capture_run.json'
        self.info = dict(info, status='running')
        # The directory is newly owned by SessionWriter. Refuse existing logs.
        with self.path.open('x', encoding='utf-8') as stream:
            json.dump(self.info, stream, ensure_ascii=False, indent=2, allow_nan=False)
        try:
            with ExitStack() as resources:
                self.events = resources.enter_context((directory/'capture_events.jsonl').open('x',encoding='utf-8'))
                self.frames = resources.enter_context((directory/'capture_frames.jsonl').open('x',encoding='utf-8'))
                self._resources = resources.pop_all()
        except BaseException as error:
            # The caller has not received this object yet; audit failure here.
            try:
                self.finish('error', str(error))
            except OSError as log_error:
                print(f'采集日志初始化失败且无法更新状态，请视为未完成：{log_error}')
            raise

    def _save(self):
        temporary = self.path.with_suffix('.json.tmp')
        with temporary.open('w',encoding='utf-8') as stream:
            json.dump(self.info,stream,ensure_ascii=False,indent=2,allow_nan=False)
        temporary.replace(self.path)

    def event(self, name: str, time_ms: int, **details):
        self.events.write(json.dumps(dict(event=name,software_time_ms=time_ms,**details),allow_nan=False)+'\n')
        self.events.flush()

    def frame(self, **details):
        self.frames.write(json.dumps(details,allow_nan=False)+'\n')
        self.frames.flush()

    def stage(self, kind: str, status: str):
        self.info['sessions'][kind]['status'] = status
        self._save()

    def finish(self, status: str, error: str | None = None):
        self.info.update(status=status,error=error)
        for session in self.info['sessions'].values():
            if session['status']=='running':
                session['status']=status
        self._save()

    def close(self):
        self._resources.close()
