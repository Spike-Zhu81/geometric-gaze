"""Five-target CAL recording with auditable whole-attempt replacement."""
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import datetime
from time import monotonic

import cv2

from gaze_lab.capture.camera import Camera
from gaze_lab.capture.consistency import ConsistencyMonitor, median_position, position_from_landmarks
from gaze_lab.capture.guided_quality import assess_candidates, sample_from_points
from gaze_lab.capture.guided_store import GuidedStore
from gaze_lab.capture.loop import CaptureCancelled, capture_for, check_exit
from gaze_lab.config import AlgorithmConfig
from gaze_lab.contracts import FrameSize
from gaze_lab.landmarks.mediapipe import MediaPipeLandmarkProvider
from gaze_lab.session.io import SessionWriter, _safe_component
from gaze_lab.session.models import SessionKind, SessionMetadata
from gaze_lab.session.targets import build_schedule
from gaze_lab.ui.recording import render_recording


SETTLE_MS, SAMPLE_MS, MAX_ATTEMPTS = 1500, 3000, 3
SEED = 17
LABEL = dict(center="中心", top_left="左上", top_right="右上", bottom_left="左下", bottom_right="右下")
STATE = dict(passed="通过", unchecked="未检查", unstable="无稳定区间", insufficient="有效样本不足")


def validate(args):
    _safe_component(args.participant, "participant")
    _safe_component(args.session_id, "session-id")
    if min(args.screen_width, args.screen_height) <= 0:
        raise ValueError("屏幕宽高必须为正")
    path = args.output / args.participant / args.session_id
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"拒绝覆盖已有目录：{path}")
    if not args.model.is_file():
        raise FileNotFoundError(f"缺少人脸模型：{args.model}")
    return path


class _Window:
    name = "gaze-record-guided"

    def __init__(self, args):
        self.width, self.height = args.screen_width, args.screen_height
        self.created = False

    def open(self):
        cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
        self.created = True
        cv2.setWindowProperty(self.name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def close(self):
        if self.created:
            cv2.destroyWindow(self.name)

    def show(self, target, stage, status, preview=None):
        canvas = render_recording(self.width, self.height, target, stage=stage,
                                  status=status, preview=preview)
        if stage in {"checking", "retry"}:
            # Replace the legacy recording instruction, not the target at a corner.
            x, y = int(self.width*.05), int(self.height*.15)+44
            cv2.rectangle(canvas,(x-1,y-17),(self.width-1,y+4),(245,245,245),-1)
            hint = "Space: start retry" if stage == "retry" else "Checking calibration; Q / Esc: exit"
            cv2.putText(canvas,hint,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.5,(30,100,200),1,cv2.LINE_AA)
        cv2.imshow(self.name,canvas)

    def poll(self):
        return cv2.waitKey(1)


class _Stream:
    """Assign each physical read a capture index, including non-CAL reads."""
    def __init__(self, camera):
        self.camera, self.index, self.last_time = camera, -1, -1

    def read(self):
        timestamp, frame = self.camera.read()
        if type(timestamp) is not int or timestamp <= self.last_time:
            raise ValueError("摄像头时间戳未严格递增")
        self.last_time = timestamp
        self.index += 1
        return timestamp, frame


def _baseline(stream, provider, size, ui, center, clock):
    def read_position():
        timestamp, frame = stream.read()
        points = provider.detect(frame, timestamp)
        return timestamp, frame, position_from_landmarks(points, size)

    print("请保持自然坐姿，检测到人脸后按空格开始。Q / Esc 退出。")
    while True:
        _, frame, position = read_position()
        ui.show(center, "ready", dict(state="checking" if position else "unknown"), frame)
        key = ui.poll()
        check_exit(key)
        if position is not None and key & 255 == 32:
            break
    deadline = clock()+30
    samples = []
    while clock() < deadline:
        timestamp, _, position = read_position()
        ui.show(center, "baseline", dict(state="checking" if position else "unknown"))
        check_exit(ui.poll())
        if position is None:
            samples.clear()
        else:
            if not samples:
                first = timestamp
            samples.append(position)
            if len(samples) >= 20 and timestamp-first >= 1000 and clock() <= deadline:
                return ConsistencyMonitor(median_position(samples))
    raise RuntimeError("30 秒内未取得稳定的人脸位置基准")


def _check(assessor, candidates, counts, ui):
    check_exit(ui.poll())
    # Keep the window responsive while the pure, read-only builder is running.
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(assessor, candidates, counts)
        while not wait([task], timeout=.025).done:
            check_exit(ui.poll())
        check_exit(ui.poll())
        return task.result()


def run_guided(args, *, camera_factory=None, provider_factory=None, writer_factory=None,
               clock=monotonic, ui=None, assessor=None, store_factory=None) -> dict:
    path = validate(args)
    schedule = build_schedule(SessionKind.CALIBRATION, repetitions=1, seed=SEED)
    targets = {t.name:t for t in schedule}
    info = dict(schema_version=1, protocol="guided_calibration", seed=SEED,
                baseline_config=dict(min_frames=20,min_duration_ms=1000,timeout_ms=30000),
                consistency_config=dict(position_limit=ConsistencyMonitor.POSITION_LIMIT,
                    scale_limit=ConsistencyMonitor.SCALE_LIMIT,confirm_ms=ConsistencyMonitor.CONFIRM_MS),
                run_id=args.session_id, participant=args.participant, model=str(args.model),
                screen_width_px=args.screen_width, screen_height_px=args.screen_height,
                targets=[asdict(t) for t in schedule], algorithm_config=asdict(AlgorithmConfig()),
                settle_ms=SETTLE_MS, sample_ms=SAMPLE_MS, max_attempts=MAX_ATTEMPTS)
    try:
        store = (store_factory or GuidedStore)(path, info)
    except BaseException:
        # A constructor can fail after exclusive mkdir but before the manifest
        # exists. Never try to repair, relabel or remove an unowned directory.
        if path.is_dir():
            print(f"录制目录初始化未完成，请保留目录，不要复用：{path}", file=sys.stderr)
        raise
    counts, candidates, selection = dict.fromkeys(targets,0), {}, {}
    ui = ui if ui is not None else _Window(args)
    try:
        with ExitStack() as resources:
            provider = (provider_factory or MediaPipeLandmarkProvider)(args.model)
            resources.callback(provider.close)
            camera = resources.enter_context((camera_factory or Camera)(args.camera))
            resources.callback(ui.close)
            ui.open()
            stream = _Stream(camera)
            size = FrameSize(camera.width, camera.height)
            center = schedule[0].normalized
            monitor = _baseline(stream,provider,size,ui,center,clock)
            status = dict(state="checking")

            def observe(timestamp,frame):
                nonlocal status
                points = provider.detect(frame,timestamp)
                status = monitor.update(position_from_landmarks(points,size),timestamp)
                return points

            def record(target):
                name, point = target.name, target.normalized
                counts[name] += 1
                ident = store.begin_attempt(name, counts[name])
                metadata = SessionMetadata(1,args.participant,ident,SessionKind.CALIBRATION,
                    datetime.now().astimezone().isoformat(),args.screen_width,args.screen_height,SEED)
                chunk = []
                ui.show(point,"settle",status)
                def settle(timestamp,frame):
                    observe(timestamp,frame)
                    ui.show(point,"settle",status)
                capture_for(stream,SETTLE_MS,settle,clock=clock,poll_key=ui.poll)
                with (writer_factory or SessionWriter)(store.attempts_root, metadata,
                                                       frame_size=size,fps=camera.fps) as writer:
                    ui.show(point,"sample",status)
                    def save(timestamp,frame):
                        writer.append_observation(timestamp_ms=timestamp,target=target,frame_bgr=frame)
                        points = observe(timestamp,frame)
                        sample = sample_from_points(points,size,name,timestamp,stream.index)
                        store.record_frame(ident,len(chunk),stream.index,timestamp,
                                           dict(sample=asdict(sample),consistency=status))
                        chunk.append(sample)
                        ui.show(point,"sample",status)
                    capture_for(stream,SAMPLE_MS,save,clock=clock,poll_key=ui.poll)
                    if not chunk:
                        raise RuntimeError("目标采样期内没有采到帧")
                store.finish_attempt(ident,len(chunk),writer.session_path)
                selection[name], candidates[name] = ident, chunk

            for target in schedule:
                record(target)
            while True:
                ui.show(center,"checking",status)
                result = _check(assessor or assess_candidates,candidates,counts,ui)
                store.record_check(result,selection)
                reason = result["stop_reason"]
                print("；".join(f"{LABEL[n]}：{STATE[result['states'][n]]}（{counts[n]}/{MAX_ATTEMPTS}）"
                              for n in targets))
                if reason == "accepted":
                    profile = replace(result["profile"],participant_alias=args.participant,
                        calibration_session_id=args.session_id,screen_width_px=args.screen_width,
                        screen_height_px=args.screen_height)
                    store.prepare_profile(profile)
                    break
                if reason != "retry":
                    break
                name = result["next_target"]
                if counts[name] >= MAX_ATTEMPTS:
                    raise ValueError("质检返回超限重试")
                target = targets[name]
                print(f"重录{LABEL[name]}：{STATE[result['states'][name]]}。可自然眨眼，按空格继续。")
                while True:
                    timestamp,frame = stream.read()
                    observe(timestamp,frame)
                    ui.show(target.normalized,"retry",status)
                    key = ui.poll()
                    check_exit(key)
                    if key & 255 == 32:
                        break
                record(target)
        if reason != "accepted":
            store.set_status("quality_failed",reason)
            return dict(run=path,profile=None,status="quality_failed",reason=reason)
        store.set_status("ready_to_publish")
        published = store.publish_profile()
        return dict(run=path,profile=published,status="ready_to_publish")
    except BaseException as error:
        try:
            cancelled = isinstance(error,(KeyboardInterrupt,CaptureCancelled))
            store.set_status("cancelled" if cancelled else "error",str(error))
        except Exception as log_error:
            print(f"无法记录状态，请保留并视为未完成：{path}；{log_error}", file=sys.stderr)
        raise
