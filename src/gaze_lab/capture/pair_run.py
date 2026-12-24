"""One camera/window, two independently labelled recording sessions."""
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import monotonic

import cv2

from gaze_lab.capture.camera import Camera
from gaze_lab.capture.consistency import ConsistencyMonitor, median_position, position_from_landmarks
from gaze_lab.capture.journal import PairJournal
from gaze_lab.capture.loop import CaptureCancelled, capture_for, check_exit
from gaze_lab.contracts import FrameSize, Point2D
from gaze_lab.landmarks.mediapipe import MediaPipeLandmarkProvider
from gaze_lab.session.io import SessionWriter, _safe_component
from gaze_lab.session.models import ScreenTarget, SessionKind, SessionMetadata
from gaze_lab.session.targets import build_schedule
from gaze_lab.ui.recording import render_recording


def validate(args) -> dict[str, Path]:
    _safe_component(args.participant, 'participant')
    _safe_component(args.session_id, 'session-id')
    if min(args.screen_width,args.screen_height)<=0:
        raise ValueError('画布宽高必须为正数')
    if args.settle_ms<0 or min(args.calibration_target_ms,args.evaluation_target_ms)<=0:
        raise ValueError('等待时长不能为负，采样时长必须为正')
    paths = {kind:args.output/args.participant/(args.session_id+suffix)
             for kind,suffix in [('calibration','-CAL'),('evaluation','-EVAL')]}
    for path in paths.values():
        if path.exists():raise FileExistsError(f'会话已存在，拒绝覆盖：{path}')
    if not args.model.is_file():raise FileNotFoundError(f'缺少人脸模型：{args.model}')
    return paths


def _freeze_evaluation_schedule(schedule, protocol) -> tuple[ScreenTarget, ...] | None:
    if schedule is None:
        if protocol is not None:
            raise ValueError('evaluation_protocol requires a custom evaluation_schedule')
        return None
    if not isinstance(protocol, str) or not protocol.strip():
        raise ValueError('evaluation_protocol must be a nonempty name')
    try:
        targets = tuple(schedule)
    except TypeError as error:
        raise ValueError('evaluation_schedule must be iterable') from error
    if not targets:
        raise ValueError('evaluation_schedule must not be empty')
    seen = set()
    for target in targets:
        if not isinstance(target, ScreenTarget):
            raise ValueError('evaluation_schedule entries must be ScreenTarget values')
        if not isinstance(target.name, str) or not target.name.strip():
            raise ValueError('evaluation_schedule target names must be nonempty')
        point = target.normalized
        if not isinstance(point, Point2D) or not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1
            for value in (point.x, point.y)
        ):
            raise ValueError('evaluation_schedule coordinates must be finite numbers in [0, 1]')
        if not isinstance(target.repetition, int) or isinstance(target.repetition, bool) or target.repetition < 0:
            raise ValueError('evaluation_schedule repetitions must be nonnegative integers')
        key = target.name, target.repetition
        if key in seen:
            raise ValueError('evaluation_schedule target/repetition pairs must be unique')
        seen.add(key)
    return targets


def run_pair(args, *, camera_factory=None, provider_factory=None, clock=monotonic,
             evaluation_schedule=None, evaluation_protocol=None) -> dict[str, Path]:
    custom_schedule = _freeze_evaluation_schedule(evaluation_schedule, evaluation_protocol)
    paths = validate(args)
    camera_factory = camera_factory or Camera
    provider_factory = provider_factory or MediaPipeLandmarkProvider
    window = 'gaze-record-pair'
    center = Point2D(.5,.5)
    journal = None
    software_ms = lambda: round(clock()*1000)
    try:
        with ExitStack() as resources:
            provider = provider_factory(args.model)
            resources.callback(provider.close)
            camera = resources.enter_context(camera_factory(args.camera))
            size = FrameSize(camera.width,camera.height)
            cv2.namedWindow(window,cv2.WINDOW_NORMAL)
            resources.callback(cv2.destroyWindow,window)
            cv2.setWindowProperty(window,cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN)

            def show(target, stage, status, preview=None):
                cv2.imshow(window,render_recording(args.screen_width,args.screen_height,target,
                    stage=stage,status=status,preview=preview))

            def position(frame,timestamp):
                return position_from_landmarks(provider.detect(frame,timestamp),size)

            while True:
                timestamp,frame=camera.read()
                present=position(frame,timestamp) is not None
                show(center,'ready',dict(state='checking' if present else 'unknown'),frame)
                key=cv2.waitKey(1)
                check_exit(key)
                if key & 0xff == ord(' '):break

            baseline_start=software_ms()
            deadline=clock()+30
            samples=[]
            first_valid=None
            while True:
                if clock()>=deadline:raise RuntimeError('30 秒内无法取得人脸位置基准，请检查光线和摄像头')
                timestamp,frame=camera.read()
                current=position(frame,timestamp)
                show(center,'baseline',dict(state='checking' if current else 'unknown'))
                check_exit(cv2.waitKey(1))
                if current is None:
                    samples=[];first_valid=None
                    continue
                if first_valid is None:first_valid=timestamp
                samples.append(current)
                if len(samples)>=20 and timestamp-first_valid>=1000:break
            monitor=ConsistencyMonitor(median_position(samples))
            status=dict(state='checking')

            def metadata(kind):
                return SessionMetadata(1,args.participant,paths[kind.value].name,kind,
                    datetime.now().astimezone().isoformat(),args.screen_width,args.screen_height,args.seed)

            cal=resources.enter_context(SessionWriter(args.output,metadata(SessionKind.CALIBRATION),frame_size=size,fps=camera.fps))
            info=dict(
                schema_version=1,run_id=args.session_id,participant=args.participant,
                sessions={k:dict(session_id=p.name,path=str(p.resolve()),status='not_started') for k,p in paths.items()},
                baseline=asdict(monitor.baseline),baseline_samples=len(samples),
                consistency_config=dict(position_limit=monitor.POSITION_LIMIT,scale_limit=monitor.SCALE_LIMIT,confirm_ms=monitor.CONFIRM_MS),
                recording_config=dict(settle_ms=args.settle_ms,calibration_target_ms=args.calibration_target_ms,
                    evaluation_target_ms=args.evaluation_target_ms,transition_ms=3000,seed=args.seed),
                timing_note='Software monotonic times only; not exposure or exact display timestamps.',
                warning_policy='Hints only: never exclude, pause, extend targets or adapt baseline.')
            if custom_schedule is not None:
                info['evaluation_protocol'] = dict(
                    name=evaluation_protocol,
                    trials=[dict(trial_index=i, **asdict(target)) for i, target in enumerate(custom_schedule)],
                )
            journal=PairJournal(paths['calibration'],info)
            resources.callback(journal.close)
            journal.event('baseline_started',baseline_start)
            journal.event('baseline_completed',software_ms())
            evaluation=resources.enter_context(SessionWriter(args.output,metadata(SessionKind.EVALUATION),frame_size=size,fps=camera.fps))

            def phase(kind,writer,duration):
                nonlocal status
                name=kind.value
                journal.stage(name,'running')
                journal.event('stage_started',software_ms(),kind=name)
                index=0
                is_custom = kind is SessionKind.EVALUATION and custom_schedule is not None
                schedule = custom_schedule if is_custom else build_schedule(
                    kind,repetitions=1 if kind is SessionKind.CALIBRATION else 3,seed=args.seed)
                for trial_index,target in enumerate(schedule):
                    trial_details = dict(trial_index=trial_index) if is_custom else {}
                    details=dict(kind=name,target=target.name,repetition=target.repetition)
                    details.update(trial_details)
                    journal.event('target_requested',software_ms(),**details)
                    show(target.normalized,name+':wait',status)
                    journal.event('wait_started',software_ms(),**details)
                    def observe(timestamp,frame):
                        nonlocal status
                        status=monitor.update(position(frame,timestamp),timestamp)
                        show(target.normalized,name+':wait',status)
                    capture_for(camera,args.settle_ms,observe,clock=clock)
                    journal.event('wait_finished',software_ms(),**details)
                    journal.event('sample_window_started',software_ms(),**details)
                    first=True
                    show(target.normalized,name+':sample',status)
                    def save(timestamp,frame):
                        nonlocal first,index,status
                        current=position(frame,timestamp)
                        status=monitor.update(current,timestamp)
                        if first:
                            journal.event('sample_started',software_ms(),first_frame_timestamp_ms=timestamp,**details)
                            first=False
                        writer.append_observation(timestamp_ms=timestamp,target=target,frame_bgr=frame)
                        journal.frame(session_id=paths[name].name,frame_index=index,timestamp_ms=timestamp,
                            target=target.name,repetition=target.repetition,
                            position=asdict(current) if current else None,consistency=status,**trial_details)
                        index+=1
                        show(target.normalized,name+':sample',status)
                    capture_for(camera,duration,save,clock=clock)
                    if first:raise RuntimeError('当前目标没有采到帧；请增加采样时长或检查摄像头')
                    journal.event('sample_finished',software_ms(),**details)
                writer.close()
                journal.stage(name,'completed')
                journal.event('stage_completed',software_ms(),kind=name,frames=index)

            phase(SessionKind.CALIBRATION,cal,args.calibration_target_ms)
            journal.event('transition_started',software_ms())
            show(center,'transition',status)
            def transition(timestamp,frame):
                nonlocal status
                status=monitor.update(position(frame,timestamp),timestamp)
                show(center,'transition',status)
            capture_for(camera,3000,transition,clock=clock)
            journal.event('transition_finished',software_ms())
            phase(SessionKind.EVALUATION,evaluation,args.evaluation_target_ms)
        # Only mark success once writers and other resources have closed successfully.
        journal.finish('completed')
        return paths
    except BaseException as error:
        if journal is not None:
            try:
                journal.finish('cancelled' if isinstance(error,(CaptureCancelled,KeyboardInterrupt)) else 'error',str(error))
            except OSError as log_error:
                print(f'无法更新完成状态，请将这次录制视为未完成：{log_error}')
        raise
