"""Record paired calibration and center/upper-target diagnostic sessions."""

from gaze_lab.apps import record_pair
from gaze_lab.session.upper_schedule import UPPER_PROTOCOL_ID, build_upper_schedule


def build_parser():
    parser = record_pair.build_parser()
    parser.prog = 'python -m gaze_lab.apps.record_upper'
    parser.description = '同一窗口连续录制五点标定与中心／上方目标交替诊断；位置提示不暂停、不删帧'
    return parser


def run(args, **dependencies) -> int:
    print('请先整理头发、固定电脑位置并坐稳，再按空格。')
    print('准备与建基准之外约需 2 分钟：五点标定后，中心与上方目标交替出现。')
    print('按 Q/Esc 可中止，已保存的数据会保留；重录请换一个新的 session-id。')
    return record_pair.run(
        args,
        evaluation_schedule=build_upper_schedule(seed=args.seed),
        evaluation_protocol=UPPER_PROTOCOL_ID,
        **dependencies,
    )


def main(argv=None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
