import argparse
from pathlib import Path
import shlex

import cv2

from gaze_lab.capture.loop import CaptureCancelled
from gaze_lab.capture.pair_run import run_pair


def build_parser() -> argparse.ArgumentParser:
    parser=argparse.ArgumentParser(description='同一窗口连续录制标定与独立验证；位置提示不暂停、不删帧')
    parser.add_argument('--participant',required=True)
    parser.add_argument('--session-id',required=True,help='运行名称，自动追加 -CAL 和 -EVAL')
    parser.add_argument('--output',type=Path,default=Path('data/raw'))
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--model',type=Path,default=Path('models/face_landmarker.task'))
    parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--screen-width',type=int,default=1280)
    parser.add_argument('--screen-height',type=int,default=720)
    parser.add_argument('--settle-ms',type=int,default=1500)
    parser.add_argument('--calibration-target-ms',type=int,default=3000)
    parser.add_argument('--evaluation-target-ms',type=int,default=2500)
    return parser


def run(args, **dependencies) -> int:
    print('坐稳后按空格，先看中心以建立位置基准；随后只跟随红色目标。')
    print('自动完成标定和验证，中途不用操作终端。Q/Esc 退出，部分数据保留。')
    print('位置提示：ok=范围内，checking=确认中，move_back=位置/大小偏离，unknown=无法判断。')
    print('提示不暂停、不删帧，也不代表视线精度已达标。')
    try:
        paths=run_pair(args,**dependencies)
    except (CaptureCancelled,KeyboardInterrupt):
        print('已取消。若已生成会话，部分数据会保留；重试请使用新的 session-id。')
        return 130
    except (OSError,ValueError,RuntimeError,cv2.error) as error:
        print(f'录制未完成：{error}')
        return 1
    print(f"录制完成：{paths['calibration']} 和 {paths['evaluation']}")
    print('录制完成不等于标定质量通过。下一步生成标定文件（请使用未存在的 profile 名称）：')
    print(shlex.join(['uv','run','gaze-calibrate','--session',str(paths['calibration']),
        '--profile',str(Path('profiles')/(args.session_id+'-roll-v3.json')),'--model',str(args.model)]))
    return 0


def main(argv=None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
