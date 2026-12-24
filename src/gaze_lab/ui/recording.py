"""Non-blocking capture hints; no predicted gaze feedback."""
import cv2
import numpy as np

from gaze_lab.contracts import Point2D


def render_recording(width: int, height: int, target: Point2D, *, stage: str,
                     status: dict, preview=None) -> np.ndarray:
    canvas = np.full((height, width, 3), 245, np.uint8)
    state = status['state']
    color = (40, 130, 40) if state == 'ok' else (30, 100, 200)
    lines = [stage, 'Position: ' + state,
             'Space: start' if stage == 'ready' else 'Keep looking at the target; recording continues',
             'Q / Esc: exit']
    for i, text in enumerate(lines):
        cv2.putText(canvas, text, (int(width*.05), int(height*.15)+i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
    if preview is not None and stage == 'ready':
        scale = min(width*.25/preview.shape[1], height*.22/preview.shape[0])
        pw, ph = max(1, int(preview.shape[1]*scale)), max(1, int(preview.shape[0]*scale))
        x,y = int(width*.70), int(height*.15)
        canvas[y:y+ph,x:x+pw] = cv2.resize(cv2.flip(preview,1),(pw,ph))
    # Draw last to preserve every existing target coordinate, including corners.
    cv2.circle(canvas, (int(target.x*(width-1)),int(target.y*(height-1))),14,(30,30,220),-1)
    return canvas
