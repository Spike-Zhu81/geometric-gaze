import numpy as np

from gaze_lab.apps import record
from gaze_lab.session.io import iter_session_observations


def test_legacy_record_drains_wait_frames_without_saving_them(tmp_path,monkeypatch):
    state={'time':0,'delays':[],'timestamps':[]}
    class Camera:
        width,height,fps=64,48,10
        def __enter__(self):return self
        def __exit__(self,*exc):pass
        def read(self):
            state['time']+=.1
            timestamp=round(state['time']*1000)
            state['timestamps'].append(timestamp)
            return timestamp,np.zeros((48,64,3),np.uint8)
    monkeypatch.setattr(record,'Camera',lambda i:Camera())
    monkeypatch.setattr(record,'monotonic',lambda:state['time'])
    for key in ('namedWindow','setWindowProperty','imshow','destroyWindow'):
        monkeypatch.setattr(record.cv2,key,lambda *a:None)
    monkeypatch.setattr(record.cv2,'waitKey',lambda delay:state['delays'].append(delay) or -1)
    args=record.build_parser().parse_args(['--participant','P01','--kind','calibration','--session-id','Test',
        '--output',str(tmp_path),'--camera','0','--seed','7','--settle-ms','200','--target-ms','400'])
    assert record.run(args)==0
    obs=list(iter_session_observations(tmp_path/'P01/Test'))
    assert set(state['delays'])=={1}
    assert len(state['timestamps'])>len(obs)
    assert obs[0].timestamp_ms>=300
