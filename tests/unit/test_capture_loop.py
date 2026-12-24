import importlib

import pytest


def module():
    assert importlib.util.find_spec('gaze_lab.capture.loop'), 'continuous capture loop not implemented'
    return importlib.import_module('gaze_lab.capture.loop')


class Camera:
    def __init__(self):self.time=0;self.reads=0
    def read(self):
        self.time+=.1;self.reads+=1
        return round(self.time*1000),None


def test_continuously_reads_but_excludes_frame_returning_at_deadline():
    m=module();camera=Camera();saved=[]
    m.capture_for(camera,300,lambda t,f:saved.append(t),clock=lambda:camera.time,poll_key=lambda:-1)
    assert saved==[100,200]
    assert camera.reads==3


def test_waiting_can_drain_without_saving_and_cancel_quickly():
    m=module();camera=Camera()
    with pytest.raises(m.CaptureCancelled):
        m.capture_for(camera,1500,lambda t,f:None,clock=lambda:camera.time,poll_key=lambda:27)
    assert camera.reads==1


def test_zero_duration_does_not_read_and_negative_duration_rejected():
    m=module();camera=Camera()
    m.capture_for(camera,0,lambda t,f:None,clock=lambda:camera.time,poll_key=lambda:-1)
    assert camera.reads==0
    with pytest.raises(ValueError):m.capture_for(camera,-1,lambda t,f:None)
