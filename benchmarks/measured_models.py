"""Linux: QT_QPA_PLATFORM=offscreen python -m benchmarks.measured_models"""
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event


def main():
    import numpy as np
    import resource
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtCore import QTimer
    from surface_analyzer.generic_fit.measured_models import calculate
    from surface_analyzer.generic_fit.alignment import Feature
    from surface_analyzer.workers import TaskCancelled
    app = QApplication([])
    frame = dict(name='machine',origin=[0.,0.,0.],basis=np.eye(3))
    rc = np.indices((1000,1000)).reshape(2,-1).T
    x,y = rc.T*.01
    records = []
    for key,dz in [('A',.005),('B',0.)]:
        xyz = np.c_[x,y,.01*x+.02*y+.0001*x*y*y+dz]
        records.append(dict(snapshot=dict(xyz=xyz,frame_id=key,source_id=key,import_info={},
                            point_indices=np.arange(len(x)),matrix_rc=rc),
                            geometry=Feature('测点集',key,xyz.mean(0))))
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda:ticks.append(time.monotonic()))
    timer.start(20)
    with ThreadPoolExecutor(1) as worker:
        for stop in (1.,None):
            ticks.clear()
            cancel = Event()
            def check():
                if cancel.is_set():
                    raise TaskCancelled()
            start = time.monotonic()
            job = worker.submit(calculate,records,frame,'A − B',dict(confirmed=True,modes=[0,4]),check,cancel)
            while not job.done():
                app.processEvents()
                if stop and time.monotonic()-start>stop:
                    cancel.set()
                time.sleep(.005)
            elapsed = time.monotonic()-start
            try:
                result,ids,_,_ = job.result()
            except TaskCancelled:
                assert stop
                print('cancel latency s',elapsed-stop)
                continue
            assert len(ids)==len(x) and not stop
            print('points',len(ids),'max error µm',abs(result[ids,2]-.005).max()*1000,
                  'time s',elapsed,
                  'parent and child peak RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024,'ticks',len(ticks),
                  'max tick gap s',max(np.diff(ticks),default=0.))


if __name__=='__main__':
    main()
