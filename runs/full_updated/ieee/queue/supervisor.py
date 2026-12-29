"""Single sequential queue. Relaunch this script to resume. No persistent power changes."""
from pathlib import Path
import os,time,sys,subprocess,ctypes,msvcrt,json,traceback
root=Path(__file__).resolve().parent
os.chdir(root)
def stamp():return time.strftime('%Y-%m-%d %H:%M:%S')
def save(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2))
    for i in range(20):
        try:temp.replace(path);return
        except PermissionError:time.sleep(.2)
    temp.replace(path)
tasks=[f'{stage}_{s}' for s in (101,202) for stage in ('sample','standard','score','filter')]
tasks+=['audit_42','audit_101','audit_202','train_303','train_404','runtime','scaling','sizes_42','sizes_101','sizes_202','kinases','summary']
def dependencies(t):
    stage,_,s=t.partition('_')
    dep={'standard':'sample','score':'standard','filter':'score','audit':'filter','sizes':'audit'}
    return [f'{dep[stage]}_{s}'] if stage in dep and t!='audit_42' else []
def run():
    log=root/'events.jsonl'
    done=root/'done'
    done.mkdir(exist_ok=True)
    failures={}
    power=ctypes.windll.kernel32.SetThreadExecutionState
    awake=bool(power(0x80000001))
    def report(task,state,**extras):
        rec=dict(time=stamp(),supervisor_pid=os.getpid(),awake_requested=awake,task=task,state=state,
                 completed=[t for t in tasks if (done/(t+'.json')).exists()],queue=tasks,failures=failures,**extras)
        save(root/'status.json',rec)
        with log.open('a') as f:f.write(json.dumps(rec)+'\n')
    try:
        for task in tasks:
            marker=done/(task+'.json')
            if marker.exists() and task!='summary':continue
            missing=[d for d in dependencies(task) if not (done/(d+'.json')).exists()]
            if missing:
                failures[task]='waiting for '+str(missing)
                report(task,'blocked')
                continue
            for attempt in range(1,4):
                try:
                    with (root/(task+'.log')).open('a') as f:
                        print(stamp(),task,'attempt',attempt,file=f,flush=True)
                        proc=subprocess.Popen([sys.executable,'-u',str(root/'worker.py'),task],stdout=f,stderr=subprocess.STDOUT,
                            env=dict(os.environ,QUEUE_TRY=str(attempt)))
                        report(task,'running',worker_pid=proc.pid,attempt=attempt)
                        rc=proc.wait()
                    if rc==0:
                        save(marker,dict(task=task,finished=stamp(),attempt=attempt))
                        report(task,'finished')
                        break
                    issue='exit '+str(rc)
                except Exception:issue=traceback.format_exc()
                if attempt<3:
                    report(task,'retrying',attempt=attempt,error=issue)
                    time.sleep(30*attempt)
                else:
                    failures[task]=issue
                    report(task,'failed')
        report('queue','incomplete' if failures else 'complete')
    finally:power(0x80000000)
if __name__=='__main__':
    with open('queue.lock','a+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run()
