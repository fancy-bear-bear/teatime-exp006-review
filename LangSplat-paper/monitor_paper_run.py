"""Read-only supervision of this one run; never restarts or changes training."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--interval',type=int,default=15)
    parser.add_argument('--scene',default='sofa')
    parser.add_argument('--pipeline_log',default='E:/langsplat-setup/official-paper-pipeline-cached.log')
    parser.add_argument('--preprocess_status',default=None)
    parser.add_argument('--preprocess_log',default=None)
    parser.add_argument('--metrics_folder',default='sofa-eval')
    parser.add_argument('--output',default='E:/langsplat-setup/official-live-monitor.json')
    args=parser.parse_args()
    root=Path('E:/langsplat-data/official/trained')
    log=Path(args.pipeline_log)
    output=Path(args.output)
    journal=output.with_suffix('.jsonl')
    previous_event=None
    while True:
        now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
        states={}
        for level in (1,2,3):
            p=root/f'{args.scene}_{level}'/'reproduction-status.json'
            try:states[str(level)]=json.loads(p.read_text())['status']
            except (FileNotFoundError,json.JSONDecodeError):states[str(level)]='pending'
        preparation={}
        if args.preprocess_status:
            try:preparation=json.loads(Path(args.preprocess_status).read_text())
            except (FileNotFoundError,json.JSONDecodeError):pass
        active_log=Path(args.preprocess_log) if preparation.get('status')!='completed' and args.preprocess_log else log
        with active_log.open('rb') as f:
            f.seek(max(0,active_log.stat().st_size-24000))
            tail=f.read().decode('utf-8',errors='replace')
        steps=re.findall(r'(\d+)/30000',tail)
        step=int(steps[-1]) if steps else None
        epochs=re.findall(r'(\d+)/100\s*\[',tail)
        ae_epoch=int(epochs[-1]) if epochs else None
        age=round(time.time()-active_log.stat().st_mtime,1)
        gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu',
                            '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
        metrics=root/args.metrics_folder/'metrics.json'
        record={'checked_at_beijing':now,'levels':states,'latest_logged_step':step,
                'autoencoder_epoch':ae_epoch,
                'log_age_seconds':age,'gpu_MiB_used_total_util_percent_temp_C':gpu.stdout.strip(),
                'metrics_available':metrics.exists()}
        record['preprocessing']={'status':preparation.get('status'),'completed':len(preparation.get('completed',[])),
                                 'total':preparation.get('views')}
        alerts=[]
        if 'failed' in states.values():alerts.append('training stage failed')
        if preparation.get('status')=='failed':alerts.append('preprocessing failed')
        if 'Traceback (most recent call last)' in tail[-12000:]:alerts.append('traceback in recent log')
        if age>180 and not metrics.exists():alerts.append('log unchanged for more than 180 seconds; inspect process')
        if re.search(r'Loss=\s*(?:nan|inf)',tail[-3000:],re.I):alerts.append('non-finite training loss')
        record['alerts']=alerts
        output.write_text(json.dumps(record,indent=2),encoding='utf-8')
        event=(tuple(states.values()),step//5000 if step is not None else None,
               record['preprocessing']['completed']//10,tuple(alerts),metrics.exists())
        if event!=previous_event:
            with journal.open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
            previous_event=event
        if metrics.exists() or 'failed' in states.values() or preparation.get('status')=='failed':break
        time.sleep(args.interval)


if __name__=='__main__':main()
