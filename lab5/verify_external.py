import argparse
import json
import math
import os
import socket
from pathlib import Path
import subprocess

from operator_link import BIN, HOME, ROOT, launch_operator
from rgb_refinement import METHODS


def main():
    parser = argparse.ArgumentParser(description='Exercise the external 1CamPicker controller in Webots.')
    parser.add_argument('--gui',action='store_true',help='Open only the Webots editor')
    parser.add_argument('--capture',action='store_true',help='Capture the initial view, for choosing demo prompts')
    parser.add_argument('--prompt',nargs=2,type=int)
    parser.add_argument('--goal',nargs=2,type=int)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--ui-test',action='store_true',help='Drive the real Tk panel with replayed clicks')
    parser.add_argument('--scan-only',action='store_true',help='Check reconstruction without moving the selected object')
    parser.add_argument('--record-reconstruction',action='store_true',help='Save matched RGB frames, masks and camera poses for replay')
    parser.add_argument('--method',choices=tuple(METHODS),default='silhouettes')
    parser.add_argument('--part',choices=('PART0','PART1','PART2'),default='PART0',help='Expected object for the independent verifier')
    args=parser.parse_args()
    webots=BIN/'webots.exe'; world=ROOT/'webots/worlds/pick_place.wbt'
    if not webots.is_file(): parser.error(f'Webots not found: {webots}; set WEBOTS_HOME')
    if args.gui:
        subprocess.Popen([str(webots),str(world)])
        return 0
    if not args.capture and (args.prompt is None or (not args.scan_only and args.goal is None)):
        parser.error('--prompt U V and, for transfer, --goal U V required')
    phase='scan' if args.scan_only else 'transfer'
    if args.record_reconstruction and (not args.scan_only or args.capture or args.method!='silhouettes'):
        parser.error('--record-reconstruction requires --scan-only --method silhouettes')
    if args.method!='silhouettes' and not args.scan_only:
        parser.error('Experimental methods are for inspection only; add --scan-only')
    suffix='-rgb' if args.record_reconstruction else ''
    if args.method!='silhouettes': suffix+=f'-{args.method}'
    run=ROOT/'results'/('preview' if args.capture else f'{args.part.lower()}-{phase}{suffix}')
    run.mkdir(exist_ok=True,parents=True)
    (run/'self_collision_audit.json').unlink(missing_ok=True)
    for name in ('preview.png','picker.json','result.json','shape.ply','scan.npz','placed_rgb.png','grip.png','model.png','ui_live.json','four_views.npy','low_descent.json','reconstruction_input.npz'):
        (run/name).unlink(missing_ok=True)
    options=['--capture',str(run)] if args.capture else ['--verify',str(run),'--prompt',*map(str,args.prompt)]
    if args.scan_only: options.append('--scan-only')
    if args.record_reconstruction: options.append('--record-reconstruction')
    options.extend(['--method',args.method])
    if args.goal is not None: options.extend(['--goal',*map(str,args.goal)])
    if args.weights: options.extend(['--weights',str(args.weights.resolve())])
    if args.ui_test: options.append('--ui-test')
    with (run/'webots.log').open('w',encoding='utf-8') as webots_log, (run/'operator.log').open('w',encoding='utf-8') as operator_log:
        env=dict(os.environ,WEBOTS_HOME=str(HOME),PICKER_RUN_DIR=str(run),PICKER_EXPECT_PART=args.part)
        if args.capture: env['PICKER_CAPTURE_ONLY']='1'
        if args.ui_test: env['PICKER_WAIT_FOR_UI']='1'

        with socket.socket() as listener:
            listener.bind(('127.0.0.1',0)); port=listener.getsockname()[1]
        sim=subprocess.Popen([str(webots),'--batch',f'--port={port}','--mode=fast','--stdout','--stderr',str(world)],env=env,stdout=webots_log,stderr=subprocess.STDOUT)
        # The controller launcher waits for Webots' external-controller IPC.
        operator=None
        try:
            operator=launch_operator(*options,port=port,stdout=operator_log,stderr=subprocess.STDOUT)
            ret=sim.wait(timeout=180)
            operator.wait(timeout=15)
        finally:
            for proc in (operator,sim):
                if proc is not None and proc.poll() is None:
                    if os.name=='nt':
                        subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,check=False)
                if proc is not None and proc.poll() is None:
                    proc.terminate(); proc.wait(timeout=10)
    result=run/'result.json'
    if args.capture:
        print(run/'preview.png')
        return ret or (0 if (run/'preview.png').is_file() else 3)
    if not result.is_file(): return ret or 3
    data=json.loads(result.read_text(encoding='utf-8'))
    scan=run/'scan.npz'
    data['passed']=False
    if scan.is_file():
        import numpy as np
        from scan_acceptance import compare_scan
        truth=json.loads((run/'truth.json').read_text(encoding='utf-8'))
        with np.load(scan) as reconstruction:
            data['reconstruction']=compare_scan(reconstruction['vertices'],truth[args.part])
        if (run/'four_views.npy').is_file():
            data['four_views']=compare_scan(np.load(run/'four_views.npy'),truth[args.part])
        motion_ok=max(data['other_displacement_mm'].values(),default=0)<4
        if args.scan_only:
            motion_ok &= (data['picker']['status']=='scanned' and math.dist(data['initial_m'],data['final_m'])<.004)
        else:
            motion_ok &= (data['picker']['status']=='released' and data['xy_error_mm']<20 and
                          abs(data['initial_m'][2]-data['final_m'][2])<.008 and
                          math.dist(data['initial_m'][:2],data['final_m'][:2])>.05)
        data['passed']=bool(data['reconstruction']['passed'] and motion_ok)
    if args.ui_test:
        live=run/'ui_live.json'
        data['ui_live']=json.loads(live.read_text()) if live.is_file() else {'ticks':0,'updates':0}
        data['passed'] &= data['ui_live']['updates']>=5
        if args.method=='silhouettes':
            data['passed'] &= data['ui_live'].get('mesh_updates',0)>=3
            data['passed'] &= 0<data['ui_live'].get('max_live_faces',0)<=124
        else:
            data['passed'] &= data['ui_live'].get('final_mesh',False)
        if not args.scan_only:
            data['passed'] &= data['ui_live'].get('transfer_updates',0)>=5
    views=data['picker'].get('end_views',[])
    data['passed'] &= len(views)==3 and all(
        abs((v['measured_deg']-v['planned_deg']+180)%360-180)<1 and
        abs(math.dist(v['origin_m'],v['tcp_m'])-.1315)<.002 for v in views)
    result.write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(json.dumps(data,indent=2))
    return ret or (0 if data['passed'] else 2)


if __name__=='__main__': raise SystemExit(main())
