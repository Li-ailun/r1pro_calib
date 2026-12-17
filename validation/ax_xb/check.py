"""Compare X^-1 A X against independently observed C_j C_i^-1. No calibration fitting."""
from collections import defaultdict
from itertools import combinations
import csv
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
import common_session as cs
from readme.calib_result import r1pro_camera as rc
import handeye as he
import lens
import mounts
import target
import vision
import workflow
from wrist_model import Arm, Model

URDF = rc.ROOT / "support/r1pro.urdf"
COMMON = ROOT / 'validation/common_01'
ROOTS = (ROOT / 'data', ROOT / 'data/wrist_handeye_02')
inv = np.linalg.inv


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def compare(gi, gj, ci, cj, x):
    a = inv(gj) @ gi
    obs = cj @ inv(ci)
    pred = inv(x) @ a @ x
    # The closure and B discrepancy must be the same rigid transform.
    err = inv(obs) @ pred
    np.testing.assert_allclose(err, inv(x @ obs) @ (a @ x), atol=2e-12, rtol=0)
    diff = (pred[:3, 3]-obs[:3, 3])*1000
    angle = float(np.rad2deg(Rotation.from_matrix(err[:3,:3]).magnitude()))
    return dict(A=a.tolist(), B_pred=pred.tolist(), B_pnp=obs.tolist(),
                B_pnp_inv_B_pred=err.tolist(), delta_xyz_mm=diff.tolist(),
                mm=float(np.linalg.norm(diff)), deg=angle)


def read_views(folder, cam, part, expected):
    info = cs.intrinsic(cam)
    board = workflow.recorded_board(folder)
    views, _ = vision.load_views(folder,board,info)
    views.sort(key=lambda v: v.meta['stamp_ns'])
    if [v.name for v in views] != expected or mounts._paired_images(folder) != set(expected):
        raise ValueError(f"Unexpected or missing images in {folder}")
    workflow.stamps(views)
    mounts.check_orientation(views,board)
    out = []
    for v in views:
        m = v.meta
        if (m["split"],m["camera"],m["stage"]) != (part,cam,"verify" if part=="common" else "handeye"):
            raise ValueError(str(folder/v.name))
        # Retain originally captured subpixel corners as primary measurements, re-detect from PNG as a check.
        uv = target.orient_corners(np.asarray(m['uv'],np.float32),board,m['origin_uv'])
        c = lens.pose(vision.View(v.name,v.xyz,uv,m),info)
        rerun = lens.pose(v,info)
        out.append((v, c, rerun))
    return out


def batches():
    head = read(ROOT/'results/handeye_head.json')
    for cam in ('head','left','right'):
        if cam != 'head':
            sessions = read(ROOT/f'results/wrist_optimized/{cam}_candidate.json')['sessions']
        for k,root in enumerate(ROOTS[:1] if cam=='head' else ROOTS):
            values = []
            for split in ('train','valid'):
                folder = root/'handeye'/split/cam
                if cam == 'head':
                    expected = [f'{n}.png' for n in head['sample_stamps_ns' if split=='train' else 'validation_stamps_ns']]
                else:
                    expected = sessions[k][split]
                values.extend(read_views(folder,cam,split,expected))
            yield cam, f'round_{k+1}', values
    session = cs.Session(COMMON)
    if any(session.remaining()):
        raise ValueError("common_01 incomplete")
    for site in cs.SITES:
        for cam in ('left','right'):
            expected = [f"{m['stamp_ns']}.png" for m in session.records[site][cam]]
            yield cam,site,read_views(COMMON/site/'extrinsics'/cam,cam,'common',expected)


def summary(rows):
    values = np.array([[v['mm'],v['deg']] for v in rows])
    return dict(pairs=len(rows), within_reference=int(np.sum((values[:,0]<=5)&(values[:,1]<=.5))),
                **{k:dict(mm=float(u),deg=float(v)) for k,(u,v) in zip(('median','p95','max'),np.percentile(values,[50,95,100],axis=0))})


def run():
    cv.setNumThreads(3)
    bot = he.Robot(URDF)
    head = read(rc.ROOT/'extrinsic_param/head.json')
    X = {'head':np.array(head['T_torso_link4_head_left_optical'])}
    np.testing.assert_allclose(X['head'],read(ROOT/'results/handeye_head.json')['transforms'][he.KEYS['head']],atol=1e-12)
    arms = {cam:Arm(URDF,cam) for cam in ('left','right')}
    models = {}
    apis = {ver:rc.Cameras(ver) for ver in ('rigid','joint')}
    for cam,arm in arms.items():
        for ver in apis:
            m = read(rc.ROOT/f'extrinsic_param/{ver}/wrist_{cam}.json')
            if m != read(ROOT/f'results/wrist_optimized/{cam}_candidate.json')[ver]['model']:
                raise ValueError('Package and original model differ')
            model = models[cam,ver] = Model.restore(arm,m)
            X[cam+'_'+ver] = model.X
    pairs, frames = [], {}
    for cam, batch, data in batches():
        views = [a[0] for a in data]
        mounts.check_orientation(views,views[0].meta['board'])
        if cam != 'head':
            mounts.check_static_torso(views)
            mounts.check_wrist_samples(bot,cam,views,[])
        versions = ['shared'] if cam=='head' else list(apis)
        ids = []
        for v,c,new_c in data:
            id = f"{cam}/{batch}/{v.name}"
            m = v.meta
            t = mounts.torso_pose(v)
            torso = bot.fk('torso',t)
            ids.append(id)
            frames[id] = dict(C=c.tolist(), C_redetected=new_c.tolist(), part=m['split'], G={})
            for ver in versions:
                api = apis['rigid' if cam=='head' else ver]
                if cam=='head':
                    g,x = torso, X['head']
                else:
                    model = models[cam,ver]
                    arm = arms[cam]
                    q = np.array(m['q'],float)
                    eff = model.adjust(q,arm.gravity(q,t))
                    g = torso @ bot.fk(cam+'_arm',eff)
                    x = model.X
                check = api.pose(cs.NAMES[cam],t,m.get('q'))
                np.testing.assert_allclose(g@x,check.base_camera,rtol=0,atol=1e-11)
                frames[id]['G'][ver] = g.tolist()
        for i,j in combinations(range(len(data)),2):
            vi,ci,di = data[i]
            vj,cj,dj = data[j]
            split = vi.meta['split'] if vi.meta['split']==vj.meta['split'] else 'mixed'
            for ver in versions:
                xid = cam if cam=='head' else cam+'_'+ver
                gi,gj = (np.array(frames[ids[k]]['G'][ver]) for k in (i,j))
                p = compare(gi,gj,ci,cj,X[xid])
                recheck = he.error(dj@inv(di),np.array(p['B_pred']))
                pairs.append(dict(group=split,camera=cam,version=ver,batch=batch,i=ids[i],j=ids[j],
                                  X_key=xid,**p,png_mm=recheck['mm'],png_deg=recheck['deg']))
    groups = defaultdict(list)
    for p in pairs:
        groups['/'.join(p[k] for k in ('group','camera','version'))].append(p)
    stats = {k:summary(rows) for k,rows in groups.items()}
    result = dict(pack_sha256=cs.fingerprint(),frame='base_link',matrix_length_unit='m',
                  convention='i earlier than j; G=T_base_mount, C=T_optical_board, X=T_mount_optical; A=inv(Gj)Gi, B_pnp=Cj inv(Ci), B_pred=inv(X)AX',
                  summary=stats, X={k:x.tolist() for k,x in X.items()},frames=frames,pairs=pairs)
    (OUT/'matrices.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    with (OUT/'pairs.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out = csv.writer(f)
        out.writerow(['group','camera','version','batch','i','j','mm','deg','dx_mm','dy_mm','dz_mm','png_mm','png_deg'])
        for p in pairs:
            out.writerow([p[k] for k in ('group','camera','version','batch','i','j','mm','deg')]+p['delta_xyz_mm']+[p['png_mm'],p['png_deg']])
    print('frames',len(frames),'comparisons',len(pairs))
    for key,g in stats.items():
        print(f"{key:21} {g['within_reference']:3}/{g['pairs']:<3}",*(f"{g[k]['mm']:.4f} mm / {g[k]['deg']:.4f}°" for k in ('median','max')))
    print("PNG replay max change",np.max([[abs(p['mm']-p['png_mm']),abs(p['deg']-p['png_deg'])] for p in pairs],axis=0))


if __name__=='__main__':
    run()
