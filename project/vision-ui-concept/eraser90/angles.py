"""Angles are the long axis in base XY, modulo 180. No I/O to a robot."""
import math
import numpy as np


def angle_error(actual, target):
    # Positive is counter-clockwise from +X towards +Y. Preserve +90 on ties.
    if not all(type(v) in (int,float) and math.isfinite(v) for v in (actual,target)):
        raise ValueError("긴 변 각도가 불확실합니다.")
    d=(actual-target)%180
    return round(d-180 if d>90 else d, 6)


def settings(request):
    target,tol,method=(request.get(k) for k in ("target","tol","method"))
    if not all(type(v) in (int,float) and math.isfinite(v) for v in (target,tol)):
        raise ValueError("목표와 허용 오차는 숫자로 지정하세요.")
    if not (-180<=target<=180 and 0.5<=tol<=45 and method in ("pre","post","auto")):
        raise ValueError("목표 -180~180°, 허용 오차 0.5~45°, 방식 1·2·자동 중에서 선택하세요.")
    return dict(target=target,tol=tol,method=method)


def combinations(yaw, cfg, ref, bounds):
    turn=angle_error(cfg["target"],yaw)
    if cfg["method"]=="pre":
        starts=[ref-turn]
    elif cfg["method"]=="post":
        starts=[ref]
    else:
        # 3 identical jaws. Search a full 120 degree period and include both exact anchors.
        starts=[ref,ref-turn]+[ref+i for i in range(-60,60,5)]
    out=[]
    for pick in dict.fromkeys(round(v,6) for v in starts):
        place=round(pick+turn,6)
        if all(bounds[0]<=a<=bounds[1] for a in (pick,place)):
            out.append(dict(pick=pick,place=place,turn=turn))
    return out


def inspect_result(before, after, cfg, position_ok):
    if not position_ok or after is None:
        return "unknown",None
    a,b=before.get("yaw_base_deg"),after.get("yaw_base_deg")
    if a is None or b is None:
        return "unknown",None
    err=angle_error(b,cfg["target"])
    return ("ok" if abs(err)<=cfg["tol"] else "ng"),err


def reachable(engine,root,limits,poses):
    view=engine._load_robot_view(root)
    if view is None:
        return None
    dh=view.load_dh()
    offset,q=engine._flange_from_tip(view,dh,True,limits)
    if q is None:
        return None
    wrist=[]
    for pose in poses:
        goal=view.pose_matrix(view.pose6(pose)) @ offset
        joints,ok=view.linear_steps(dh,q,goal)
        if not ok or not np.isfinite(joints).all():
            return None
        q=joints[-1]
        wrist.append(round(float(q[5]),2))
    return wrist


def select(engine, root, cfg, details):
    """Supply only two Rz angles to D9. Keep every D9 check on the actual chosen path."""
    def choose(mp,raw,target,spot,limits,prefs):
        if raw["name"]!="eraser" or not prefs.get("GRIP_DEPTH_MM"):
            raise SystemExit("지우개 설정과 파지 깊이를 확인하세요.")
        ref=limits.tool_rotation_deg[2]
        yaw=raw.get("yaw_base_deg")
        options=combinations(yaw,cfg,ref,mp.WRIST_RZ_RANGE_DEG)
        if not options:
            raise SystemExit("회전에 필요한 Rz가 허용 범위를 벗어납니다.")
        jaw=engine._load_gripper_io(root)
        check=engine._load_grasp_check(root)
        if raw["name"] in jaw.SOFT_CLASSES or check.JAW_COUNT!=3:
            raise SystemExit("지우개에는 3지 일반 파지 검사가 필요합니다.")
        baseline=mp.make_path(target,spot,limits.tool_rotation_deg)
        baseline,depth=engine._lower_for_grip(root,True,prefs,"eraser",target,spot,baseline)
        if depth is None:
            raise SystemExit("파지 깊이 없음")
        z=baseline[1][1].z_mm
        xyz,mask=check.scene_points(root)
        x,y=raw["x_mm"],raw["y_mm"]
        opened,closed=jaw.JAW_OPEN_DIAMETER_MM,jaw.JAW_CLOSED_DIAMETER_MM
        width,thick=jaw.JAW_WIDTH_MM,jaw.JAW_THICK_MM
        radius=math.hypot(opened/2+thick,width/2)+1
        # Map the programmed release point back to the uncorrected camera map.
        px=spot["x_mm"]-(target["x_mm"]-x)
        py=spot["y_mm"]-(target["y_mm"]-y)
        near_place=(xyz[0]-px)**2+(xyz[1]-py)**2<=radius**2
        dest,dest_mask=xyz[:,near_place],mask[near_place]
        release_z=baseline[4][1].z_mm
        local=(xyz[0]-x)**2+(xyz[1]-y)**2<=radius**2
        xyz,mask=xyz[:,local],mask[local]
        high=mask & (xyz[2]>z)
        if not high.any():
            raise SystemExit("파지 높이에서 지우개의 깊이 점을 확인할 수 없습니다.")
        candidates=[]
        failures=[]
        for opt in options:
            start=opt["pick"]+mp.JAW_OFFSET_FROM_TOOL_X_DEG
            blocked=check.blocked_jaws(xyz,mask,x,y,z,start,opened,thick,width)
            blocked+=check.blocked_paths(xyz,mask,x,y,z,start,opened,width,closed)
            end=opt["place"]+mp.JAW_OFFSET_FROM_TOOL_X_DEG
            blocked+=["놓는 곳 "+msg for msg in check.blocked_jaws(
                dest,dest_mask,px,py,release_z,end,opened,thick,width)]
            if blocked:
                failures.append(blocked[0])
                continue
            # Smaller spread of first-contact radii favors simultaneous closure.
            radii=[]
            for _,along,across in check._jaw_views(xyz,x,y,start):
                lane=high & (np.abs(across)<=width/2) & (along>=closed/2) & (along<opened/2)
                if lane.any():
                    radii.append(float(np.max(along[lane])))
            if len(radii)!=3:
                continue
            gap=max(radii)-min(radii)
            travel=abs(opt["pick"]-ref)+abs(opt["place"]-ref)
            candidates.append((gap+0.02*travel,gap,opt))
        for _,gap,opt in sorted(candidates,key=lambda c:c[0]):
            rx,ry,_=limits.tool_rotation_deg
            poses=[mp.robot_io.Pose(p.x_mm,p.y_mm,p.z_mm,(rx,ry,opt["pick" if i<3 else "place"]))
                   for i,(_,p,_) in enumerate(baseline)]
            last=poses[-1]
            if last.z_mm < limits.workspace_mm[2][1]:
                poses.append(mp.robot_io.Pose(last.x_mm,last.y_mm,limits.workspace_mm[2][1],last.rotation_deg))
            wrist=reachable(engine,root,limits,poses)
            if wrist is None:
                continue
            details.update(opt, feasible=len(candidates), checked=len(options), contact_gap_mm=round(gap,2), j6=wrist[:6])
            return opt["pick"],opt["place"]
        reason=failures[0] if failures and not candidates else "연속 경로를 풀 수 없습니다."
        raise SystemExit("파지·도달 검사 통과 후보 없음. "+reason)
    return choose

