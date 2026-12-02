#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
xgrids_to_pipeline_for_k2.py
============================
把 XGRIDS（其域）Lixel K2 的一次采集目录适配成 lidar_data_parser_for_K2.py 的输入布局。

输入（一次采集目录，如 <data_dir>/9-白色的车-快/）：
    <data_dir>/<name>.xbin              XBAG 容器（视频流 + 标定包）
    <data_dir>/project_data/poses.csv  LIO 实时轨迹（秒, x y z qx qy qz qw）
    <data_dir>/map.las                 SLAM 彩色点云地图

输出（--output_dir，默认 <data_dir>/pipeline_input）：
    cameras/left/<ns>.jpg     鱼眼帧（JPEG，文件名=纳秒时间戳）
    cameras/right/<ns>.jpg    鱼眼帧
    cameras/front/<ns>.jpg    针孔帧
    info/calibration.json     kb4/OPENCV 内参 + transform_from_lidar + imu 杆臂
    odom-realtime.csv         poses.csv 时间戳 ×1e9（纳秒）
    colorized-realtime.las    map.las 硬链接/复制
    frames_ts.csv             每帧时间戳对照（cam, frame_tag, ts_ns）
    xbin_configs/             xbin 里的原始标定文件（原样落盘，便于排查）
    validation/               可选（--validate）：点云 → 图像投影叠加
    adapter_summary.json      本次适配使用的各项参数

用法
----
    # 1) 适配
    python lidar_tools/xgrids_to_pipeline_for_k2.py \\
        --data_dir   <采集目录> \\
        --output_dir <采集目录>/pipeline_input

    # 2) 构建 COLMAP 模型（三路相机 + LiDAR 点云 + odom 位姿）
    python lidar_tools/lidar_data_parser_for_K2.py \\
        --data_dir   <采集目录>/pipeline_input \\
        --output_dir <采集目录>/colmap \\
        --axis_align none --fmt bin

外参方向
--------
其域 extrinsic_camera_lidar.yaml 的 transform 方向无文档，本脚本对两种假设
(A: transform=T_lc 相机在激光系中的位姿; B: 为其逆) 都能生成投影验证图，
人工目检后通过 --extrinsic_mode a|b 定版（默认 b，K2 实测正确）。

相机 1/2 的外参 = 相机 0 外参 与 camera.yaml 中 camera_N.camera_pose 的串联，
串联方向同样给两种假设（--cam1_chain left|right）。

IMU -> LiDAR 杆臂（容易漏，漏了会整体错位）
------------------------------------------
project_data/poses.csv 是 LIO 输出的 body(IMU) 位姿，不是激光位姿；点云 map.las
却是用激光位姿建起来的。lidar_data_parser_for_K2.py 的链路是

    T_wc = T_world_body @ T_il @ T_lc,      T_il 来自 calibration.json 的 imu 段

因此本脚本必须把 extrinsic_imu_lidar.yaml 写进 calibration.json 的 "imu"：
漏掉 T_il 会把相机整体平移 |t_il| ≈ 9 cm（z 方向约 8 cm、沿轨迹几乎恒定），
表现就是"点云和图像位姿之间有一个系统性的 z 偏移"。用 --imu_extrinsic_mode
切换 yaml 方向（默认 imu_to_lidar，与 extrinsic_camera_lidar.yaml 同约定），
--imu_extrinsic_mode none 可退回旧行为（不加杆臂）。

坐标约定
--------
--axis_align 在本脚本里只作用于 --validate 的叠图，必须与解析器保持一致：
K2 用 none（extrinsic 算出的相机系已是 X 右/Y 下/Z 前），K1 实测需要 z180。
真正的图像位姿由 lidar_data_parser_for_K2.py 生成。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.unicode_paths import imread as unicode_imread, imwrite as unicode_imwrite

# xbin 里视频记录的轮转顺序 -> 相机名（流索引，与 camera.yaml 的编号不是一回事）
#
# K2 实测记录顺序是 front -> camera_1 -> camera_0，不是 front -> camera_0 -> camera_1。
# 与 xgrids_to_sfm_for_k2.py 同一结论：按旧映射时 left/right 互换，位姿差 179.5° / 7.4 cm
# （两台背靠背鱼眼），交换后与独立 SfM 重建差 0.6° / 1.3 cm。设备记录顺序不同则交换这两个名字。
STREAM_CAMERAS = ((1, "right"), (2, "left"), (0, "front"))
# camera.yaml 里的 camera_N 编号 -> 相机名
CONFIG_CAMERAS = ((0, "left"), (1, "right"), (2, "front"))
STREAM_OF_CAMERA = {name: stream for stream, name in STREAM_CAMERAS}


# ---------------------------------------------------------------------------
# xbag reader (import from extract_xbag.py)
# ---------------------------------------------------------------------------
def load_xbag_module(xbag_script: Path):
    spec = importlib.util.spec_from_file_location("extract_xbag", str(xbag_script))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# minimal yaml value scraping (configs are simple flat files)
# ---------------------------------------------------------------------------
def yaml_key_list(text: str, key: str):
    """Return list of floats for `key:` given as inline [..] or '- v' items."""
    m = re.search(rf"^\s*{re.escape(key)}:\s*\[(.*?)\]", text, re.M | re.S)
    if m:
        body = m.group(1)
        return [float(x) for x in body.replace("\n", " ").split(",") if x.strip()]
    m = re.search(rf"^\s*{re.escape(key)}:\s*\n((?:\s*-\s*[^\n]+\n?)+)", text, re.M)
    if not m:
        return None
    vals = []
    for line in m.group(1).splitlines():
        mm = re.match(r"\s*-\s*(\S+)", line)
        if mm:
            vals.append(float(mm.group(1)))
    return vals


def yaml_key_scalar(text: str, key: str):
    m = re.search(rf"^\s*{re.escape(key)}:\s*([^\n\[]+)$", text, re.M)
    return m.group(1).strip() if m else None


def parse_camera_yaml(text: str):
    """camera.yaml -> {camera_N: {intrinsic, distortion, camera_pose, width, height, camera_model}}"""
    cams = {}
    pattern = r"^(camera_\d+):\n(.*?)(?=^camera_\d+:|^calibrated:|\Z)"
    for match in re.finditer(pattern, text, re.M | re.S):
        sec, body = match.group(1), match.group(2)
        model_match = re.search(r"camera_model:\s*(\w+)", body)
        cams[sec] = dict(
            intrinsic=yaml_key_list(body, "intrinsic"),
            distortion=yaml_key_list(body, "distortion"),
            camera_pose=yaml_key_list(body, "camera_pose"),
            width=int(float(yaml_key_scalar(body, "image_width"))),
            height=int(float(yaml_key_scalar(body, "image_height"))),
            camera_model=model_match.group(1) if model_match else "kb4",
        )
    return cams


def sort_yaml_content(content: bytes) -> bytes:
    """Sort YAML mapping keys recursively while preserving sequence order."""
    parsed = yaml.safe_load(content.decode("utf-8"))
    return yaml.safe_dump(
        parsed, allow_unicode=True, sort_keys=True, default_flow_style=False
    ).encode("utf-8")


# ---------------------------------------------------------------------------
# xbin walking: video frames + config bundle
# ---------------------------------------------------------------------------
def walk_xbin(xbag_mod, xbin_path: Path):
    """遍历 XBAG，返回 (frames, configs)。

    frames  [(stream_idx, ts_ns, h264_annexb_au), ...]
        stream_idx 是按"视频记录轮转顺序 % 3"推出的流索引（0/1/2），
        再经 STREAM_CAMERAS 映射到 left/right/front；xbin 里没有显式的相机编号。
    configs {文件名: 内容字节}，含 camera.yaml / extrinsic_*.yaml / imu.yaml 等。
    """
    Xbag = xbag_mod.Xbag
    pb = xbag_mod.pb
    x = Xbag(str(xbin_path))
    _, front_end = x.header_msg()
    rec_start = x.first_record_off(front_end)
    video_rec_count = 0
    frames = []
    configs = {}

    for rec in x.records(rec_start):
        if rec["topic"] == 5:  # 视频 / 激光混流
            envelopes = [env for fld, wire, env in pb(rec["payload"])
                         if fld == 1 and wire == 2]
            rec_is_video = False
            parsed = []
            for env in envelopes:
                inner = pb(env)
                vdata = next((v2 for f2, w2, v2 in inner if f2 == 5 and w2 == 2), None)
                if vdata is not None and vdata[:4] == b"\x00\x00\x00\x01":
                    hdr = next((v2 for f2, w2, v2 in inner if f2 == 1), None)
                    hf = dict((f2, v2) for f2, w2, v2 in pb(hdr) if w2 == 0) if hdr else {}
                    parsed.append((hf.get(2), vdata))  # ts 单位 0.5us
                    rec_is_video = True
            if rec_is_video:
                cam = video_rec_count % 3
                video_rec_count += 1
                for ts_half_us, au in parsed:
                    frames.append((cam, int(ts_half_us) * 500, au))  # -> ns
        elif rec["topic"] in (6, 7):  # 标定/配置包
            for fld, wire, item in pb(rec["payload"]):
                if fld != 1 or wire != 2:
                    continue
                name = content = None
                for f2, w2, v2 in pb(item):
                    if f2 == 2 and w2 == 2:
                        name = v2.decode("utf-8", "replace")
                    elif f2 == 3 and w2 == 2:
                        content = v2
                if name and content:
                    configs[os.path.basename(name)] = content

    frames.sort(key=lambda f: (f[0], f[1]))
    return frames, configs


# ---------------------------------------------------------------------------
# frame decode: one ffmpeg pass per camera, then rename to ns timestamps
# ---------------------------------------------------------------------------
def decode_camera_frames(frames, cam, ffmpeg: str, work_dir: Path, out_dir: Path,
                         jpeg_quality: int = 2, max_frames: int = 0):
    cam_frames = [f for f in frames if f[0] == cam]
    cam_frames.sort(key=lambda f: f[1])
    if max_frames > 0:
        cam_frames = cam_frames[:max_frames]
    if not cam_frames:
        return []
    tmp = work_dir / f"_cam{cam}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    stream = tmp / "stream.h264"
    with open(stream, "wb") as w:
        for _, _, au in cam_frames:
            w.write(au)
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(stream),
         "-q:v", str(jpeg_quality), str(tmp / "f_%05d.jpg")],
        check=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    jpgs = sorted(tmp.glob("f_*.jpg"))
    assert len(jpgs) == len(cam_frames), \
        f"decoded {len(jpgs)} != frames {len(cam_frames)} for cam{cam}"
    ts_table = []
    for frame, jpg in zip(cam_frames, jpgs):
        ts_ns = frame[1]
        shutil.move(str(jpg), str(out_dir / f"{ts_ns}.jpg"))
        ts_table.append((cam, jpg.stem, ts_ns))
    shutil.rmtree(tmp)
    return ts_table


# ---------------------------------------------------------------------------
# extrinsic assembly
# ---------------------------------------------------------------------------
def mat4(vals):
    return np.array(vals, dtype=np.float64).reshape(4, 4)


def inv4(T):
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def build_T_lc(extrinsic_vals, cam_pose_vals, cam_idx: int,
               extrinsic_mode: str, cam1_chain: str):
    """Return T_lc: camera pose in lidar frame (p_lidar = T_lc @ p_cam)."""
    T_ext = mat4(extrinsic_vals)
    T_lc0 = T_ext if extrinsic_mode == "a" else inv4(T_ext)
    if cam_idx == 0:
        return T_lc0
    T_n0 = mat4(cam_pose_vals)  # camera_N pose in camera_0 frame (assumed)
    if cam1_chain == "left":
        return T_lc0 @ T_n0
    return T_lc0 @ inv4(T_n0)


def T_lc_to_transform_from_lidar(T_lc):
    """calibration.json wants p_cam = T @ p_lidar (inverse of T_lc)."""
    T_cl = inv4(T_lc)
    return {
        "rotation": T_cl[:3, :3].tolist(),
        "position": T_cl[:3, 3].tolist(),
    }


def build_imu_extrinsic(cfg_bytes: bytes, imu_extrinsic_mode: str):
    """把 extrinsic_imu_lidar.yaml 转成 calibration.json 需要的 imu 段。

    下游 lidar_data_parser_for_K2.py 的链路是 T_wc = T_world_body @ T_il @ T_lc，
    其中 T_il 由 imu[0].lidar_to_imu_transform 取逆得到。所以这里必须写 T_li
    (p_imu = T_li @ p_lidar)，否则 body/IMU 位姿会被直接当成激光位姿用，
    所有相机位置会整体偏掉一个 |t_il| ≈ 9 cm 的常向量（表现为与点云的系统性错位）。

    imu_extrinsic_mode:
      imu_to_lidar (默认) —— yaml 与 extrinsic_camera_lidar.yaml 同约定，是 imu->lidar
      lidar_to_imu        —— yaml 是 lidar->imu，需要先取逆
    返回 (imu_entries, T_il)。
    """
    if imu_extrinsic_mode not in ("imu_to_lidar", "lidar_to_imu"):
        raise ValueError(f"unsupported imu_extrinsic_mode: {imu_extrinsic_mode}")
    T = mat4(yaml_key_list(cfg_bytes.decode("utf-8", "replace"), "transform"))
    if imu_extrinsic_mode == "imu_to_lidar":
        T_il, T_li = T, inv4(T)
    else:
        T_il, T_li = inv4(T), T
    return [{
        "name": "imu0",
        "source": "extrinsic_imu_lidar.yaml",
        "lidar_to_imu_transform": {
            "rotation": T_li[:3, :3].tolist(),
            "position": T_li[:3, 3].tolist(),
        },
    }], T_il


# ---------------------------------------------------------------------------
# validation: project the point cloud into the frames
# ---------------------------------------------------------------------------
def load_poses(poses_csv: Path):
    data = np.loadtxt(str(poses_csv), delimiter=",", comments="#")
    ts = data[:, 0] * 1e9  # ns
    return ts, data[:, 1:4], data[:, 4:8]


def interp_pose(t_query, ts, xyz, quat):
    from scipy.spatial.transform import Slerp, Rotation as R
    x = np.interp(t_query, ts, xyz[:, 0])
    y = np.interp(t_query, ts, xyz[:, 1])
    z = np.interp(t_query, ts, xyz[:, 2])
    r = Slerp(ts, R.from_quat(quat))([t_query])[0]
    T = np.eye(4)
    T[:3, :3] = r.as_matrix()
    T[:3, 3] = [x, y, z]
    return T


def project_points(pts_cam, cfg):
    """按相机模型把 Nx3 相机系点投到像素坐标（kb4 鱼眼 / OPENCV 针孔）。"""
    import cv2
    pts = pts_cam.reshape(-1, 1, 3).astype(np.float64)
    fx, fy, cx, cy = cfg["intrinsic"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    D = np.array(cfg["distortion"], dtype=np.float64)
    if cfg.get("camera_model", "kb4") == "kb4":
        uv, _ = cv2.fisheye.projectPoints(pts, np.zeros(3), np.zeros(3), K, D)
    else:
        uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, D)
    return uv.reshape(-1, 2)


# 与 lidar_data_parser_for_K2.align_to_colmap_axis 保持一致：右乘在相机系上
AXIS_FIX = {
    "none": np.eye(4),
    "x180": np.diag([1.0, -1.0, -1.0, 1.0]),
    "y180": np.diag([-1.0, 1.0, -1.0, 1.0]),
    "z180": np.diag([-1.0, -1.0, 1.0, 1.0]),
}


def make_validation_overlays(las_path, poses_csv, frames, cams_cfg, extrinsic_vals,
                             extrinsic_mode, cam1_chain,
                             out_dir: Path, frame_index: int, n_points: int = 60000,
                             axis_align: str = "none", T_il=None):
    """把 map.las 采样点按当前链路投到三路图像上，用于目检外参方向。

        T_wc = T_wl(odom) @ T_il(IMU->LiDAR) @ T_lc @ R_fix(axis_align)

    与 lidar_data_parser_for_K2.py 的 build_camera_pose + align_to_colmap_axis 一致。
    """
    import cv2
    import laspy

    fix = AXIS_FIX[axis_align]
    (out_dir / "validation").mkdir(parents=True, exist_ok=True)
    ts, xyz, quat = load_poses(poses_csv)
    las = laspy.read(str(las_path))
    stride = max(1, len(las.x) // n_points)
    P = np.vstack([las.x, las.y, las.z]).T.astype(np.float64)[::stride]
    rgb = np.vstack([las.red, las.green, las.blue]).T.astype(np.float64)[::stride]
    if rgb.max() > 255:
        rgb /= 256.0
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    results = {}
    for cam_idx, cam_name in CONFIG_CAMERAS:
        cam_frames = [f for f in frames if f[0] == STREAM_OF_CAMERA[cam_name]]
        if not cam_frames:
            continue
        ts_ns = cam_frames[min(frame_index, len(cam_frames) - 1)][1]
        cfg = cams_cfg[f"camera_{cam_idx}"]
        T_wl = interp_pose(ts_ns, ts, xyz, quat)          # body pose in world
        T_lc = build_T_lc(extrinsic_vals, cfg["camera_pose"], cam_idx,
                          extrinsic_mode, cam1_chain) @ fix
        if T_il is not None:
            T_lc = T_il @ T_lc
        T_cw = inv4(T_wl @ T_lc)                          # world -> camera

        Pc = (T_cw[:3, :3] @ P.T).T + T_cw[:3, 3]
        front = Pc[:, 2] > 0.1
        uv = project_points(Pc[front], cfg)
        W, H = cfg["width"], cfg["height"]
        inb = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)

        img = unicode_imread(out_dir / "cameras" / cam_name / f"{ts_ns}.jpg")
        vis = cv2.resize(img, (1000, 750)) if img is not None else \
            np.zeros((750, 1000, 3), np.uint8)
        sx, sy = 1000.0 / W, 750.0 / H
        for (u, v), c in zip(uv[inb][::2], rgb[front][inb][::2]):
            cv2.circle(vis, (int(u * sx), int(v * sy)), 1,
                       (int(c[2]), int(c[1]), int(c[0])), -1)
        n_in, n_front = int(inb.sum()), int(front.sum())
        results[cam_name] = dict(frame_ts=ts_ns, points_front=n_front,
                                 points_in_image=n_in, total=len(P))
        cv2.putText(vis, f"{cam_name} mode={extrinsic_mode}/{cam1_chain} "
                         f"axis={axis_align} front={n_front}/{len(P)} inimg={n_in}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        path = out_dir / "validation" / f"proj_{cam_name}_{extrinsic_mode}_{cam1_chain}.jpg"
        if not unicode_imwrite(path, vis):
            raise RuntimeError(f"Cannot write validation image: {path}")
    return results


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="XGRIDS K2 capture -> lidar_data_parser_for_K2 data_dir")
    ap.add_argument("--data_dir", required=True,
                    help="XGRIDS capture dir (xbin / map.las / project_data)")
    ap.add_argument("--output_dir", default=None,
                    help="output data_dir (default: <data_dir>/pipeline_input)")
    ap.add_argument("--xbin", default=None,
                    help="xbin path (default: single .xbin under data_dir)")
    ap.add_argument("--xbag_script", default=r"utils\extract_xbag.py",
                    help="path to extract_xbag.py (XBAG reader); relative to cwd")
    ap.add_argument("--ffmpeg", default=r"tools\ffmpeg-9.0.1\bin\ffmpeg.exe",
                    help="ffmpeg executable (falls back to one found on PATH)")
    ap.add_argument("--jpeg_quality", type=int, default=1,
                    help="ffmpeg -q:v, 1=best (default 1)")
    ap.add_argument("--max_frames", type=int, default=0,
                    help="limit frames per camera (0=all)")
    ap.add_argument("--extrinsic_mode", choices=["a", "b"], default="b",
                    help="a: extrinsic yaml = T_lc as-is; b: invert it (default b)")
    ap.add_argument("--imu_extrinsic_mode",
                    choices=["imu_to_lidar", "lidar_to_imu", "none"],
                    default="imu_to_lidar",
                    help="extrinsic_imu_lidar.yaml 的约定：imu_to_lidar(默认，与 "
                         "extrinsic_camera_lidar.yaml 相同) / lidar_to_imu / none"
                         "(不加 IMU 杆臂，poses.csv 当作激光位姿，会带来 ~9 cm 偏移)")
    ap.add_argument("--cam1_chain", choices=["left", "right"], default="left",
                    help="camN extrinsic chain: T_lc0@pose (left) or T_lc0@inv(pose) (right)")
    ap.add_argument("--axis_align", default="none",
                    choices=["none", "x180", "y180", "z180"],
                    help="只影响 --validate 的投影叠图；必须与 "
                         "lidar_data_parser_for_K2.py 的 --axis_align 一致（K2 用 none）")
    ap.add_argument("--validate", action="store_true",
                    help="render point-cloud -> image overlays into validation/ "
                         "(runs both extrinsic modes regardless of --extrinsic_mode)")
    ap.add_argument("--validate_frame", type=int, default=100,
                    help="which frame index of each camera to render (default 100)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (data_dir / "pipeline_input")
    (out_dir / "info").mkdir(parents=True, exist_ok=True)
    for _, cam_name in CONFIG_CAMERAS:
        (out_dir / "cameras" / cam_name).mkdir(parents=True, exist_ok=True)

    xbin = Path(args.xbin) if args.xbin else next(data_dir.glob("*.xbin"))
    poses_csv = data_dir / "project_data" / "poses.csv"
    las_src = data_dir / "map.las"
    for p in (xbin, poses_csv, las_src):
        if not p.exists():
            raise SystemExit(f"[error] missing: {p}")

    ffmpeg = args.ffmpeg if Path(args.ffmpeg).exists() else shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("[error] ffmpeg not found (pass --ffmpeg)")

    # ---- 1. walk xbin ------------------------------------------------------
    print(f"[xbin] walking {xbin.name} ...")
    xbag_mod = load_xbag_module(Path(args.xbag_script))
    frames, configs = walk_xbin(xbag_mod, xbin)
    counts = {name: sum(1 for f in frames if f[0] == stream)
              for stream, name in STREAM_CAMERAS}
    print(f"[xbin] video frames {counts}; configs: {sorted(configs)}")

    cfg_dir = out_dir / "xbin_configs"
    cfg_dir.mkdir(exist_ok=True)
    for name, content in configs.items():
        data = (sort_yaml_content(content)
                if Path(name).suffix.lower() in {".yaml", ".yml"} else content)
        (cfg_dir / name).write_bytes(data)

    cams_cfg = parse_camera_yaml(configs["camera.yaml"].decode("utf-8", "replace"))
    ext_cl = yaml_key_list(configs["extrinsic_camera_lidar.yaml"]
                           .decode("utf-8", "replace"), "transform")

    # ---- 1.5 imu -> lidar 杆臂（poses.csv 是 IMU/body 位姿）-----------------
    imu_entries, T_il = [], np.eye(4)
    if args.imu_extrinsic_mode == "none":
        print("[imu] disabled (--imu_extrinsic_mode none): poses.csv is treated as "
              "the lidar pose; camera centres will be off by |t_il|")
    elif "extrinsic_imu_lidar.yaml" not in configs:
        print("[imu] WARNING: extrinsic_imu_lidar.yaml not in xbin; falling back to "
              "identity T_il (poses treated as lidar poses)")
    else:
        imu_entries, T_il = build_imu_extrinsic(
            configs["extrinsic_imu_lidar.yaml"], args.imu_extrinsic_mode)
        print(f"[imu] T_il t={T_il[:3, 3].round(4)} "
              f"(|t|={np.linalg.norm(T_il[:3, 3]):.4f} m), mode={args.imu_extrinsic_mode}")

    # ---- 2. decode frames --------------------------------------------------
    ts_table = []
    for stream, cam_name in STREAM_CAMERAS:
        print(f"[decode] stream{stream} -> cameras/{cam_name} ...")
        ts_table += decode_camera_frames(
            frames, stream, ffmpeg, out_dir, out_dir / "cameras" / cam_name,
            jpeg_quality=args.jpeg_quality, max_frames=args.max_frames)
    with open(out_dir / "frames_ts.csv", "w") as w:
        w.write("cam,frame_tag,ts_ns\n")
        for stream, tag, ts_ns in ts_table:
            w.write(f"{stream},{tag},{ts_ns}\n")
    print(f"[decode] wrote {len(ts_table)} jpgs")

    # ---- 3. calibration.json -----------------------------------------------
    calib = {"cameras": [], "imu": imu_entries}
    for cam_idx, cam_name in CONFIG_CAMERAS:
        cfg = cams_cfg[f"camera_{cam_idx}"]
        fx, fy, cx, cy = cfg["intrinsic"]
        T_lc = build_T_lc(ext_cl, cfg["camera_pose"], cam_idx,
                          args.extrinsic_mode, args.cam1_chain)
        model = cfg.get("camera_model", "kb4")
        if model == "kb4":
            model, dist_keys = "OPENCV_FISHEYE", ("k1", "k2", "k3", "k4")
        else:
            model, dist_keys = "OPENCV", ("k1", "k2", "p1", "p2", "k3")
        calib["cameras"].append({
            "name": cam_name,
            "id": cam_idx,
            "width": cfg["width"],
            "height": cfg["height"],
            "intrinsic": {"fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy},
            "distortion": {"model": model,
                           "params": dict(zip(dist_keys, cfg["distortion"]))},
            "transform_from_lidar": T_lc_to_transform_from_lidar(T_lc),
        })
    with open(out_dir / "info" / "calibration.json", "w") as w:
        json.dump(calib, w, indent=2)
    print(f"[calib] wrote calibration.json (extrinsic_mode={args.extrinsic_mode}, "
          f"cam1_chain={args.cam1_chain}, imu={args.imu_extrinsic_mode})")

    # ---- 4. odom + las -----------------------------------------------------
    poses = np.loadtxt(str(poses_csv), delimiter=",", comments="#")
    poses_ns = poses.copy()
    poses_ns[:, 0] *= 1e9
    np.savetxt(str(out_dir / "odom-realtime.csv"), poses_ns,
               delimiter=",", fmt=["%.0f", "%.6f", "%.6f", "%.6f",
                                   "%.8f", "%.8f", "%.8f", "%.8f"])
    print(f"[odom] {len(poses)} poses -> odom-realtime.csv (ns)")

    if imu_entries:
        from scipy.spatial.transform import Rotation as _Rot
        lever = np.einsum("nij,j->ni", _Rot.from_quat(poses[:, 4:8]).as_matrix(),
                          T_il[:3, 3])
        print(f"[imu] world-frame lever arm mean={lever.mean(0).round(4)} "
              f"std={lever.std(0).round(4)} m (z={lever[:, 2].mean():+.4f} m)")

    las_dst = out_dir / "colorized-realtime.las"
    if not las_dst.exists():
        try:
            os.link(str(las_src), str(las_dst))
            print("[las] hardlinked map.las")
        except OSError:
            shutil.copy2(str(las_src), str(las_dst))
            print("[las] copied map.las")

    # ---- 5. validation overlays (both extrinsic hypotheses) ----------------
    if args.validate:
        (out_dir / "validation").mkdir(exist_ok=True)
        for mode in ("a", "b"):
            res = make_validation_overlays(
                las_dst, poses_csv, frames, cams_cfg, ext_cl,
                mode, args.cam1_chain, out_dir, args.validate_frame,
                axis_align=args.axis_align, T_il=T_il)
            print(f"[validate] mode={mode}: {res}")
        print(f"[validate] see {out_dir / 'validation'} — pick the mode where the "
              f"points hug the surfaces, then rerun with --extrinsic_mode")

    # ---- 6. summary --------------------------------------------------------
    summary = dict(
        xbin=str(xbin), frames=counts, poses=len(poses),
        extrinsic_mode=args.extrinsic_mode, cam1_chain=args.cam1_chain,
        imu_extrinsic_mode=args.imu_extrinsic_mode,
        imu_lidar_transform=T_il.tolist() if imu_entries else None,
        axis_align=args.axis_align,
        calib=cams_cfg, extrinsic_camera_lidar=ext_cl,
    )
    with open(out_dir / "adapter_summary.json", "w") as w:
        json.dump(summary, w, indent=2, default=str)

    print(f"\n[done] data_dir ready: {out_dir}")
    print("next: python lidar_tools/lidar_data_parser_for_K2.py "
          f'--data_dir "{out_dir}" --output_dir "<colmap_out>" '
          f"--axis_align {args.axis_align} --fmt bin")


if __name__ == "__main__":
    main()
