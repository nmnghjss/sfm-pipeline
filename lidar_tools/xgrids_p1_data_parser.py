#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
xgrids_p1_data_parser.py
========================
一条命令把 XGRIDS（其域）PortalCam（P1）采集目录构建成 COLMAP 模型。

与 xgrids_k2_data_parser.py 的差异（实测：default_2026-09-18-141253）
--------------------------------------------------------------------
1) 相机：P1 的 xbin 里**四路**视频按记录轮转交织——一条视频记录 = 一路相机的
   5 帧，四条记录一轮（实测顺序：针孔/针孔/鱼眼/鱼眼），每路 4000x3000、385 帧
   （~3 fps，合计仍是 1540 帧）。camera_0/1 是 kb4 鱼眼（画面是一个圆、四角全黑、
   约 190°），camera_2/3 是针孔。
   信封里的"相机编号"（field2）恒等于 3，区分不了流；记录顺序也会漂，按"位置
   取模"切流会把四路图像混在一起（踩过这个坑）。所以改成：先把所有 AU 解一遍，
   再按**画面内容**判定每条记录的相机（四角全黑=鱼眼，逐记录 5 帧投票），同类
   相机之间按记录先后轮转——记录缺失/多出也不会整体错位。--stream_cams 可改同类
   相机之间的先后。
2) 点云：P1 导出目录没有 map.las，取而代之的是 project_data/model/ 下的
   Potree 2.x 八叉树（metadata.json + hierarchy.bin + octree.bin）。本脚本直接
   解码 octree.bin，得到设备自己的世界系地图（本例 199'120 点；model/log.txt 里
   "num points: 237'542" 是输入总数，落盘时按 LOD 只存了 199k）。
   xbin 里的激光原始包（topic5 里非视频信封）是设备私有压缩格式，字段语义未公开，
   本脚本不解码，只在 --dump_lidar 时把原始包另存备用。
3) 颜色：Potree 只存 intensity 和 "lcc prediction"（调色板索引，无表可查），
   没有 RGB。--colorize 1（默认）把点投影回最近的图像取色（用去畸变后的针孔图 +
   针孔内参，鱼眼也走这条路，免得 kb4 的 4 个系数被当成 k1,k2,p1,p2），效果接近
   LCC Studio 的彩色点云；取不到色的点保留 intensity 灰度（本例 --frame_step 3
   时约 50-60%% 的点能取到色）。--colorize 0 则全部用 intensity 灰度。

输入（一次采集目录）：
    <data_dir>/<name>.xbin                      XBAG 容器（视频流 + 标定包 + poses.csv）
    <data_dir>/project_data/poses.csv           LIO 实时轨迹（秒, x y z qx qy qz qw）
    <data_dir>/project_data/model/octree.bin    Potree 点云（世界系，z 向上）
可选：
    <data_dir>/map.las                          有 LAS 时用 --las_path 显式指定

输出（--output_dir）：
    images/camera_N/<ns>.jpg                    xbin 里的原始帧，文件名=捕获时间戳
    undistorted-images/camera_N/<ns>.jpg        （N = 0..3，只有容器里有的流才建目录）
    lidar-sparse/cameras.{bin,txt}              相机内参（默认 OPENCV，畸变已去）
    lidar-sparse/images.{bin,txt}               图像位姿（COLMAP world->camera）
    lidar-sparse/points3D.ply                   点云（带法向，默认用图像上色）
    info/calibration.json                       相机内参 + transform_from_lidar + imu 杆臂
    odom-realtime.csv                           poses.csv 时间戳 ×1e9（纳秒）
    frames_ts.csv                               每帧时间戳对照（cam, frame_tag, ts_ns）
    xbin_configs/                               xbin 里的原始标定文件
    xbin_files/                                 xbin 里内嵌的 poses.csv / gnss.csv
    validation/montage_camera_N.jpg             可选（--validate）：16 种外参组合的
                                                点云 -> 图像投影叠加（同一帧）
    run_summary.json                            本次运行的各项参数

位姿链路（与 K2 相同，P1 实测同样是 b / left / none）
----------------------------------------------------
    p_cam = T_cw @ p_world
    T_wc  = T_world_body(odom, 插值) @ T_il(IMU->LiDAR 杆臂) @ T_lc(相机在激光系) @ R_fix

* --extrinsic_mode b 表示 extrinsic_camera_lidar.yaml 存的是 T_cl（lidar->camera），
  取逆才是 T_lc；--cam1_chain left 表示 camera_N 的 camera_pose 是 "camera_N 在
  camera_0 系"，直接右乘。
* 依据：把 project_data/model 的点云往图像里投影，只有 b/left/none 让地面落在画面
  下方（远处在上）、点云贴住建筑物和地面；其余组合要么相机横躺 90°，要么上下颠倒，
  40000 个采样点里只剩几十个落在画面内。8° 俯角、1° 滚转与手持姿态一致。
  这条结论是在 camera_3（针孔）流上验证的；四路相机的 T_lc 都用同一条链路。

用法
----
    # 完整流程
    python lidar_tools/xgrids_p1_data_parser.py ^
        --data_dir   "E:\lidar-data\p1\default_2026-09-18-141253" ^
        --output_dir "E:\lidar-data\p1\default_2026-09-18-141253\colmap"

    # 先跑验证图，确认外参方向
    python lidar_tools/xgrids_p1_data_parser.py --data_dir ... --output_dir ... --validate

    # 只处理两路针孔相机（4000x3000 正视，最像普通照片，适合 3DGS）
    python lidar_tools/xgrids_p1_data_parser.py --data_dir ... --output_dir ... ^
        --cameras camera_2,camera_3

    # 复用已解码 / 已去畸变的图像，只重算位姿与模型（迭代调参用）
    python lidar_tools/xgrids_p1_data_parser.py --data_dir ... --output_dir ... ^
        --skip_decode --skip_undistort
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sfm.read_write_model import Camera, Image, Point3D, write_model
from utils.unicode_paths import imread as unicode_imread, imwrite as unicode_imwrite


def camera_dir(cam_idx: int) -> str:
    """camera.yaml 的 camera_N -> 输出目录名。"""
    return "camera_%d" % cam_idx


# 相机类别的默认顺序（针孔一对、鱼眼一对）：只决定"同类两台谁先谁后"。
#
# 一条视频记录携带 5 帧，四条记录一轮（1540 帧 / 4 = 385 帧/相机）。实测一轮里
# 前两条是针孔画面（四角不黑），后两条是 kb4 鱼眼（四角全黑）；类别由画面内容
# 判定（可靠），但同一对里 camera_2/camera_3、camera_0/camera_1 谁先谁后无法从
# 容器读出（两路针孔只差 3 cm 平移、标定的 cx/cy 也就差 35 px），这里按编号升序
# 取默认值。若某台设备顺序不同，用 --stream_cams 覆盖。
STREAM_CAMERAS = ((0, 2), (1, 3), (2, 0), (3, 1))


# 与 align_to_colmap_axis 一致（右乘在相机系上）
AXIS_FIX = {
    "none": np.eye(4),
    "x180": np.diag([1.0, -1.0, -1.0, 1.0]),
    "y180": np.diag([-1.0, 1.0, -1.0, 1.0]),
    "z180": np.diag([-1.0, -1.0, 1.0, 1.0]),
}

_DEFAULT_WORKER_RATIO = 0.60
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}


# ---------------------------------------------------------------------------
# XBAG reader (imported from utils/extract_xbag.py)
# ---------------------------------------------------------------------------
def load_xbag_module(xbag_script: Path):
    spec = importlib.util.spec_from_file_location("extract_xbag", str(xbag_script))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# minimal YAML value scraping (the device configs are simple flat files)
# ---------------------------------------------------------------------------
def yaml_key_list(text: str, key: str):
    """Return list of floats for key: given as inline [..] or '- v' items."""
    m = re.search(r"^\s*" + re.escape(key) + r":\s*\[(.*?)\]", text, re.M | re.S)
    if m:
        return [float(x) for x in m.group(1).replace("\n", " ").split(",") if x.strip()]
    m = re.search(r"^\s*" + re.escape(key) + r":\s*\n((?:\s*-\s*[^\n]+\n?)+)", text, re.M)
    if not m:
        return None
    vals = []
    for line in m.group(1).splitlines():
        mm = re.match(r"\s*-\s*(\S+)", line)
        if mm:
            vals.append(float(mm.group(1)))
    return vals


def yaml_key_scalar(text: str, key: str):
    m = re.search(r"^\s*" + re.escape(key) + r":\s*([^\n\[]+)$", text, re.M)
    return m.group(1).strip() if m else None


def parse_camera_yaml(text: str):
    """camera.yaml -> {camera_N: {intrinsic, distortion, camera_pose, width, height, camera_model}}"""
    cams = {}
    pattern = r"^(camera_\d+):\n(.*?)(?=^camera_\d+:|^calibrated:|\Z)"
    for match in re.finditer(pattern, text, re.M | re.S):
        body = match.group(2)
        model_match = re.search(r"camera_model:\s*(\w+)", body)
        cams[match.group(1)] = dict(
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


def walk_xbin(xbag_mod, xbin_path: Path):
    """遍历 XBAG，返回 (frames, configs, files, stats)。

    frames  [(record_idx, ts_ns, h264_annexb_au), ...]，按时间排序。
            record_idx 是"视频记录"序号：一条记录 = 一路相机的 5 帧，四条记录一轮，
            但记录的顺序和条数会漂（信封里的相机编号在 P1 上恒为 3，也区分不了流），
            所以这里只记记录号，相机归属交给 assign_frames() 按画面内容判定。
    configs {文件名: 内容字节}：camera.yaml / extrinsic_*.yaml / imu.yaml / ...
    files   {文件名: 内容字节}：topic2 内嵌文件（poses.csv / gnss.csv）
    """
    pb = xbag_mod.pb
    x = xbag_mod.Xbag(str(xbin_path))
    _, front_end = x.header_msg()
    rec_start = x.first_record_off(front_end)
    video_rec_count = 0
    lidar_env_count = 0
    lidar_pt_count = 0
    raw = []        # (cam_id, ts_ns, au) 按容器里的顺序
    configs = {}
    files = {}

    for rec in x.records(rec_start):
        if rec["topic"] == 5:  # 视频 / 激光混流
            envelopes = [env for fld, wire, env in pb(rec["payload"])
                         if fld == 1 and wire == 2]
            parsed = []
            rec_is_video = False
            for env in envelopes:
                inner = pb(env)
                vdata = next((v2 for f2, w2, v2 in inner if f2 == 5 and w2 == 2), None)
                if vdata is not None and vdata[:4] == b"\x00\x00\x00\x01":
                    hdr = next((v2 for f2, w2, v2 in inner if f2 == 1), None)
                    hf = dict((f2, v2) for f2, w2, v2 in pb(hdr) if w2 == 0) if hdr else {}
                    cam_id = next((v2 for f2, w2, v2 in inner if f2 == 2 and w2 == 0), None)
                    parsed.append((cam_id, hf.get(2), vdata))  # ts 单位 0.5us
                    rec_is_video = True
                else:
                    lidar_env_count += 1
                    lidar_pt_count += sum(1 for f2, w2, _ in inner if f2 == 2 and w2 == 2)
            if rec_is_video:
                for rec_id, ts_half_us, au in parsed:
                    if ts_half_us is None:
                        continue
                    raw.append((video_rec_count, int(ts_half_us) * 500, au))  # -> ns
                video_rec_count += 1
        elif rec["topic"] in (6, 7):  # 标定 / 配置包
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
        elif rec["topic"] == 2:  # 内嵌文件（poses.csv / gnss.csv）
            name = content = None
            for fld, wire, v in pb(rec["payload"]):
                if fld != 1 or wire != 2:
                    continue
                for f2, w2, v2 in pb(v):
                    if f2 == 2 and w2 == 2:
                        name = v2.decode("utf-8", "replace")
                    elif f2 == 3 and w2 == 2:
                        content = v2
            if name and content:
                files[os.path.basename(name)] = content

    # frames 里保留"记录号"：四条记录一轮，但记录顺序/条数会漂，位置取模靠不住，
    # 相机归属交给 assign_frames() 按画面内容 + 每条记录判定。
    frames = sorted(raw, key=lambda f: f[1])
    stats = dict(video_records=video_rec_count, lidar_envelopes=lidar_env_count,
                 lidar_raw_points=lidar_pt_count)
    return frames, configs, files, stats


# ---------------------------------------------------------------------------
# 1. decode + split the four interleaved camera streams
# ---------------------------------------------------------------------------
def decode_all_frames(frames, ffmpeg, work_dir: Path, jpeg_quality: int = 1,
                      max_aus: int = 0):
    """把全部视频 AU 按容器顺序拼成一条裸流，交给 ffmpeg 解一遍。

    四个相机在容器里按"记录"轮转交织，同一条流里既有鱼眼也有针孔（每条记录
    带 5 帧）。这里不再按位置切流——记录顺序/条数会漂——而是全解出来再按画面
    内容分类（assign_frames）。返回 [(ts_ns, jpg_path)]，与 frames 一一对应。
    """
    sel = frames[:max_aus] if max_aus > 0 else frames
    if not sel:
        return []
    tmp = work_dir / "_all_frames"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with open(tmp / "stream.h264", "wb") as w:
        for _, _, au in sel:
            w.write(au)
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(tmp / "stream.h264"),
                    "-q:v", str(jpeg_quality), str(tmp / "f_%05d.jpg")], check=True)
    jpgs = sorted(tmp.glob("f_*.jpg"))
    if len(jpgs) != len(sel):
        raise SystemExit("[error] ffmpeg decoded %d frames for %d access units "
                         "(流被截断/跳帧)" % (len(jpgs), len(sel)))
    print("[decode] %d frames from %d access units" % (len(jpgs), len(sel)))
    return [(int(sel[i][1]), str(jpgs[i])) for i in range(len(sel))]


def black_corner_frac(path) -> float:
    """四角里"近乎全黑"的比例。P1 的 kb4 鱼眼画面是一个圆，四角没有光 -> ~1.0；
    针孔画面基本是 0。取 0.5 当分界（鱼眼圆偶尔溢出画幅时会有 0.78-0.85）。"""
    img = unicode_imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if img is None:
        return 0.0
    k = max(3, min(img.shape[:2]) // 10)
    corners = np.concatenate([img[:k, :k].ravel(), img[:k, -k:].ravel(),
                              img[-k:, :k].ravel(), img[-k:, -k:].ravel()])
    return float((corners < 12).mean())


def looks_fisheye_image(path) -> bool:
    return black_corner_frac(path) > 0.5


def assign_frames(decoded, frames, order_by_class, raw_dir: Path,
                  frame_step: int = 1, max_frames: int = 0):
    """按画面内容把帧分到 camera_N：四角全黑=鱼眼，其余=针孔。

    * 每条记录先做多数表决定类别（5 帧一票，个别误判/串帧不会带偏）；
    * 同类相机之间按"记录先后"轮转（默认编号升序），不用全局位置取模——
      一旦某条记录缺失/多出，取模会整体错位，这就是"四路图像混在一起"的根因；
    * 记录内少数派类别的那几帧直接丢弃（实测 1540 帧里只有 5 帧）。

    返回 [(camera_key, ts_ns, file_name)]。
    """
    if not decoded:
        return []
    frac = np.array([black_corner_frac(p) for _, p in decoded], dtype=np.float64)
    rec_of = np.array([int(r) for r, _, _ in frames[:len(decoded)]], dtype=np.int64)

    chosen, dropped = [], 0
    nxt = {True: 0, False: 0}
    for rid in np.unique(rec_of):
        idx = np.flatnonzero(rec_of == rid)
        is_fish = bool(np.median(frac[idx]) > 0.5)
        pool = order_by_class.get(is_fish) or []
        if not pool:
            dropped += int(len(idx))
            continue
        cam = pool[nxt[is_fish] % len(pool)]
        nxt[is_fish] += 1
        for i in idx:
            # 记录内个别帧属于另一路相机（实测 1540 帧里 ~10 帧）：丢弃，别污染目录
            if bool(frac[i] > 0.5) != is_fish:
                dropped += 1
                continue
            chosen.append((camera_dir(cam), decoded[i][0], decoded[i][1]))

    step = max(1, int(frame_step))
    grouped = {}
    for cam, ts, p in chosen:
        grouped.setdefault(cam, []).append((ts, p))

    table = []
    for cam in sorted(grouped):
        items = sorted(grouped[cam])
        if max_frames > 0:
            items = items[:max_frames]
        out_dir = raw_dir / cam
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, (ts, p) in enumerate(items):
            if i % step != 0:
                os.unlink(p)
                continue
            dst = out_dir / ("%d.jpg" % ts)
            os.replace(p, dst)
            table.append((cam, ts, dst.name))
    shutil.rmtree(Path(decoded[0][1]).parent, ignore_errors=True)

    table.sort(key=lambda t: (t[0], t[1]))
    counts = {}
    for cam, _, _ in table:
        counts[cam] = counts.get(cam, 0) + 1
    print("[decode] %d frames -> %s (dropped %d mismatched)"
          % (len(table), counts, dropped))
    return table

def list_frame_stamps(images_dir: Path):
    """读取已解码目录，返回按时间戳排序的 (stamps, paths, names)。

    stamps 用 int64 保存：纳秒时间戳约 1.8e18，float64 只有 15-16 位有效数字，
    转成 float 会让文件名末几位被舍入而对不上真实文件。
    """
    paths = [p for p in glob.glob(str(images_dir / "*"))
             if os.path.splitext(p)[1].lower() in _IMAGE_EXTS]
    if not paths:
        raise SystemExit("[error] no images under %s" % images_dir)
    stamps = np.array([int(os.path.splitext(os.path.basename(p))[0]) for p in paths],
                      dtype=np.int64)
    order = np.argsort(stamps)
    return stamps[order], [paths[i] for i in order], \
        [os.path.basename(paths[i]) for i in order]


# ---------------------------------------------------------------------------
# 2. extrinsics: T_lc and the IMU->LiDAR lever arm
# ---------------------------------------------------------------------------
def mat4(vals):
    return np.array(vals, dtype=np.float64).reshape(4, 4)


def inv4(T):
    R, t = T[:3, :3], T[:3, 3]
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
    return T_lc0 @ T_n0 if cam1_chain == "left" else T_lc0 @ inv4(T_n0)


def T_lc_to_transform_from_lidar(T_lc):
    """calibration.json wants p_cam = T @ p_lidar（T_lc 的逆）。"""
    T_cl = inv4(T_lc)
    return {"rotation": T_cl[:3, :3].tolist(), "position": T_cl[:3, 3].tolist()}


def build_imu_extrinsic(cfg_bytes: bytes, imu_extrinsic_mode: str):
    """把 extrinsic_imu_lidar.yaml 转成 calibration.json 的 imu 段，并返回 T_il。

    calibration.json 记录的是 lidar_to_imu（p_imu = T_li @ p_lidar），
    下游再取逆得到 T_il = T_imu_to_lidar 用在位姿链路上。

    imu_extrinsic_mode:
      imu_to_lidar (默认) —— yaml 与 extrinsic_camera_lidar.yaml 同约定，是 imu->lidar
      lidar_to_imu        —— yaml 是 lidar->imu，需要先取逆
    返回 (imu_entries, T_il)。
    """
    if imu_extrinsic_mode not in ("imu_to_lidar", "lidar_to_imu"):
        raise ValueError("unsupported imu_extrinsic_mode: %s" % imu_extrinsic_mode)
    T = mat4(yaml_key_list(cfg_bytes.decode("utf-8", "replace"), "transform"))
    T_il, T_li = (T, inv4(T)) if imu_extrinsic_mode == "imu_to_lidar" else (inv4(T), T)
    return [{
        "name": "imu0",
        "source": "extrinsic_imu_lidar.yaml",
        "lidar_to_imu_transform": {
            "rotation": T_li[:3, :3].tolist(),
            "position": T_li[:3, 3].tolist(),
        },
    }], T_il


# ---------------------------------------------------------------------------
# 3. pose chain
# ---------------------------------------------------------------------------
def load_odom(csv_path):
    """Load odom CSV: timestamp x y z qx qy qz qw ...（时间戳单位由调用方保证）。"""
    data = np.loadtxt(str(csv_path), delimiter=",", comments="#")
    return data[:, 0], data[:, 1:4], data[:, 4:8]


def _as_mat4(R_wb, t_wb):
    T = np.eye(4)
    T[:3, :3] = R_wb
    T[:3, 3] = t_wb
    return T


def interpolate_pose(t_query, ts, xyz, quat):
    """在 t_query 处插值 body 位姿，返回 (R_wb, t_wb)；超出范围返回 (None, None)。

    内部统一转 float64：scipy 的 Slerp 需要浮点时间轴，int64 的纳秒时间戳
    直接传进去会在 searchsorted 上退化为按值比较、且插值步长被截断。
    """
    ts = np.asarray(ts, dtype=np.float64)
    t_query = float(t_query)
    if t_query < ts[0] or t_query > ts[-1]:
        return None, None
    t = np.array([np.interp(t_query, ts, xyz[:, i]) for i in range(3)])
    r = Slerp(ts, Rot.from_quat(quat))([t_query])[0]
    return r.as_matrix(), t


def invert_pose(R_cw, t_cw):
    """Invert T = [R|t]."""
    R_inv = R_cw.T
    return R_inv, -R_inv @ t_cw


def compute_time_offset(img_stamps, odom_stamps, mode="none"):
    """图像与 odom 时钟的常量偏置。mode: mean | start | end | none"""
    if mode == "mean":
        return float(np.mean(img_stamps) - np.mean(odom_stamps))
    if mode == "start":
        return float(np.min(img_stamps) - np.min(odom_stamps))
    if mode == "end":
        return float(np.max(img_stamps) - np.max(odom_stamps))
    if mode == "none":
        return 0.0
    raise ValueError("Unknown align mode: %s" % mode)


def align_to_colmap_axis(R_wc, t_wc, mode):
    """在相机系上右乘 R_fix；只改姿态，不改相机中心。"""
    if mode == "none":
        return R_wc, t_wc
    return R_wc @ AXIS_FIX[mode][:3, :3], t_wc


def pose_to_colmap_qt(R_cw, t_cw):
    """COLMAP qvec 为 (qw, qx, qy, qz)。"""
    q = Rot.from_matrix(R_cw).as_quat()  # x, y, z, w
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64), t_cw


def build_camera_pose(R_wb, t_wb, T_il, T_lc):
    """T_wc = T_world_body @ T_il @ T_lc（三项都必需）。"""
    T = _as_mat4(R_wb, t_wb) @ T_il @ T_lc
    return T[:3, :3], T[:3, 3]


# ---------------------------------------------------------------------------
# 4. undistortion
# ---------------------------------------------------------------------------
def make_K(cfg):
    """由 camera.yaml 的 intrinsic=[fx, fy, cx, cy] 构造内参矩阵。"""
    fx, fy, cx, cy = cfg["intrinsic"]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def distort_params(cfg):
    """camera.yaml 的 distortion 始终是 4 个值：kb4 为 k1..k4，针孔为 k1,k2,p1,p2。"""
    return list(cfg["distortion"])


def is_fisheye(cfg):
    return cfg.get("camera_model", "kb4") == "kb4"


def target_intrinsic(cfg, recenter="auto"):
    """去畸变后的针孔内参，以及是否重定心。

    recenter auto 只对 kb4 鱼眼生效：鱼眼标定的 cx/cy 与几何中心常有偏差，重定心后
    输出才是标准针孔；针孔标定（P1 的 camera_3）保持标定主点，硬挪会裁掉一截画面
    并留下黑边。
    """
    W, H = int(cfg["width"]), int(cfg["height"])
    fx, fy, cx, cy = cfg["intrinsic"]
    do_recenter = (recenter == "on") or (recenter == "auto" and is_fisheye(cfg))
    if do_recenter:
        cx, cy = W / 2.0, H / 2.0
    return {"fl_x": float(fx), "fl_y": float(fy), "cx": float(cx), "cy": float(cy),
            "width": W, "height": H, "recentered": do_recenter}


def undistort_camera(name, cfg, stamps, paths, names, out_dir: Path,
                     max_workers=4, interp=cv2.INTER_CUBIC, recenter="auto"):
    """去畸变一个相机的全部图像，返回 (intrinsic, stamps, names)。

    recenter：
      auto（默认）—— 只有 kb4 鱼眼才把主点挪回图像中心。鱼眼标定的 cx/cy 与几何
        中心常有偏差，重定心后输出才是标准针孔；P1 的 camera_3 是针孔标定，
        cx/cy 偏了 (2000-1964.9, 1500-1672.8) px，硬挪会裁掉一截画面并留下黑边，
        所以保持标定主点（COLMAP/3DGS 都接受偏心主点）。
      on / off —— 强制打开 / 关闭。
    """
    os.makedirs(out_dir, exist_ok=True)
    if len(paths) == 0:
        raise RuntimeError("No images to undistort for camera %s" % name)

    sample = unicode_imread(paths[0])
    if sample is None:
        raise RuntimeError("Cannot read sample image: %s" % paths[0])

    W, H = int(cfg["width"]), int(cfg["height"])
    K = make_K(cfg)
    D = np.array(distort_params(cfg), dtype=np.float64)
    target = target_intrinsic(cfg, recenter)
    target_K = np.array([[target["fl_x"], 0.0, target["cx"]],
                         [0.0, target["fl_y"], target["cy"]],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    if is_fisheye(cfg):
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K, D, None, target_K, (W, H), cv2.CV_32FC1)
    else:
        map1, map2 = cv2.initUndistortRectifyMap(
            K, D, None, target_K, (W, H), cv2.CV_32FC1)

    def worker(task):
        src, out_name = task
        img = unicode_imread(src)
        if img is None:
            raise RuntimeError("Cannot read image: %s" % src)
        out_path = os.path.join(out_dir, out_name)
        if not unicode_imwrite(out_path, cv2.remap(img, map1, map2, interp)):
            raise RuntimeError("Cannot write image: %s" % out_path)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for fut in as_completed([ex.submit(worker, t) for t in zip(paths, names)]):
            fut.result()

    intrinsic = dict(target)
    print("[%s] undistorted %d images -> %s (fx=%.3f fy=%.3f cx=%.1f cy=%.1f %dx%d%s)"
          % (name, len(paths), out_dir, intrinsic["fl_x"], intrinsic["fl_y"],
             intrinsic["cx"], intrinsic["cy"], W, H,
             "" if intrinsic["recentered"] else ", keep calibrated cx/cy"))
    return intrinsic, stamps, names


# ---------------------------------------------------------------------------
# 5. point cloud sources
# ---------------------------------------------------------------------------
def load_potree_cloud(model_dir: Path):
    """解码 Potree 2.x 的 octree.bin，返回 (xyz, intensity, meta)。

    文件布局（实测 project_data/model）：
        [12B int32 x,y,z][1B intensity][1B "lcc prediction"] per point
    坐标 = int * metadata.scale + metadata.offset（scale=1e-4，offset 为包围盒 min）。
    文件里没有按节点切块的头部，size 正好能被 stride 整除；解码后会拿 metadata 里
    position 属性的 min/max 校验，对不上就报错而不是默默输出错点。
    """
    meta_path = model_dir / "metadata.json"
    octree = model_dir / "octree.bin"
    if not meta_path.exists() or not octree.exists():
        raise SystemExit("[error] Potree model not found under %s "
                         "(need metadata.json + octree.bin)" % model_dir)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    attrs = meta["attributes"]
    stride = int(sum(int(a["size"]) for a in attrs))
    raw = np.fromfile(str(octree), dtype=np.uint8)
    if stride <= 0 or raw.size % stride != 0:
        raise SystemExit("[error] %s: %d bytes is not a multiple of the %d-byte "
                         "point record; unknown Potree layout"
                         % (octree.name, raw.size, stride))
    n = raw.size // stride
    rec = raw.reshape(n, stride)

    off = 0
    fields = {}
    for a in attrs:
        size = int(a["size"])
        fields[a["name"]] = (off, size, a)
        off += size

    pos_off = fields["position"][0]
    xyz_int = rec[:, pos_off:pos_off + 12].copy().view(np.int32).reshape(n, 3)
    scale = np.array(meta["scale"], dtype=np.float64)
    offset = np.array(meta["offset"], dtype=np.float64)
    xyz = xyz_int.astype(np.float64) * scale + offset

    declared_lo = np.array(fields["position"][2]["min"], dtype=np.float64)
    declared_hi = np.array(fields["position"][2]["max"], dtype=np.float64)
    got_lo, got_hi = xyz.min(0), xyz.max(0)
    tol = 1e-3
    if np.any(np.abs(got_lo - declared_lo) > tol) or np.any(np.abs(got_hi - declared_hi) > tol):
        raise SystemExit(
            "[error] Potree decode mismatch: got [%s]..[%s] declared [%s]..[%s]"
            % (np.round(got_lo, 3), np.round(got_hi, 3),
               np.round(declared_lo, 3), np.round(declared_hi, 3)))

    inten = (rec[:, fields["intensity"][0]].astype(np.float64)
             if "intensity" in fields else np.full(n, 128.0))
    print("[point cloud] potree %d points, bbox [%s]..[%s]"
          % (n, np.round(got_lo, 2), np.round(got_hi, 2)))
    return xyz, inten, meta


def load_las_cloud(las_path: Path):
    """读 LAS，返回 (xyz, colors 0..1 或 None)。"""
    import laspy
    print("[point cloud] reading %s" % las_path)
    las = laspy.read(str(las_path))
    xyz = np.vstack([las.x, las.y, las.z]).T.astype(np.float64)
    colors = None
    if all(hasattr(las, c) for c in ("red", "green", "blue")):
        colors = np.vstack([np.asarray(las.red), np.asarray(las.green),
                            np.asarray(las.blue)]).T.astype(np.float64)
        # LAS 颜色可能是 uint16 也可能是 uint8，Open3D 只接受 [0,1]
        colors /= 65535.0 if colors.max() > 255 else 255.0
    return xyz, colors


def voxel_random_sample(point_cloud, voxel_size, target_num_points, rng=None):
    """每个体素随机抽 ceil(target/voxel_count) 个点（不足则全留）。"""
    points = np.asarray(point_cloud)
    if len(points) == 0 or target_num_points == 0:
        return points[:0].copy()
    rng = np.random.default_rng() if rng is None else rng
    voxel_indices = np.floor(points[:, :3] / voxel_size).astype(np.int64)
    _, inverse = np.unique(voxel_indices, axis=0, return_inverse=True)
    points_per_voxel = int(np.ceil(target_num_points / (int(inverse.max()) + 1)))

    random_keys = rng.random(len(inverse))
    order = np.lexsort((random_keys, inverse))
    sorted_inverse = inverse[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_inverse)) + 1]
    counts = np.r_[starts[1:], len(order)] - starts
    offsets = np.arange(len(order)) - np.repeat(starts, counts)
    selected = order[offsets < np.repeat(np.minimum(counts, points_per_voxel), counts)]
    selected.sort()
    return points[selected].copy()


def two_stage_point_cloud_sample(point_cloud, target_num_points, voxel_size,
                                 random_ratio=0.6, rng=None):
    """一半点数全局随机抽，另一半在剩余点里按体素抽。"""
    points = np.asarray(point_cloud)
    if len(points) == 0 or target_num_points == 0:
        return points[:0].copy()
    if len(points) <= target_num_points:
        return points.copy()

    rng = np.random.default_rng() if rng is None else rng
    first_target = int(target_num_points * random_ratio)
    first_idx = rng.choice(len(points), first_target, replace=False)
    mask = np.ones(len(points), dtype=bool)
    mask[first_idx] = False
    second = voxel_random_sample(points[mask], voxel_size,
                                 target_num_points - first_target, rng=rng)
    result = np.concatenate([points[first_idx], second], axis=0)
    if len(result) > target_num_points:
        result = result[rng.choice(len(result), target_num_points, replace=False)]
    return result


def build_pcd(xyz, colors, voxel_size=0.5, random_ratio=0.6,
              target_num_points=300000, seed=42):
    """降采样 + 估法向，返回 open3d 点云。"""
    n_total = len(xyz)
    print("[point cloud] %d points, target=%d, voxel_size=%.2f"
          % (n_total, target_num_points, voxel_size))
    if n_total > target_num_points and target_num_points > 0:
        data = xyz if colors is None else np.concatenate([xyz, colors], axis=1)
        sampled = two_stage_point_cloud_sample(
            data, target_num_points, voxel_size, random_ratio,
            rng=np.random.default_rng(seed))
        xyz = sampled[:, :3]
        colors = None if colors is None else sampled[:, 3:]
        print("[point cloud] two-stage downsample: %d -> %d" % (n_total, len(xyz)))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    else:
        pcd.paint_uniform_color([0.5, 0.5, 0.5])

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    pcd.orient_normals_towards_camera_location(np.array([0.0, 0.0, 0.0]))
    return pcd


def build_points3D_dict(pcd):
    """open3d 点云 -> COLMAP points3D 字典（id 从 1 开始）。"""
    xyz = np.asarray(pcd.points, dtype=np.float64)
    if pcd.has_colors():
        # 先裁剪再缩放：float -> uint8 是取模而不是截断，越界会毁掉颜色
        rgb = (np.clip(np.asarray(pcd.colors), 0.0, 1.0) * 255).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 128, dtype=np.uint8)
    return {
        i + 1: Point3D(id=i + 1, xyz=xyz[i], rgb=rgb[i], error=0.0,
                       image_ids=np.zeros(0, dtype=np.int32),
                       point2D_idxs=np.zeros(0, dtype=np.int32))
        for i in range(len(xyz))
    }


# ---------------------------------------------------------------------------
# 6. colorize the cloud from the images
# ---------------------------------------------------------------------------
def _load_scaled(frame, scale):
    """读图并按 scale 缩小；同时把该帧的内参换算到缩小后的像素坐标。"""
    flags = {1: cv2.IMREAD_COLOR,
             2: cv2.IMREAD_REDUCED_COLOR_2,
             4: cv2.IMREAD_REDUCED_COLOR_4,
             8: cv2.IMREAD_REDUCED_COLOR_8}.get(int(scale), cv2.IMREAD_COLOR)
    img = unicode_imread(frame["path"], flags)
    if img is None:
        return None
    if "K_s" not in frame:
        s = img.shape[1] / float(frame["W"])
        Ks = frame["K"].copy()
        Ks[0, :] *= s
        Ks[1, :] *= s
        frame["K_s"] = Ks
        frame["W_s"], frame["H_s"] = int(img.shape[1]), int(img.shape[0])
    return img


def colorize_points(xyz, frames, max_rank=4, scale=4, min_dist=0.5, max_dist=45.0):
    """把每个点投影进"最近的几台相机"，取第一个落在画面内的颜色。

    frames: list of dict(T_wc, K, D, W, H, path)；返回 (colors uint8 RGB, filled bool)。
    不做到严格的遮挡剔除（点云本身稀疏，遮挡主要发生在背面），只用距离区间过滤。
    """
    n = len(xyz)
    colors = np.zeros((n, 3), dtype=np.uint8)
    filled = np.zeros(n, dtype=bool)
    if not frames or n == 0:
        return colors, filled

    centers = np.asarray([f["T_wc"][:3, 3] for f in frames], dtype=np.float64)
    ranks = max(1, min(int(max_rank), len(frames)))
    dist, idx = cKDTree(centers).query(xyz, k=ranks)
    if ranks == 1:
        dist = dist[:, None]
        idx = idx[:, None]

    for rank in range(ranks):
        todo = np.flatnonzero(~filled)
        if todo.size == 0:
            break
        ok = (dist[todo, rank] > min_dist) & (dist[todo, rank] < max_dist)
        todo = todo[ok]
        if todo.size == 0:
            continue
        fid = idx[todo, rank]
        order = np.argsort(fid, kind="stable")
        todo, fid = todo[order], fid[order]
        starts = np.r_[0, np.flatnonzero(np.diff(fid)) + 1]
        ends = np.r_[starts[1:], len(todo)]
        for s_i, e_i in zip(starts, ends):
            frame = frames[int(fid[s_i])]
            img = _load_scaled(frame, scale)
            if img is None:
                continue
            pts = xyz[todo[s_i:e_i]]
            T_cw = frame["T_cw"]
            Pc = pts @ T_cw[:3, :3].T + T_cw[:3, 3]
            front = Pc[:, 2] > 0.05
            if not front.any():
                continue
            uv, _ = cv2.projectPoints(Pc[front], np.zeros(3), np.zeros(3),
                                      frame["K_s"], np.asarray(frame["D"], np.float64))
            uv = uv.reshape(-1, 2)
            ix = np.round(uv[:, 0]).astype(np.int64)
            iy = np.round(uv[:, 1]).astype(np.int64)
            inside = (ix >= 0) & (ix < frame["W_s"]) & (iy >= 0) & (iy < frame["H_s"])
            if not inside.any():
                continue
            sel = np.flatnonzero(front)[inside]
            target = todo[s_i:e_i][sel]
            colors[target] = img[iy[inside], ix[inside]][:, ::-1]
            filled[target] = True
    return colors, filled


# ---------------------------------------------------------------------------
# 7. validation overlays: point cloud -> image
# ---------------------------------------------------------------------------
def project_cloud_to_frame(xyz, T_wc, K, D, W, H, min_depth=0.2):
    T_cw = inv4(T_wc)
    Pc = xyz @ T_cw[:3, :3].T + T_cw[:3, 3]
    front = Pc[:, 2] > min_depth
    if not front.any():
        return np.zeros((0, 2)), np.zeros(0, dtype=np.int64)
    uv, _ = cv2.projectPoints(Pc[front], np.zeros(3), np.zeros(3), K, D)
    uv = uv.reshape(-1, 2)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return uv[inside], np.flatnonzero(front)[inside]


def make_validation_overlays(xyz, frames, ext_cl, cams_cfg, T_il, pose_at,
                             cam_key, out_dir: Path, axis_list, mode_list,
                             chain_list, tile_w=1000, scale=4, max_points=60000):  # noqa: D401
    """把点云按 16 种外参组合投影到同一帧上，拼成 validation/montage.jpg。

    判断标准：地面（按 z 上色为红）落在画面下方、点云贴住建筑物/树干、画面内点数
    明显多于其他组合。P1 实测 b/left/none 胜出。
    """
    if not frames or len(xyz) == 0:
        return {}
    cam_idx = int(cam_key.split("_")[1])
    cfg = cams_cfg[cam_key]
    frame = frames[len(frames) // 2]
    # 用去畸变后的针孔内参投影（frame["K"]/["D"]），鱼眼也走同一条路径，
    # 免得 kb4 的 4 个系数被 cv2.projectPoints 当成 k1,k2,p1,p2。
    W, H = frame["W"], frame["H"]
    K, D = frame["K"], frame["D"]
    img0 = _load_scaled(frame, scale)
    if img0 is None:
        return {}
    ground = float(np.percentile(xyz[:, 2], 2))
    # 高度着色：地面红、中段绿、高处品红（与 --validate 说明一致）
    heights = xyz[:, 2]
    cols = np.zeros((len(xyz), 3), np.uint8)
    cols[:, 0] = np.where(heights < ground + 0.7, 0, np.where(heights < 1.5, 60, 255))
    cols[:, 1] = np.where(heights < ground + 0.7, 0, np.where(heights < 1.5, 200, 120))
    cols[:, 2] = np.where(heights < ground + 0.7, 255, np.where(heights < 1.5, 80, 255))
    sel = np.random.default_rng(0).choice(
        len(xyz), min(max_points, len(xyz)), replace=False)
    pts = xyz[sel]
    cols = cols[sel]

    tiles, stats = [], {}
    for mode in mode_list:
        for chain in chain_list:
            for axis in axis_list:
                T_lc = build_T_lc(ext_cl, cfg["camera_pose"], cam_idx, mode, chain)
                T_lc = T_lc @ AXIS_FIX[axis]
                T_wc = pose_at(frame["ts_ns"], T_lc)
                if T_wc is None:
                    continue
                uv, keep = project_cloud_to_frame(pts, T_wc, K, D, W, H)
                vis = img0.copy()
                sx = vis.shape[1] / float(W)
                for (u, v), c in zip(uv[::2], cols[keep][::2]):
                    cv2.circle(vis, (int(u * sx), int(v * sx)), 2,
                               (int(c[0]), int(c[1]), int(c[2])), -1)
                cv2.putText(vis, "%s/%s/%s in=%d" % (mode, chain, axis, len(uv)),
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                tiles.append(vis)
                stats["%s/%s/%s" % (mode, chain, axis)] = int(len(uv))
    if tiles:
        out_dir.mkdir(parents=True, exist_ok=True)
        cols_n = min(4, len(tiles))
        rows = (len(tiles) + cols_n - 1) // cols_n
        h, w = tiles[0].shape[:2]
        canvas = np.zeros((rows * h, cols_n * w, 3), np.uint8)
        for i, t in enumerate(tiles):
            r, c = divmod(i, cols_n)
            canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
        out = out_dir / ("montage_%s.jpg" % cam_key)
        if not unicode_imwrite(str(out), canvas):
            raise RuntimeError("Cannot write validation montage: %s" % out)
        print("[validate] montage -> %s  (in-image counts: %s)"
              % (out, ", ".join("%s=%d" % kv for kv in sorted(stats.items(),
                                                             key=lambda kv: -kv[1])[:6])))
    return stats


# ---------------------------------------------------------------------------
# timing helper
# ---------------------------------------------------------------------------
class StepTimer:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.step_start = self.t0
        self.records = []
        self.current = None

    def start(self, label):
        self.current = label
        print("\n[step] >>> %s ..." % label)
        self.step_start = time.perf_counter()

    def finish(self):
        elapsed = time.perf_counter() - self.step_start
        self.records.append((self.current or "unknown", elapsed))
        print("[time] %s: %.2f s" % (self.current, elapsed))
        self.current = None

    def summary(self):
        total = time.perf_counter() - self.t0
        print("\n" + "=" * 62)
        print("[time summary]")
        for label, elapsed in self.records:
            print("  %-42s %8.2f s" % (label, elapsed))
        print("-" * 62)
        print("  %-42s %8.2f s (%.2f min)" % ("total", total, total / 60))
        print("=" * 62)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(
        description="XGRIDS PortalCam (P1) capture -> COLMAP model (one shot)")
    ap.add_argument("--data_dir", required=True,
                    help="XGRIDS capture dir (xbin / project_data)")
    ap.add_argument("--output_dir", required=True,
                    help="output dir (images / undistorted-images / lidar-sparse)")
    ap.add_argument("--xbin", default=None,
                    help="xbin path (default: single .xbin under data_dir)")
    ap.add_argument("--xbag_script", default=r"utils\extract_xbag.py",
                    help="path to extract_xbag.py (XBAG reader); relative to cwd")
    ap.add_argument("--ffmpeg", default=r"tools\ffmpeg-9.0.1\bin\ffmpeg.exe",
                    help="ffmpeg executable (falls back to one found on PATH)")
    ap.add_argument("--poses", default=None,
                    help="trajectory CSV, seconds clock (default: "
                         "<data_dir>/project_data/poses.csv, then xbin 内嵌的 poses.csv)")
    ap.add_argument("--potree_dir", default=None,
                    help="Potree model dir (default: <data_dir>/project_data/model)")
    ap.add_argument("--las_path", default=None,
                    help="optional point cloud LAS; overrides --potree_dir")

    ap.add_argument("--extrinsic_mode", choices=["a", "b"], default="b",
                    help="a: extrinsic yaml = T_lc as-is; b: invert it (default b, P1 实测)")
    ap.add_argument("--imu_extrinsic_mode",
                    choices=["imu_to_lidar", "lidar_to_imu", "none"],
                    default="imu_to_lidar",
                    help="extrinsic_imu_lidar.yaml 的约定：imu_to_lidar(默认) / "
                         "lidar_to_imu / none(不加 IMU 杆臂，会带来 ~9 cm 系统性偏移)")
    ap.add_argument("--cam1_chain", choices=["left", "right"], default="left",
                    help="camN extrinsic chain: T_lc0@pose (left) or T_lc0@inv(pose) (right)")
    ap.add_argument("--axis_align", choices=["none", "x180", "y180", "z180"],
                    default="none",
                    help="相机系轴向翻转；P1/K2 用 none，K1 实测需要 z180")

    ap.add_argument("--align_mode", choices=["mean", "start", "end", "none"],
                    default="none",
                    help="图像与 odom 的时钟偏置；默认 none（同一时钟）")
    ap.add_argument("--jpeg_quality", type=int, default=1,
                    help="ffmpeg -q:v, 1=best (default 1)")
    ap.add_argument("--max_frames", type=int, default=0,
                    help="每个相机只解码流首 N 帧（0=全部）。注意流首可能早于 odom "
                         "起点，快速试跑时若报『完全没有重叠』就加大该值")
    ap.add_argument("--frame_step", type=int, default=1,
                    help="每 N 帧留 1 帧（1=全留）。12 fps 的 128 s 视频共 1540 帧，"
                         "SfM/3DGS 通常用 --frame_step 2 或 3 就够")
    ap.add_argument("--undistort_interp",
                    choices=["nearest", "linear", "cubic", "lanczos4"],
                    default="cubic", help="cv2.remap interpolation (default cubic)")
    ap.add_argument("--recenter_principal", choices=["auto", "on", "off"],
                    default="auto",
                    help="auto: 只对 kb4 鱼眼把主点挪回中心；针孔保持标定主点（P1 的 "
                         "cx/cy 偏 ~173 px，硬挪会裁画面并留黑边）")
    ap.add_argument("--max_workers", type=int, default=0,
                    help="undistortion workers; 0 = 60%% of CPU cores")

    ap.add_argument("--num_points", type=int, default=300000,
                    help="target points in the sparse model (default 300000)")
    ap.add_argument("--voxel_size", type=float, default=0.5,
                    help="voxel edge for the second sampling stage (default 0.5 m)")
    ap.add_argument("--random_ratio", type=float, default=0.6,
                    help="fraction of points drawn uniformly in the first stage")
    ap.add_argument("--fmt", choices=["txt", "bin", "both"], default="both",
                    help="COLMAP sparse model format (default both)")
    ap.add_argument("--colmap_camera_model", choices=["OPENCV", "PINHOLE"],
                    default="OPENCV",
                    help="去畸变后写出的相机模型。OPENCV 与现有解析器一致；"
                         "官方 3DGS 只接受 PINHOLE（参数等价，畸变已为 0）")

    ap.add_argument("--colorize", type=int, default=1,
                    help="1=把 Potree 点云投影回图像上色（默认）；0=用 intensity 灰度")
    ap.add_argument("--colorize_scale", type=int, default=4,
                    help="上色时图像降采样倍数（4 -> 1000x750），default 4")
    ap.add_argument("--colorize_rank", type=int, default=6,
                    help="每个点最多尝试最近 N 台相机（default 6）。四条记录一轮、"
                         "同一时刻有 4 台相机，N 太小就只能试同一瞬间的几台，"
                         "覆盖率上不去（本例 4->51%%，12->59%%，耗时翻倍）")
    ap.add_argument("--skip_decode", action="store_true",
                    help="复用 images/ 与 xbin_configs/，不再读 xbin")
    ap.add_argument("--skip_undistort", action="store_true",
                    help="复用 undistorted-images/，沿用其中的内参")
    ap.add_argument("--skip_pointcloud", action="store_true",
                    help="skip point cloud processing")
    ap.add_argument("--stream_cams", default=",".join(str(c) for _, c in STREAM_CAMERAS),
                    help="同类相机之间的轮转顺序（会按 fisheye/pinhole 自动拆成两组），"
                         "逗号分隔，default %(default)s。相机类别本身由画面内容判定，"
                         "这里只影响「同类的两台谁先谁后」；--validate 里点云贴不住"
                         "图像时先调这里")
    ap.add_argument("--cameras", default=None,
                    help="只处理这些相机，逗号分隔（如 camera_2,camera_3）；"
                         "默认全部")
    ap.add_argument("--dump_lidar", action="store_true",
                    help="把 xbin 里的激光原始 envelope 另存到 lidar-raw/（仅供逆向分析）")
    ap.add_argument("--validate", action="store_true",
                    help="render point-cloud -> image overlays into validation/ "
                         "(16 extrinsic combos, one montage)")
    return ap.parse_args()


def load_configs(args, output_dir: Path):
    """返回 (configs, files, frames, stats)。优先复用已落盘的 xbin_configs/。"""
    cfg_dir = output_dir / "xbin_configs"
    if args.skip_decode:
        if not cfg_dir.is_dir():
            raise SystemExit("[error] --skip_decode needs %s" % cfg_dir)
        configs = {p.name: p.read_bytes() for p in cfg_dir.iterdir() if p.is_file()}
        files = {}
        print("[xbin] reused %d config files from %s" % (len(configs), cfg_dir))
        return configs, files, None, {}

    data_dir = Path(args.data_dir)
    xbin = Path(args.xbin) if args.xbin else next(iter(sorted(data_dir.glob("*.xbin"))))
    if not xbin.exists():
        raise SystemExit("[error] missing: %s" % xbin)
    print("[xbin] walking %s ..." % xbin.name)
    frames, configs, files, stats = walk_xbin(
        load_xbag_module(Path(args.xbag_script)), xbin)
    print("[xbin] %d video access units in %d records; lidar envelopes %d "
          "(%d raw points)"
          % (len(frames), stats.get("video_records", 0),
             stats.get("lidar_envelopes", 0), stats.get("lidar_raw_points", 0)))
    print("[xbin] configs: %s" % sorted(configs))
    print("[xbin] embedded files: %s" % sorted(files))

    cfg_dir.mkdir(parents=True, exist_ok=True)
    for name, content in configs.items():
        data = (sort_yaml_content(content)
                if Path(name).suffix.lower() in {".yaml", ".yml"} else content)
        (cfg_dir / name).write_bytes(data)
    if files:
        fdir = output_dir / "xbin_files"
        fdir.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (fdir / name).write_bytes(content)
    if args.dump_lidar:
        dump_lidar_envelopes(load_xbag_module(Path(args.xbag_script)), xbin,
                             output_dir / "lidar-raw")
    return configs, files, frames, stats


def dump_lidar_envelopes(xbag_mod, xbin_path: Path, out_dir: Path, max_env: int = 0):
    """把 topic5 里的激光 envelope 原样落盘：[u64 ts][u32 len][envelope]。

    仅供逆向分析（本脚本不解析这些点）。P1 的点格式是设备私有压缩，字段语义未公开。
    """
    pb = xbag_mod.pb
    x = xbag_mod.Xbag(str(xbin_path))
    _, front_end = x.header_msg()
    rec_start = x.first_record_off(front_end)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_dir / "lidar_envelopes.bin", "wb") as w:
        for rec in x.records(rec_start):
            if rec["topic"] != 5:
                continue
            for env in [e for f, wd, e in pb(rec["payload"]) if f == 1 and wd == 2]:
                inner = pb(env)
                vdata = next((v for f, wd, v in inner if f == 5 and wd == 2), None)
                if vdata is not None and vdata[:4] == b"\x00\x00\x00\x01":
                    continue
                hdr = next((v for f, wd, v in inner if f == 1), None)
                hf = dict((f, v) for f, wd, v in pb(hdr) if wd == 0) if hdr else {}
                w.write(int(hf.get(2, 0) * 500).to_bytes(8, "little"))
                w.write(len(env).to_bytes(4, "little"))
                w.write(env)
                n += 1
                if max_env and n >= max_env:
                    break
            if max_env and n >= max_env:
                break
    print("[lidar] dumped %d raw envelopes -> %s" % (n, out_dir / "lidar_envelopes.bin"))


def build_order_by_class(stream_cams, cams_cfg):
    """把 --stream_cams 的相机顺序按"鱼眼 / 针孔"拆成两串，供同类相机轮转。

    默认 "2,3,0,1" -> 针孔 [2, 3]、鱼眼 [0, 1]，与容器里一轮四条记录的实测顺序
    （针孔、针孔、鱼眼、鱼眼）一致。
    """
    idx = sorted(int(k.split("_")[1]) for k in cams_cfg)
    order = [c for c in stream_cams if c in idx] + [c for c in idx if c not in stream_cams]
    fish = [c for c in order if is_fisheye(cams_cfg["camera_%d" % c])]
    pin = [c for c in order if not is_fisheye(cams_cfg["camera_%d" % c])]
    return {True: fish, False: pin}


def write_outputs(args, cameras_bin, images_bin, points3D, sparse_dir, pcd):
    if pcd is not None:
        out_ply = sparse_dir / "points3D.ply"
        if not o3d.io.write_point_cloud(str(out_ply), pcd, write_ascii=False):
            raise IOError("Failed to write point cloud: %s" % out_ply)
        print("[point cloud] wrote %s (%d points)" % (out_ply, len(pcd.points)))
    cameras_sorted = dict(sorted(cameras_bin.items()))
    if args.fmt in ("bin", "both"):
        write_model(cameras_sorted, images_bin, points3D, str(sparse_dir), ext=".bin")
    if args.fmt in ("txt", "both"):
        write_model(cameras_sorted, images_bin, points3D, str(sparse_dir), ext=".txt")
    print("[colmap] %d cameras, %d images, %d points -> %s (fmt=%s)"
          % (len(cameras_sorted), len(images_bin), len(points3D), sparse_dir, args.fmt))


def run(args):
    timer = StepTimer()

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    raw_dir = output_dir / "images"
    undist_dir = output_dir / "undistorted-images"
    sparse_dir = output_dir / "lidar-sparse"
    for d in (output_dir / "info", sparse_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ---- 1. xbin: 配置 + 帧 ------------------------------------------------
    timer.start("read xbin")
    configs, xfiles, frames, xstats = load_configs(args, output_dir)
    for key in ("camera.yaml", "extrinsic_camera_lidar.yaml"):
        if key not in configs:
            raise SystemExit("[error] %s not found in xbin configs" % key)
    cams_cfg = parse_camera_yaml(configs["camera.yaml"].decode("utf-8", "replace"))
    ext_cl = yaml_key_list(configs["extrinsic_camera_lidar.yaml"]
                           .decode("utf-8", "replace"), "transform")

    imu_entries, T_il = [], np.eye(4)
    if args.imu_extrinsic_mode == "none":
        print("[imu] disabled: poses.csv is treated as the lidar pose; "
              "camera centres will be off by |t_il|")
    elif "extrinsic_imu_lidar.yaml" not in configs:
        print("[imu] WARNING: extrinsic_imu_lidar.yaml not in xbin; using identity "
              "T_il (poses treated as lidar poses)")
    else:
        imu_entries, T_il = build_imu_extrinsic(
            configs["extrinsic_imu_lidar.yaml"], args.imu_extrinsic_mode)
        print("[imu] T_il t=%s (|t|=%.4f m), mode=%s"
              % (T_il[:3, 3].round(4), np.linalg.norm(T_il[:3, 3]),
                 args.imu_extrinsic_mode))
    timer.finish()

    # ---- 2. 解码 + 按画面内容分相机 ---------------------------------------
    timer.start("decode frames")
    table = None
    if args.skip_decode:
        if not raw_dir.is_dir():
            raise SystemExit("[error] --skip_decode needs %s" % raw_dir)
        print("[decode] skipped (--skip_decode), reusing %s" % raw_dir)
        cam_keys = sorted(p.name for p in raw_dir.iterdir() if p.is_dir())
    else:
        ffmpeg = args.ffmpeg if Path(args.ffmpeg).exists() else shutil.which("ffmpeg")
        if not ffmpeg:
            raise SystemExit("[error] ffmpeg not found (pass --ffmpeg)")
        decoded = decode_all_frames(frames, ffmpeg, output_dir, args.jpeg_quality)
        stream_cams = tuple(int(x) for x in args.stream_cams.split(",") if x.strip())
        table = assign_frames(decoded, frames,
                              build_order_by_class(stream_cams, cams_cfg), raw_dir,
                              frame_step=args.frame_step, max_frames=args.max_frames)
        if not table:
            raise SystemExit("[error] 没有解出任何图像")
        with open(output_dir / "frames_ts.csv", "w") as w:
            w.write("cam,frame_tag,ts_ns\n")
            for cam_key, ts_ns, name in table:
                w.write("%s,%s,%d\n" % (cam_key, os.path.splitext(name)[0], ts_ns))
        cam_keys = []
        for cam_key, _, _ in table:
            if cam_key not in cam_keys:
                cam_keys.append(cam_key)
    if args.cameras:
        wanted = [c.strip() for c in args.cameras.split(",") if c.strip()]
        missing = [c for c in wanted if c not in cam_keys]
        if missing:
            raise SystemExit("[error] --cameras 里的 %s 不在已解码的相机流里（有 %s）"
                             % (missing, cam_keys))
        cam_keys = wanted
    for cam_key in cam_keys:
        if cam_key not in cams_cfg:
            raise SystemExit("[error] %s 在 camera.yaml 里找不到对应标定" % cam_key)
    print("[camera] cameras: %s" % cam_keys)
    timer.finish()

    # ---- 3. calibration.json（相机 + imu 杆臂）-----------------------------
    timer.start("write calibration.json")
    calib = {"cameras": [], "imu": imu_entries}
    for cam_key in cam_keys:
        cam_idx = int(cam_key.split("_")[1])
        cfg = cams_cfg[cam_key]
        T_lc = build_T_lc(ext_cl, cfg["camera_pose"], cam_idx,
                          args.extrinsic_mode, args.cam1_chain)
        model = cfg.get("camera_model", "kb4")
        dist_keys = ("k1", "k2", "k3", "k4") if model == "kb4" \
            else ("k1", "k2", "p1", "p2", "k3")
        calib["cameras"].append({
            "name": cam_key,
            "id": cam_idx,
            "width": cfg["width"],
            "height": cfg["height"],
            "intrinsic": dict(zip(("fl_x", "fl_y", "cx", "cy"), cfg["intrinsic"])),
            "distortion": {
                "model": "OPENCV_FISHEYE" if model == "kb4" else "OPENCV",
                "params": dict(zip(dist_keys, cfg["distortion"])),
            },
            "transform_from_lidar": T_lc_to_transform_from_lidar(T_lc),
        })
    with open(output_dir / "info" / "calibration.json", "w") as w:
        json.dump(calib, w, indent=2)
    print("[calib] wrote calibration.json (extrinsic_mode=%s, cam1_chain=%s, imu=%s)"
          % (args.extrinsic_mode, args.cam1_chain, args.imu_extrinsic_mode))
    timer.finish()

    # ---- 4. undistort -> undistorted-images --------------------------------
    timer.start("undistort images")
    workers = args.max_workers if args.max_workers > 0 else \
        max(1, int((os.cpu_count() or 1) * _DEFAULT_WORKER_RATIO))
    interp_map = {"nearest": cv2.INTER_NEAREST, "linear": cv2.INTER_LINEAR,
                  "cubic": cv2.INTER_CUBIC, "lanczos4": cv2.INTER_LANCZOS4}
    print("[undistort] interp=%s, workers=%d, recenter=%s"
          % (args.undistort_interp, workers, args.recenter_principal))
    per_camera = {}
    for cam_key in cam_keys:
        cfg = cams_cfg[cam_key]
        stamps, paths, names = list_frame_stamps(raw_dir / cam_key)
        if args.skip_undistort:
            out_stamps, _, out_names = list_frame_stamps(undist_dir / cam_key)
            intrinsic = target_intrinsic(cfg, args.recenter_principal)
            print("[%s] undistort skipped, reusing %d images" % (cam_key, len(out_names)))
            stamps, names = out_stamps, out_names
        else:
            intrinsic, stamps, names = undistort_camera(
                cam_key, cfg, stamps, paths, names,
                undist_dir / cam_key, max_workers=workers,
                interp=interp_map[args.undistort_interp],
                recenter=args.recenter_principal)
        per_camera[cam_key] = (intrinsic, stamps, names)
    timer.finish()

    # ---- 5. odom: poses.csv (s) -> odom-realtime.csv (ns) ------------------
    timer.start("load odom")
    poses_path = Path(args.poses) if args.poses else data_dir / "project_data" / "poses.csv"
    if not poses_path.is_absolute():
        poses_path = data_dir / poses_path
    if not poses_path.exists() and "poses.csv" in xfiles:
        print("[odom] %s not found, fallback to the xbin copy"
              % (data_dir / "project_data" / "poses.csv"))
        poses_path = output_dir / "xbin_files" / "poses.csv"
    if not poses_path.exists():
        raise SystemExit("[error] missing: %s" % poses_path)
    stamps_s, xyz_s, quat_s = load_odom(poses_path)
    odom_stamps, odom_xyz, odom_quat = stamps_s * 1e9, xyz_s, quat_s

    np.savetxt(str(output_dir / "odom-realtime.csv"),
               np.column_stack([odom_stamps, odom_xyz, odom_quat]),
               delimiter=",", fmt=["%.0f", "%.6f", "%.6f", "%.6f",
                                   "%.8f", "%.8f", "%.8f", "%.8f"])
    print("[odom] %d poses from %s, freq=%.2f Hz, duration=%.2f s"
          % (len(odom_stamps), poses_path.name,
             1e9 / np.median(np.diff(odom_stamps)),
             (odom_stamps[-1] - odom_stamps[0]) / 1e9))
    if imu_entries:
        lever = np.einsum("nij,j->ni", Rot.from_quat(odom_quat).as_matrix(), T_il[:3, 3])
        print("[imu] world-frame lever arm mean=%s std=%s m (z=%+.4f m)"
              % (lever.mean(0).round(4), lever.std(0).round(4), lever[:, 2].mean()))
    timer.finish()

    # ---- 6. 图像位姿：位姿链 + 过滤超出 odom 范围的帧 ----------------------
    timer.start("build camera poses")
    all_stamps = np.concatenate([per_camera[k][1] for k in cam_keys])
    offset = compute_time_offset(all_stamps, odom_stamps, mode=args.align_mode)
    print("[align] image vs odom offset = %.6f s, mode=%s" % (offset / 1e9, args.align_mode))
    print("[align] image range %.3f -> %.3f"
          % (all_stamps.min() / 1e9, all_stamps.max() / 1e9))
    print("[align] odom  range %.3f -> %.3f"
          % (odom_stamps[0] / 1e9, odom_stamps[-1] / 1e9))
    if (all_stamps.max() - offset < odom_stamps[0]) or \
            (all_stamps.min() - offset > odom_stamps[-1]):
        raise SystemExit(
            "[error] 图像时间戳与 odom 完全不重叠，无法给任何帧定位姿。\n"
            "        image %.3f..%.3f  vs  odom %.3f..%.3f\n"
            "        时钟不一致时用 --align_mode mean"
            % (all_stamps.min() / 1e9, all_stamps.max() / 1e9,
               odom_stamps[0] / 1e9, odom_stamps[-1] / 1e9))

    cameras_bin, images_bin, pose_frames = {}, {}, {}
    frame_meta = []
    image_id, skipped = 1, 0
    for cam_out_id, cam_key in enumerate(cam_keys, start=1):
        intrinsic, stamps, names = per_camera[cam_key]
        cfg = cams_cfg[cam_key]
        if args.colmap_camera_model == "PINHOLE":
            params = np.array([intrinsic["fl_x"], intrinsic["fl_y"],
                               intrinsic["cx"], intrinsic["cy"]], dtype=np.float64)
        else:
            params = np.array([intrinsic["fl_x"], intrinsic["fl_y"],
                               intrinsic["cx"], intrinsic["cy"],
                               0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        cameras_bin[cam_out_id] = Camera(id=cam_out_id, model=args.colmap_camera_model,
                                         width=intrinsic["width"],
                                         height=intrinsic["height"], params=params)

        cam_idx = int(cam_key.split("_")[1])
        T_lc = build_T_lc(ext_cl, cfg["camera_pose"], cam_idx,
                          args.extrinsic_mode, args.cam1_chain) @ AXIS_FIX[args.axis_align]
        # 上色 / 验证都用去畸变后的针孔图 + 针孔内参，鱼眼相机也统一（畸变已为 0）
        K_pin = np.array([[intrinsic["fl_x"], 0.0, intrinsic["cx"]],
                          [0.0, intrinsic["fl_y"], intrinsic["cy"]],
                          [0.0, 0.0, 1.0]], dtype=np.float64)
        D_pin = np.zeros(5, dtype=np.float64)
        kept = []
        for stamp, img_name in zip(stamps, names):
            t_query = stamp - offset
            R_wb, t_wb = interpolate_pose(t_query, odom_stamps, odom_xyz, odom_quat)
            if R_wb is None:
                skipped += 1
                continue
            kept.append(int(stamp))
            R_wc, t_wc = build_camera_pose(R_wb, t_wb, T_il, T_lc)
            R_cw, t_cw = invert_pose(R_wc, t_wc)
            qvec, tvec = pose_to_colmap_qt(R_cw, t_cw)
            images_bin[image_id] = Image(
                id=image_id, qvec=qvec, tvec=tvec, camera_id=cam_out_id,
                name="%s/%s" % (cam_key, img_name),
                xys=np.zeros((0, 2), dtype=np.float64),
                point3D_ids=np.zeros(0, dtype=np.int64))
            frame_meta.append(dict(
                image_id=image_id, cam=cam_key, ts_ns=int(stamp),
                T_wc=_as_mat4(R_wc, t_wc), T_cw=_as_mat4(R_cw, t_cw),
                K=K_pin, D=D_pin,
                W=int(intrinsic["width"]), H=int(intrinsic["height"]),
                path=undist_dir / cam_key / img_name))
            image_id += 1
        pose_frames[cam_key] = kept
        print("[%s] registered %d images (colmap camera %d)"
              % (cam_key, len(kept), cam_out_id))
    print("[images] total registered %d, skipped %d (outside odom range)"
          % (len(images_bin), skipped))
    if not images_bin:
        raise SystemExit(
            "[error] 没有任何图像进入模型。检查 --align_mode "
            "（--max_frames 取的是每个相机的流首若干帧，可能早于 odom 起点）")
    timer.finish()

    # ---- 7. 点云：Potree / LAS -> lidar-sparse/points3D.ply ----------------
    timer.start("process point cloud")
    points3D, pcd, cloud_src = {}, None, "none"
    if args.skip_pointcloud:
        print("[point cloud] skipped (--skip_pointcloud)")
    else:
        if args.las_path:
            las_path = Path(args.las_path)
            if not las_path.is_absolute():
                las_path = data_dir / las_path
            if not las_path.exists():
                raise SystemExit("[error] missing: %s" % las_path)
            xyz, colors = load_las_cloud(las_path)
            cloud_src = "las:%s" % las_path.name
        else:
            potree_dir = Path(args.potree_dir) if args.potree_dir \
                else data_dir / "project_data" / "model"
            xyz, inten, meta = load_potree_cloud(potree_dir)
            colors = np.repeat((np.clip(inten, 0.0, 255.0) / 255.0)[:, None], 3, axis=1)
            cloud_src = "potree:%s" % potree_dir.name

        if args.colorize and frame_meta:
            t_col = time.perf_counter()
            rgb, filled = colorize_points(
                xyz, frame_meta, max_rank=args.colorize_rank, scale=args.colorize_scale)
            frac = float(filled.mean()) if len(filled) else 0.0
            print("[colorize] %d/%d points (%.1f%%) got an image colour in %.1f s"
                  % (int(filled.sum()), len(filled), 100.0 * frac,
                     time.perf_counter() - t_col))
            if filled.any():
                colors = np.asarray(colors, dtype=np.float64).copy()
                colors[filled] = rgb[filled].astype(np.float64) / 255.0

        pcd = build_pcd(xyz, colors, voxel_size=args.voxel_size,
                        random_ratio=args.random_ratio,
                        target_num_points=args.num_points)
        points3D = build_points3D_dict(pcd)
    timer.finish()

    # ---- 8. 写 COLMAP 模型 ------------------------------------------------
    timer.start("write COLMAP model")
    write_outputs(args, cameras_bin, images_bin, points3D, sparse_dir, pcd)
    timer.finish()

    # ---- 9. 可选：外参方向验证图 ------------------------------------------
    if args.validate:
        timer.start("validation overlays")

        def pose_at_frame(ts_ns, T_lc):
            R_wb, t_wb = interpolate_pose(ts_ns - offset, odom_stamps, odom_xyz, odom_quat)
            if R_wb is None:
                return None
            R_wc, t_wc = build_camera_pose(R_wb, t_wb, T_il, T_lc)
            return _as_mat4(R_wc, t_wc)

        for cam_key in cam_keys:
            frames_of_cam = [m for m in frame_meta if m["cam"] == cam_key]
            if not frames_of_cam:
                continue
            stats = make_validation_overlays(
                np.zeros((0, 3)) if args.skip_pointcloud else xyz,
                frames_of_cam, ext_cl, cams_cfg, T_il, pose_at_frame, cam_key,
                output_dir / "validation", ["none", "x180", "y180", "z180"],
                ["a", "b"], ["left", "right"])
            print("[validate] %s: %s" % (cam_key, stats))
        print("[validate] see %s — 选地面在画面下方、点云贴住表面的组合，"
              "再用 --extrinsic_mode/--cam1_chain/--axis_align 复跑"
              % (output_dir / "validation"))
        timer.finish()

    # ---- 10. summary -------------------------------------------------------
    summary = dict(
        data_dir=str(data_dir), output_dir=str(output_dir),
        xbin_stats=xstats, cloud_source=cloud_src,
        stream_cams=args.stream_cams, frame_step=args.frame_step,
        extrinsic_mode=args.extrinsic_mode, cam1_chain=args.cam1_chain,
        imu_extrinsic_mode=args.imu_extrinsic_mode,
        imu_lidar_transform=T_il.tolist() if imu_entries else None,
        axis_align=args.axis_align, align_mode=args.align_mode,
        time_offset_s=offset / 1e9,
        colmap_camera_model=args.colmap_camera_model,
        colorize=bool(args.colorize),
        cameras={k: i for i, k in enumerate(cam_keys, start=1)},
        frames={k: len(pose_frames.get(k, [])) for k in cam_keys},
        poses=len(odom_stamps), images=len(images_bin), points=len(points3D),
        calib=cams_cfg, extrinsic_camera_lidar=ext_cl,
    )
    with open(output_dir / "run_summary.json", "w") as w:
        json.dump(summary, w, indent=2, default=str)

    timer.summary()
    print("\n[done] COLMAP model at: %s" % sparse_dir)
    print("       images:   %s" % undist_dir)
    print("       import in COLMAP GUI: --image_path \"%s\" --import_path \"%s\""
          % (undist_dir, sparse_dir))


if __name__ == "__main__":
    run(parse_args())
