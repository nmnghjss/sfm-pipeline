#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
xgrids_k2_data_parser.py
========================
一条命令把 XGRIDS（其域）Lixel K2 采集目录直接构建成 COLMAP 模型。

原先是 xgrids_to_pipeline_for_k2.py（XBAG 解析 / 标定提取 / 位姿组装）+
lidar_data_parser_for_K2.py（去畸变 / odom 插值 / 稀疏模型写出）两步，现已合并进
本脚本（那两个文件已删除）；输出目录沿用 lidar_data_parser.py 的布局。

输入（一次采集目录）：
    <data_dir>/<name>.xbin              XBAG 容器（H.264 视频流 + 标定包）
    <data_dir>/project_data/poses.csv  LIO 实时轨迹（秒, x y z qx qy qz qw）
    <data_dir>/map.las                 SLAM 彩色点云地图（世界系 ≈ 激光系）

输出（--output_dir）：
    fisheye-images/{left,right,front}/<ns>.jpg    xbin 里的原始帧，文件名=捕获时间戳
    undistorted-images/{left,right,front}/<ns>.jpg
    lidar-sparse/cameras.{bin,txt}                相机内参（默认 OPENCV，畸变已去）
    lidar-sparse/images.{bin,txt}                 图像位姿（COLMAP world->camera）
    lidar-sparse/points3D.ply                     降采样后的彩色点云（带法向）
    info/calibration.json                         相机内参 + transform_from_lidar + imu 杆臂
    odom-realtime.csv                             poses.csv 时间戳 ×1e9（纳秒）
    colorized-realtime.las                        map.las 硬链接/复制
    frames_ts.csv                                 每帧时间戳对照（cam, frame_tag, ts_ns）
    xbin_configs/                                 xbin 里的原始标定文件
    validation/                                   可选（--validate）：点云 → 图像投影叠加
    run_summary.json                              本次运行的各项参数

位姿链路
--------
    p_cam = T_cw @ p_world
    T_wc  = T_world_body(odom, 插值) @ T_il(IMU->LiDAR 杆臂) @ T_lc(相机在激光系) @ R_fix

* poses.csv 是 LIO 输出的 body(IMU) 位姿；点云 map.las 是激光位姿建的，所以
  T_il 不能省。省掉会把相机整体平移 |t_il|（K2 实测 9.1 cm，世界系 z 约 8 cm，
  沿轨迹几乎恒定），表现为"点云与图像位姿之间的系统性偏移"。
  T_il 来自 xbin 里的 extrinsic_imu_lidar.yaml，用 --imu_extrinsic_mode 指定方向。
* T_lc 来自 extrinsic_camera_lidar.yaml；其方向无文档，--extrinsic_mode a|b 二选一，
  先用 --validate 目检再定（K2 实测 b）。
* R_fix 来自 --axis_align，只翻转相机坐标轴。K2 用 none；K1 实测需要 z180。
  COLMAP 期望 OpenCV 约定（X 右 / Y 下 / Z 前），原生 3DGS 直接读 COLMAP 模型，
  所以这里不要为了 3DGS 额外翻转。

用法
----
    # 完整流程
    python lidar_tools/xgrids_k2_data_parser.py \\
        --data_dir   "E:\\lidar-data\\qiyu-data\\9-白色的车-快" \\
        --output_dir "E:\\lidar-data\\qiyu-data\\9-白色的车-快\\colmap"

    # 先跑验证图，确认外参方向
    python lidar_tools/xgrids_k2_data_parser.py --data_dir ... --output_dir ... --validate

    # 复用已解码 / 已去畸变的图像，只重算位姿与模型（迭代调参用）
    python lidar_tools/xgrids_k2_data_parser.py --data_dir ... --output_dir ... \\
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
import laspy
import numpy as np
import open3d as o3d
import yaml
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sfm.read_write_model import Camera, Image, Point3D, write_model
from utils.unicode_paths import imread as unicode_imread, imwrite as unicode_imwrite

# xbin 里视频记录的轮转顺序 -> 相机名。xbin 没有显式相机编号，只能按记录顺序推断。
#
# 注意：K2 实测的记录顺序是 front -> camera_1 -> camera_0，而不是 front -> camera_0 ->
# camera_1。用独立的 SfM 重建（3D-result/sparse/0）交叉验证：按旧映射时 left/right 的
# 位姿与 SfM 相差 179.5° / 7.4 cm（正好是两台背靠背鱼眼互换），交换后降到 0.6° /
# 1.3 cm，与 front 的 0.5° / 1.3 cm 一致。若某台设备记录顺序不同，交换下面两个相机名。
STREAM_CAMERAS = ((1, "right"), (2, "left"), (0, "front"))
# camera.yaml 里的 camera_N 编号 -> 相机名
CONFIG_CAMERAS = ((0, "left"), (1, "right"), (2, "front"))
STREAM_OF_CAMERA = {name: stream for stream, name in STREAM_CAMERAS}
# COLMAP 相机 id：沿用 lidar_data_parser.py 的 left=1 / right=2，前视接在 3
COLMAP_CAMERA_IDS = {"left": 1, "right": 2, "front": 3}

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
    """Return list of floats for `key:` given as inline [..] or '- v' items."""
    m = re.search(rf"^\s*{re.escape(key)}:\s*\[(.*?)\]", text, re.M | re.S)
    if m:
        return [float(x) for x in m.group(1).replace("\n", " ").split(",") if x.strip()]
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
    """遍历 XBAG，返回 (frames, configs)。

    frames  [(stream_idx, ts_ns, h264_annexb_au), ...]，stream_idx 经
            STREAM_CAMERAS 映射到 left/right/front。
    configs {文件名: 内容字节}：camera.yaml / extrinsic_*.yaml / imu.yaml / ...
    """
    pb = xbag_mod.pb
    x = xbag_mod.Xbag(str(xbin_path))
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
                stream = video_rec_count % len(STREAM_CAMERAS)
                video_rec_count += 1
                for ts_half_us, au in parsed:
                    frames.append((stream, int(ts_half_us) * 500, au))  # -> ns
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

    frames.sort(key=lambda f: (f[0], f[1]))
    return frames, configs


# ---------------------------------------------------------------------------
# 1. decode frames: one ffmpeg pass per camera, renamed to ns timestamps
# ---------------------------------------------------------------------------
def decode_camera_frames(frames, stream, ffmpeg, work_dir: Path, out_dir: Path,
                         jpeg_quality: int = 1, max_frames: int = 0):
    """把一个相机的 H.264 access unit 拼成裸流交给 ffmpeg，解出的第 i 张
    对应 cam_frames[i]，因此可以直接用其时间戳命名。"""
    cam_frames = [f for f in frames if f[0] == stream]
    cam_frames.sort(key=lambda f: f[1])
    if max_frames > 0:
        cam_frames = cam_frames[:max_frames]
    if not cam_frames:
        return []

    tmp = work_dir / f"_stream{stream}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with open(tmp / "stream.h264", "wb") as w:
        for _, _, au in cam_frames:
            w.write(au)
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(tmp / "stream.h264"),
         "-q:v", str(jpeg_quality), str(tmp / "f_%05d.jpg")],
        check=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    jpgs = sorted(tmp.glob("f_*.jpg"))
    assert len(jpgs) == len(cam_frames), \
        f"decoded {len(jpgs)} != frames {len(cam_frames)} for stream{stream}"
    table = []
    for frame, jpg in zip(cam_frames, jpgs):
        ts_ns = frame[1]
        shutil.move(str(jpg), str(out_dir / f"{ts_ns}.jpg"))
        table.append((stream, jpg.stem, ts_ns))
    shutil.rmtree(tmp)
    return table


def list_frame_stamps(images_dir: Path):
    """读取已解码目录，返回按时间戳排序的 (stamps, paths, names)。

    stamps 用 int64 保存：纳秒时间戳约 1.8e18，float64 只有 15-16 位有效数字，
    转成 float 会让文件名末几位被舍入而对不上真实文件。
    """
    paths = [p for p in glob.glob(str(images_dir / "*"))
             if os.path.splitext(p)[1].lower() in _IMAGE_EXTS]
    if not paths:
        raise SystemExit(f"[error] no images under {images_dir}")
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
    """Return T_lc: camera pose in lidar frame (p_lidar = T_lc @ p_cam)。"""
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
        raise ValueError(f"unsupported imu_extrinsic_mode: {imu_extrinsic_mode}")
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
    raise ValueError(f"Unknown align mode: {mode}")


def align_to_colmap_axis(R_wc, t_wc, mode):
    """在相机系上右乘 R_fix；只改姿态，不改相机中心。

    本脚本把 R_fix 直接并进 T_lc（等价），这里保留函数以便和
    lidar_data_parser.align_to_colmap_axis 对照。
    """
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


def undistort_camera(name, cfg, stamps, paths, names, out_dir: Path,
                     max_workers=4, interp=cv2.INTER_CUBIC):
    """去畸变一个相机的全部图像，返回 (intrinsic, stamps, names)。

    目标内参用标定的焦距，主点强制回图像中心（width/2, height/2）：
    鱼眼标定的 cx/cy 与几何中心常有偏差，重定心后输出才是标准针孔模型。
    """
    os.makedirs(out_dir, exist_ok=True)
    if len(paths) == 0:
        raise RuntimeError(f"No images to undistort for camera {name}")

    sample = unicode_imread(paths[0])
    if sample is None:
        raise RuntimeError(f"Cannot read sample image: {paths[0]}")

    W, H = int(cfg["width"]), int(cfg["height"])
    K = make_K(cfg)
    D = np.array(distort_params(cfg), dtype=np.float64)
    target_K = K.copy()
    target_K[0, 2], target_K[1, 2] = W / 2.0, H / 2.0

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
            raise RuntimeError(f"Cannot read image: {src}")
        out_path = os.path.join(out_dir, out_name)
        if not unicode_imwrite(out_path, cv2.remap(img, map1, map2, interp)):
            raise RuntimeError(f"Cannot write image: {out_path}")

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for fut in as_completed([ex.submit(worker, t) for t in zip(paths, names)]):
            fut.result()

    intrinsic = {
        "fl_x": float(target_K[0, 0]), "fl_y": float(target_K[1, 1]),
        "cx": float(target_K[0, 2]), "cy": float(target_K[1, 2]),
        "width": W, "height": H,
    }
    print(f"[{name}] undistorted {len(paths)} images -> {out_dir} "
          f"(fx={intrinsic['fl_x']:.3f} fy={intrinsic['fl_y']:.3f} "
          f"cx={intrinsic['cx']:.1f} cy={intrinsic['cy']:.1f} {W}x{H})")
    return intrinsic, stamps, names


# ---------------------------------------------------------------------------
# 5. point cloud: two-stage down-sampling + normals -> points3D
# ---------------------------------------------------------------------------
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


def process_point_cloud(las_path, out_ply, voxel_size=0.5, random_ratio=0.6,
                        target_num_points=500000, seed=42):
    """读取 LAS，降采样并估法向后写 PLY，返回 open3d 点云。"""
    print(f"[point cloud] reading {las_path}")
    las = laspy.read(str(las_path))
    pts = np.vstack([las.x, las.y, las.z]).T.astype(np.float64)

    has_color = all(hasattr(las, c) for c in ("red", "green", "blue"))
    colors = None
    if has_color:
        colors = np.vstack([np.asarray(las.red), np.asarray(las.green),
                            np.asarray(las.blue)]).T.astype(np.float64)
        # LAS 颜色可能是 uint16 也可能是 uint8，Open3D 只接受 [0,1]
        colors /= 65535.0 if colors.max() > 255 else 255.0

    n_total = len(pts)
    print(f"[point cloud] {n_total} points, target={target_num_points}, "
          f"voxel_size={voxel_size}")
    if n_total > target_num_points:
        data = pts if colors is None else np.concatenate([pts, colors], axis=1)
        sampled = two_stage_point_cloud_sample(
            data, target_num_points, voxel_size, random_ratio,
            rng=np.random.default_rng(seed))
        pts = sampled[:, :3]
        colors = None if colors is None else sampled[:, 3:]
        print(f"[point cloud] two-stage downsample: {n_total} -> {len(pts)}")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors)
    else:
        pcd.paint_uniform_color([0.5, 0.5, 0.5])

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    pcd.orient_normals_towards_camera_location(np.array([0.0, 0.0, 0.0]))

    os.makedirs(os.path.dirname(str(out_ply)), exist_ok=True)
    if not o3d.io.write_point_cloud(str(out_ply), pcd, write_ascii=False):
        raise IOError(f"Failed to write point cloud: {out_ply}")
    print(f"[point cloud] wrote {out_ply} ({len(pcd.points)} points)")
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
# 6. validation overlays: project the point cloud into the frames
# ---------------------------------------------------------------------------
def project_points(pts_cam, cfg):
    """按相机模型把 Nx3 相机系点投到像素坐标（kb4 鱼眼 / OPENCV 针孔）。"""
    pts = pts_cam.reshape(-1, 1, 3).astype(np.float64)
    K = make_K(cfg)
    D = np.array(distort_params(cfg), dtype=np.float64)
    if is_fisheye(cfg):
        uv, _ = cv2.fisheye.projectPoints(pts, np.zeros(3), np.zeros(3), K, D)
    else:
        uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, D)
    return uv.reshape(-1, 2)


def make_validation_overlays(las_path, pose_at, frame_ts_by_cam, cams_cfg, ext_vals,
                             T_il, extrinsic_mode, cam1_chain, axis_align,
                             out_dir: Path, raw_dir: Path, frame_index: int,
                             n_points: int = 200000, max_dist: float = 8.0):
    """把点云采样点按当前链路投到三路原始帧上，用于目检外参方向/轴向。

    只保留每台相机 max_dist 米内的点：整张地图 30 m 外的点占绝大多数，
    混进来会把画面画成一片噪点，反而看不出是否贴合表面。
    """
    fix = AXIS_FIX[axis_align]
    (out_dir / "validation").mkdir(parents=True, exist_ok=True)

    las = laspy.read(str(las_path))
    stride = max(1, len(las.x) // n_points)
    P = np.vstack([las.x, las.y, las.z]).T.astype(np.float64)[::stride]
    rgb = np.vstack([las.red, las.green, las.blue]).T.astype(np.float64)[::stride]
    rgb = np.clip(rgb / (65535.0 if rgb.max() > 255 else 255.0), 0, 1)
    del las

    results = {}
    for cam_idx, cam_name in CONFIG_CAMERAS:
        ts_list = frame_ts_by_cam.get(cam_name)
        if not ts_list:
            continue
        ts_ns = ts_list[min(frame_index, len(ts_list) - 1)]
        cfg = cams_cfg[f"camera_{cam_idx}"]
        T_lc = T_il @ build_T_lc(ext_vals, cfg["camera_pose"], cam_idx,
                                 extrinsic_mode, cam1_chain) @ fix

        hit = project_frame(ts_ns, cfg, T_lc, P, rgb, pose_at, max_dist)
        img = unicode_imread(raw_dir / cam_name / f"{ts_ns}.jpg")
        if img is None:
            raise RuntimeError(f"Cannot read frame for validation: "
                               f"{raw_dir / cam_name / f'{ts_ns}.jpg'}")
        vis = cv2.resize(img, (1000, 750))
        W, H = cfg["width"], cfg["height"]
        for (u, v), c in zip(hit["uv"][::2], hit["rgb"][::2]):
            cv2.circle(vis, (int(u * 1000.0 / W), int(v * 750.0 / H)), 1,
                       (int(c[2]), int(c[1]), int(c[0])), -1)
        cv2.putText(vis, f"{cam_name} mode={extrinsic_mode}/{cam1_chain} "
                         f"axis={axis_align} r<{max_dist:.0f}m inimg={len(hit['uv'])}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        path = out_dir / "validation" / f"proj_{cam_name}_{extrinsic_mode}_{cam1_chain}.jpg"
        if not unicode_imwrite(path, vis):
            raise RuntimeError(f"Cannot write validation image: {path}")
        results[cam_name] = dict(frame_ts=ts_ns, points_in_image=len(hit["uv"]))
    return results


def project_frame(ts_ns, cfg, T_lc, P, rgb, pose_at, max_dist=0.0):
    """把世界系点云投影到某一帧，返回落在画面内的 (uv, rgb)。"""
    T_wb = pose_at(ts_ns)                         # body pose in world
    if T_wb is None:
        return {"uv": np.zeros((0, 2)), "rgb": np.zeros((0, 3))}
    T_cw = inv4(T_wb @ T_lc)
    if max_dist > 0:
        centre = -T_cw[:3, :3].T @ T_cw[:3, 3]
        near = np.linalg.norm(P - centre, axis=1) < max_dist
        P, rgb = P[near], rgb[near]
    Pc = (T_cw[:3, :3] @ P.T).T + T_cw[:3, 3]
    front = Pc[:, 2] > 0.1
    uv = project_points(Pc[front], cfg)
    W, H = cfg["width"], cfg["height"]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return {"uv": uv[inside], "rgb": rgb[front][inside]}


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
        print(f"\n[step] >>> {label} ...")
        self.step_start = time.perf_counter()

    def finish(self):
        elapsed = time.perf_counter() - self.step_start
        self.records.append((self.current or "unknown", elapsed))
        print(f"[time] {self.current}: {elapsed:.2f} s")
        self.current = None

    def summary(self):
        total = time.perf_counter() - self.t0
        print("\n" + "=" * 62)
        print("[time summary]")
        for label, elapsed in self.records:
            print(f"  {label:<42s} {elapsed:>8.2f} s")
        print("-" * 62)
        print(f"  {'total':<42s} {total:>8.2f} s ({total / 60:.2f} min)")
        print("=" * 62)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(
        description="XGRIDS K2 capture -> COLMAP model (one shot)")
    ap.add_argument("--data_dir", required=True,
                    help="XGRIDS capture dir (xbin / map.las / project_data)")
    ap.add_argument("--output_dir", required=True,
                    help="output dir (fisheye-images / undistorted-images / lidar-sparse)")
    ap.add_argument("--xbin", default=None,
                    help="xbin path (default: single .xbin under data_dir)")
    ap.add_argument("--xbag_script", default=r"utils\extract_xbag.py",
                    help="path to extract_xbag.py (XBAG reader); relative to cwd")
    ap.add_argument("--ffmpeg", default=r"tools\ffmpeg-9.0.1\bin\ffmpeg.exe",
                    help="ffmpeg executable (falls back to one found on PATH)")
    ap.add_argument("--poses", default=None,
                    help="trajectory CSV, seconds clock (default: "
                         "<data_dir>/project_data/poses.csv)")
    ap.add_argument("--las_path", default=None,
                    help="point cloud LAS (default: <data_dir>/map.las)")

    ap.add_argument("--extrinsic_mode", choices=["a", "b"], default="b",
                    help="a: extrinsic yaml = T_lc as-is; b: invert it (default b)")
    ap.add_argument("--imu_extrinsic_mode",
                    choices=["imu_to_lidar", "lidar_to_imu", "none"],
                    default="imu_to_lidar",
                    help="extrinsic_imu_lidar.yaml 的约定：imu_to_lidar(默认) / "
                         "lidar_to_imu / none(不加 IMU 杆臂，会带来 ~9 cm 系统性偏移)")
    ap.add_argument("--cam1_chain", choices=["left", "right"], default="left",
                    help="camN extrinsic chain: T_lc0@pose (left) or T_lc0@inv(pose) (right)")
    ap.add_argument("--axis_align", choices=["none", "x180", "y180", "z180"],
                    default="none",
                    help="相机系轴向翻转；K2 用 none，K1 实测需要 z180")

    ap.add_argument("--align_mode", choices=["mean", "start", "end", "none"],
                    default="none",
                    help="图像与 odom 的时钟偏置；默认 none（同一时钟）")
    ap.add_argument("--jpeg_quality", type=int, default=1,
                    help="ffmpeg -q:v, 1=best (default 1)")
    ap.add_argument("--max_frames", type=int, default=0,
                    help="每个相机只解码流首 N 帧（0=全部）。注意流首可能早于 odom "
                         "起点，快速试跑时若报『完全没有重叠』就加大该值")
    ap.add_argument("--undistort_interp",
                    choices=["nearest", "linear", "cubic", "lanczos4"],
                    default="cubic", help="cv2.remap interpolation (default cubic)")
    ap.add_argument("--max_workers", type=int, default=0,
                    help="undistortion workers; 0 = 60%% of CPU cores")

    ap.add_argument("--num_points", type=int, default=3000000,
                    help="target points in the sparse model (default 3000000)")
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

    ap.add_argument("--skip_decode", action="store_true",
                    help="复用 fisheye-images/ 与 xbin_configs/，不再读 xbin")
    ap.add_argument("--skip_undistort", action="store_true",
                    help="复用 undistorted-images/，沿用其中的内参")
    ap.add_argument("--skip_pointcloud", action="store_true",
                    help="skip point cloud processing")
    ap.add_argument("--validate", action="store_true",
                    help="render point-cloud -> image overlays into validation/ "
                         "(both extrinsic modes)")
    ap.add_argument("--validate_frame", type=int, default=100,
                    help="which frame index per camera to render (default 100)")
    return ap.parse_args()


def load_configs(args, output_dir: Path):
    """返回 (configs, frames)。优先复用已落盘的 xbin_configs/。"""
    cfg_dir = output_dir / "xbin_configs"
    if args.skip_decode:
        if not cfg_dir.is_dir():
            raise SystemExit(f"[error] --skip_decode needs {cfg_dir}")
        configs = {p.name: p.read_bytes() for p in cfg_dir.iterdir() if p.is_file()}
        print(f"[xbin] reused {len(configs)} config files from {cfg_dir}")
        return configs, None

    data_dir = Path(args.data_dir)
    xbin = Path(args.xbin) if args.xbin else next(data_dir.glob("*.xbin"))
    if not xbin.exists():
        raise SystemExit(f"[error] missing: {xbin}")
    print(f"[xbin] walking {xbin.name} ...")
    frames, configs = walk_xbin(load_xbag_module(Path(args.xbag_script)), xbin)
    counts = {n: sum(1 for f in frames if f[0] == s) for s, n in STREAM_CAMERAS}
    print(f"[xbin] video frames {counts}; configs: {sorted(configs)}")

    cfg_dir.mkdir(parents=True, exist_ok=True)
    for name, content in configs.items():
        data = (sort_yaml_content(content)
                if Path(name).suffix.lower() in {".yaml", ".yml"} else content)
        (cfg_dir / name).write_bytes(data)
    return configs, frames


def main():
    args = parse_args()
    timer = StepTimer()

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    raw_dir = output_dir / "fisheye-images"
    undist_dir = output_dir / "undistorted-images"
    sparse_dir = output_dir / "lidar-sparse"
    for d in (output_dir / "info", sparse_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ---- 1. xbin: 配置 + 帧 ------------------------------------------------
    timer.start("read xbin")
    configs, frames = load_configs(args, output_dir)
    for key in ("camera.yaml", "extrinsic_camera_lidar.yaml"):
        if key not in configs:
            raise SystemExit(f"[error] {key} not found in xbin configs")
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
        print(f"[imu] T_il t={T_il[:3, 3].round(4)} "
              f"(|t|={np.linalg.norm(T_il[:3, 3]):.4f} m), mode={args.imu_extrinsic_mode}")
    timer.finish()

    # ---- 2. decode frames -> fisheye-images --------------------------------
    timer.start("decode frames")
    if args.skip_decode:
        print(f"[decode] skipped (--skip_decode), reusing {raw_dir}")
    else:
        ffmpeg = args.ffmpeg if Path(args.ffmpeg).exists() else shutil.which("ffmpeg")
        if not ffmpeg:
            raise SystemExit("[error] ffmpeg not found (pass --ffmpeg)")
        table = []
        for stream, cam_name in STREAM_CAMERAS:
            print(f"[decode] stream{stream} -> fisheye-images/{cam_name} ...")
            table += decode_camera_frames(
                frames, stream, ffmpeg, output_dir, raw_dir / cam_name,
                jpeg_quality=args.jpeg_quality, max_frames=args.max_frames)
        with open(output_dir / "frames_ts.csv", "w") as w:
            w.write("cam,frame_tag,ts_ns\n")
            for stream, tag, ts_ns in table:
                w.write(f"{stream},{tag},{ts_ns}\n")
        print(f"[decode] wrote {len(table)} jpgs")
    timer.finish()

    # ---- 3. calibration.json（相机 + imu 杆臂）-----------------------------
    timer.start("write calibration.json")
    calib = {"cameras": [], "imu": imu_entries}
    for cam_idx, cam_name in CONFIG_CAMERAS:
        cfg = cams_cfg[f"camera_{cam_idx}"]
        T_lc = build_T_lc(ext_cl, cfg["camera_pose"], cam_idx,
                          args.extrinsic_mode, args.cam1_chain)
        model = cfg.get("camera_model", "kb4")
        dist_keys = ("k1", "k2", "k3", "k4") if model == "kb4" \
            else ("k1", "k2", "p1", "p2", "k3")
        calib["cameras"].append({
            "name": cam_name,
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
    print(f"[calib] wrote calibration.json (extrinsic_mode={args.extrinsic_mode}, "
          f"cam1_chain={args.cam1_chain}, imu={args.imu_extrinsic_mode})")
    timer.finish()

    # ---- 4. undistort -> undistorted-images --------------------------------
    timer.start("undistort images")
    workers = args.max_workers if args.max_workers > 0 else \
        max(1, int((os.cpu_count() or 1) * _DEFAULT_WORKER_RATIO))
    interp_map = {"nearest": cv2.INTER_NEAREST, "linear": cv2.INTER_LINEAR,
                  "cubic": cv2.INTER_CUBIC, "lanczos4": cv2.INTER_LANCZOS4}
    print(f"[undistort] interp={args.undistort_interp}, workers={workers}")
    per_camera = {}      # cam_name -> (intrinsic, stamps, names)
    for cam_idx, cam_name in CONFIG_CAMERAS:
        cfg = cams_cfg[f"camera_{cam_idx}"]
        stamps, paths, names = list_frame_stamps(raw_dir / cam_name)
        if args.skip_undistort:
            out_stamps, _, out_names = list_frame_stamps(undist_dir / cam_name)
            intrinsic = {
                "fl_x": cfg["intrinsic"][0], "fl_y": cfg["intrinsic"][1],
                "cx": cfg["width"] / 2.0, "cy": cfg["height"] / 2.0,
                "width": cfg["width"], "height": cfg["height"],
            }
            print(f"[{cam_name}] undistort skipped, reusing {len(out_names)} images")
            stamps, names = out_stamps, out_names
        else:
            intrinsic, stamps, names = undistort_camera(
                cam_name, cfg, stamps, paths, names,
                undist_dir / cam_name, max_workers=workers, interp=interp_map[args.undistort_interp])
        per_camera[cam_name] = (intrinsic, stamps, names)
    timer.finish()

    # ---- 5. odom: poses.csv (s) -> odom-realtime.csv (ns) ------------------
    timer.start("load odom")
    poses_path = Path(args.poses) if args.poses else data_dir / "project_data" / "poses.csv"
    if not poses_path.is_absolute():
        poses_path = data_dir / poses_path
    if not poses_path.exists():
        raise SystemExit(f"[error] missing: {poses_path}")
    stamps_s, xyz_s, quat_s = load_odom(poses_path)
    odom_stamps, odom_xyz, odom_quat = stamps_s * 1e9, xyz_s, quat_s

    np.savetxt(str(output_dir / "odom-realtime.csv"),
               np.column_stack([odom_stamps, odom_xyz, odom_quat]),
               delimiter=",", fmt=["%.0f", "%.6f", "%.6f", "%.6f",
                                   "%.8f", "%.8f", "%.8f", "%.8f"])
    print(f"[odom] {len(odom_stamps)} poses, "
          f"freq={1e9/np.median(np.diff(odom_stamps)):.2f} Hz, "
          f"duration={(odom_stamps[-1]-odom_stamps[0])/1e9:.2f} s")
    if imu_entries:
        lever = np.einsum("nij,j->ni", Rot.from_quat(odom_quat).as_matrix(), T_il[:3, 3])
        print(f"[imu] world-frame lever arm mean={lever.mean(0).round(4)} "
              f"std={lever.std(0).round(4)} m (z={lever[:, 2].mean():+.4f} m)")
    timer.finish()

    # ---- 6. camera images: 位姿链 + 过滤超出 odom 范围的帧 -----------------
    timer.start("build camera poses")
    all_stamps = np.concatenate([per_camera[n][1] for _, n in CONFIG_CAMERAS])
    offset = compute_time_offset(all_stamps, odom_stamps, mode=args.align_mode)
    print(f"[align] image vs odom offset = {offset/1e9:.6f} s, mode={args.align_mode}")
    print(f"[align] image range {all_stamps.min()/1e9:.3f} -> {all_stamps.max()/1e9:.3f}")
    print(f"[align] odom  range {odom_stamps[0]/1e9:.3f} -> {odom_stamps[-1]/1e9:.3f}")
    if (all_stamps.max() - offset < odom_stamps[0]) or \
            (all_stamps.min() - offset > odom_stamps[-1]):
        raise SystemExit(
            "[error] 图像时间戳与 odom 完全不重叠，无法给任何帧定位姿。\n"
            f"        image {all_stamps.min()/1e9:.3f}..{all_stamps.max()/1e9:.3f}  vs  "
            f"odom {odom_stamps[0]/1e9:.3f}..{odom_stamps[-1]/1e9:.3f}\n"
            "        若只是 --max_frames 取了流首、而轨迹从稍后开始，请加大或去掉 "
            "--max_frames；时钟不一致时用 --align_mode mean")

    cameras_bin, images_bin, pose_frames = {}, {}, {}
    image_id, skipped = 1, 0
    for cam_idx, cam_name in CONFIG_CAMERAS:
        intrinsic, stamps, names = per_camera[cam_name]
        cam_id = COLMAP_CAMERA_IDS[cam_name]
        if args.colmap_camera_model == "PINHOLE":
            params = np.array([intrinsic["fl_x"], intrinsic["fl_y"],
                               intrinsic["cx"], intrinsic["cy"]], dtype=np.float64)
        else:
            params = np.array([intrinsic["fl_x"], intrinsic["fl_y"],
                               intrinsic["cx"], intrinsic["cy"],
                               0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        cameras_bin[cam_id] = Camera(id=cam_id, model=args.colmap_camera_model,
                                     width=intrinsic["width"],
                                     height=intrinsic["height"], params=params)

        cfg = cams_cfg[f"camera_{cam_idx}"]
        T_lc = build_T_lc(ext_cl, cfg["camera_pose"], cam_idx,
                          args.extrinsic_mode, args.cam1_chain) @ AXIS_FIX[args.axis_align]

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
                id=image_id, qvec=qvec, tvec=tvec, camera_id=cam_id,
                name=f"{cam_name}/{img_name}",
                xys=np.zeros((0, 2), dtype=np.float64),
                point3D_ids=np.zeros(0, dtype=np.int64))
            image_id += 1
        pose_frames[cam_name] = kept
        print(f"[{cam_name}] registered {len(kept)} images (camera {cam_id})")
    print(f"[images] total registered {len(images_bin)}, skipped {skipped} "
          f"(outside odom range)")
    if not images_bin:
        raise SystemExit(
            "[error] 没有任何图像进入模型。检查 --align_mode 或提高 --max_frames "
            "（--max_frames 取的是每个相机的流首若干帧，可能早于 odom 起点）")
    timer.finish()

    # ---- 7. point cloud -> lidar-sparse/points3D.ply -----------------------
    timer.start("process point cloud")
    las_path = Path(args.las_path) if args.las_path else data_dir / "map.las"
    if not las_path.is_absolute():
        las_path = data_dir / las_path
    las_dst = output_dir / "colorized-realtime.las"
    if las_path.exists() and not las_dst.exists():
        try:
            os.link(str(las_path), str(las_dst))
            print("[las] hardlinked point cloud")
        except OSError:
            shutil.copy2(str(las_path), str(las_dst))
            print("[las] copied point cloud")

    points3D = {}
    if args.skip_pointcloud:
        print("[point cloud] skipped (--skip_pointcloud)")
    else:
        if not las_dst.exists():
            raise SystemExit(f"[error] missing: {las_path}")
        pcd = process_point_cloud(
            las_dst, sparse_dir / "points3D.ply", voxel_size=args.voxel_size,
            random_ratio=args.random_ratio, target_num_points=args.num_points)
        points3D = build_points3D_dict(pcd)
    timer.finish()

    # ---- 8. write the COLMAP model ----------------------------------------
    timer.start("write COLMAP model")
    cameras_sorted = dict(sorted(cameras_bin.items()))
    if args.fmt in ("bin", "both"):
        write_model(cameras_sorted, images_bin, points3D, str(sparse_dir), ext=".bin")
    if args.fmt in ("txt", "both"):
        write_model(cameras_sorted, images_bin, points3D, str(sparse_dir), ext=".txt")
    print(f"[colmap] {len(cameras_sorted)} cameras, {len(images_bin)} images, "
          f"{len(points3D)} points -> {sparse_dir} (fmt={args.fmt})")
    timer.finish()

    # ---- 9. optional validation overlays ----------------------------------
    if args.validate:
        timer.start("validation overlays")

        def pose_at(t_query):
            R_wb, t_wb = interpolate_pose(t_query, odom_stamps, odom_xyz, odom_quat)
            return None if R_wb is None else _as_mat4(R_wb, t_wb)

        for mode in ("a", "b"):
            res = make_validation_overlays(
                las_dst, pose_at, pose_frames, cams_cfg, ext_cl, T_il, mode,
                args.cam1_chain, args.axis_align, output_dir, raw_dir,
                args.validate_frame)
            print(f"[validate] mode={mode}: {res}")
        print(f"[validate] see {output_dir / 'validation'} — pick the mode where the "
              f"points hug the surfaces, then rerun with --extrinsic_mode")
        timer.finish()

    # ---- 10. summary -------------------------------------------------------
    summary = dict(
        data_dir=str(data_dir), output_dir=str(output_dir),
        extrinsic_mode=args.extrinsic_mode, cam1_chain=args.cam1_chain,
        imu_extrinsic_mode=args.imu_extrinsic_mode,
        imu_lidar_transform=T_il.tolist() if imu_entries else None,
        axis_align=args.axis_align, align_mode=args.align_mode,
        colmap_camera_model=args.colmap_camera_model,
        cameras={n: COLMAP_CAMERA_IDS[n] for _, n in CONFIG_CAMERAS},
        frames={n: len(pose_frames.get(n, [])) for _, n in CONFIG_CAMERAS},
        poses=len(odom_stamps), images=len(images_bin), points=len(points3D),
        calib=cams_cfg, extrinsic_camera_lidar=ext_cl,
    )
    with open(output_dir / "run_summary.json", "w") as w:
        json.dump(summary, w, indent=2, default=str)

    timer.summary()
    print(f"\n[done] COLMAP model at: {sparse_dir}")
    print(f"       images:   {undist_dir}")
    print(f"       import in COLMAP GUI: --image_path \"{undist_dir}\" "
          f"--import_path \"{sparse_dir}\"")


if __name__ == "__main__":
    main()
