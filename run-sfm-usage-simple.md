# run-sfm.exe 使用文档

> `run-sfm.exe` 是一个基于 COLMAP 的 Structure-from-Motion（SfM）命令行程序，用于完成以下流程：
>
> 1. 读取输入图像
> 2. 初始化 COLMAP 数据库
> 3. 特征提取（算法类型可选）
> 4. 特征匹配 （算法类型可选）
> 5. 视图图校准
> 6. 增量、全局或分层式建图
> 7. 可选的位姿先验约束、匹配过滤、图像去畸变和结果整理

---

## 1. 输入

| 参数                      | 默认值       | 说明                                    |
| ------------------------- | ------------ | --------------------------------------- |
| `-s`, `--source_path` | `E:\debug` | 数据根目录，必须显式指定                |
| `--image_dir`           | `input`    | 图像目录，相对 `-s`；每子目录一台相机 |
| `--pose_prior`          | 空           | 先验 COLMAP 模型目录，见 1.3            |

- `E:\debug` 只是开发机上的路径，实际运行必须显式给 `-s`；
- 激光数据源的 `--image_dir` 要指定为 `undistorted-images`；
- 激光数据源必须给 `--pose_prior`（如 `lidar-sparse`），否则激光点云和图像位姿无法对齐。

`--image_dir` 会递归扫描所有子目录，**每个子目录当成一台相机**。

### 1.1 普通图像（手机 / 无人机）

```text
数据目录/                 <- -s
└── input/                <- --image_dir
    ├── image_0001.jpg
    └── ...
```

多相机数据按子目录分开放即可（`input/left/…`、`input/right/…`），布局会原样保留到输出。

### 1.2 激光数据（带先验内参 + 先验位姿）

```text
数据目录/                 <- -s
├── undistorted-images/   <- --image_dir
│   ├── left/  *.jpg
│   ├── right/ *.jpg
│   └── front/ *.jpg
├── lidar-sparse/         <- --pose_prior（COLMAP 模型目录：cameras/images/points3D）
└── calibration.json      # 可选：相机内参先验（left→camera 1，right→camera 2）
```

- 有 `calibration.json` 时，程序用其中的内参初始化数据库， 为内参提供先验初始值；
- 先验位姿由 `--pose_prior` 给出，见 1.3；
- 也可以用 `--prior_camera_file` 指定逐行 `CAMERA_ID, FOLD, MODEL, WIDTH, HEIGHT, PARAMS` 的内参文件，代替 `calibration.json`。

支持 `.jpg .jpeg .png .bmp .tiff .tif .webp`。

### 1.3 先验位姿 `--pose_prior`（可选）

指向一个 COLMAP 模型目录（至少要 `cameras.bin` + `images.bin`，可带 `points3D.bin`），激光流程里就是 `lidar-sparse`。相对路径按 `-s` 解析。

要求：`images.bin` 里的图像名必须能和 `--image_dir` 下的相对路径对上（`left/x.jpg` ↔ `<--image_dir>/left/x.jpg`，Windows 下大小写不敏感）；一个都对不上会直接报错退出。

---

## 2. 输出

`-o` 为空时 **输出目录 = `-s`**；相对路径按 `-s` 解析。

```text
输出目录/
├── distorted/
│   ├── database.db          # 特征点、匹配、两视图几何都在这里
│   └── sparse/0/            # mapper 的原始结果
├── images/                  # 去畸变后的图像（--undistort 默认 1，会生成）
│   ├── left/  right/  front/
├── sparse/0/                # ★ 最终模型（有先验时已对齐到先验坐标）
│   ├── cameras.bin  images.bin  points3D.bin
│   └── rigs.bin  frames.bin  points3D.ply（有先验点云时）
├── flexglue_descriptors/    # -ma FLEXGLUE 时的描述子缓存（可复用于重跑）
├── stereo/  run-colmap-*.sh # 去畸变时附带生成，做稠密重建才用
└── run-sfm-YYYY-MM-DD-HH-MM-SS.log
```

- **要给 3DGS / 其他下游用，取 `images/` + `sparse/0/` 这两个目录**（3DGS 需要 `<src>/images` 与 `<src>/sparse/0`）。
- `sparse/0` 是否与激光先验同坐标系，取决于是否给了 `--pose_prior`：对齐失败或未给先验时，程序把 `distorted/sparse` 原样搬到 `sparse/0`，模型仍是任意坐标系。
- 图像名称保留子目录（`left/xxx.jpg`），与 `images/` 下的实际路径一致。

---

## 3. 特征点类型 `--feature_type`

| 取值                            | 类型                          | 实测效率 |
| ------------------------------- | ----------------------------- | -------- |
| `LOMA_B128`（**默认**） | LOMA 检测子 + B128 稠密描述子 | 10 s     |
| `ALIKED_N16ROT`               | ALIKED 学习型特征，旋转鲁棒   | 7 s      |
| `SIFT`                        | COLMAP 经典 SIFT              | 7 s      |

> 实测环境：RTX 4090，240 张图，每张 2048 个特征点；SIFT 在 GPU 上提取的耗时基本不随点数增长。

---

## 4. 特征点数 `--max_feature_num`（`-mfn`）

每张图像提取的特征点数上限。

| 取值                       | 说明                                                                                                                          |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `2048`（**默认**） | 常规场景够用，速度与质量平衡                                                                                                  |
| `3840`                   | 弱纹理、重复纹理、大视差推荐；耗时和显存明显上升                                                                              |
| `8192`                   | **对 `SIFT` 是真值的特征点数；对其他特征会限制到3840，但使用FlexGlue匹配时会增大FlexGlue密集描述子使用的图像分辨率** |

---

## 5. 特征点匹配算法 `--match_alg`（`-ma`）

决定"两张图像之间用什么匹配器"。它必须和 `--feature_type` 配套，可用组合只有下面几种：

| `--feature_type` | 可用 `--match_alg`               | 推荐默认            |
| ------------------ | ---------------------------------- | ------------------- |
| `SIFT`           | 仅 `SIFT_BRUTEFORCE`             | `SIFT_BRUTEFORCE` |
| `ALIKED_N16ROT`  | `ALIKED_LIGHTGLUE`、`FLEXGLUE` | `FLEXGLUE`        |
| `LOMA_B128`      | `LOMA_B128`、`FLEXGLUE`        | `FLEXGLUE`        |

各匹配算法的特点：

| `--match_alg`                | 特点                                                       | 实测效率 |
| ------------------------------ | ---------------------------------------------------------- | -------- |
| `FLEXGLUE`（**默认**） | 匹配最稳；小场景、图像数量少也可接受                       | 60 s     |
| `LOMA_B128`                  | 匹配质量明显差于`FLEXGLUE`，但优于 `ALIKED_LIGHTGLUE` | 29 s    |
| `ALIKED_LIGHTGLUE`           | 匹配优于 `SIFT_BRUTEFORCE`                               | 17 s     |
| `SIFT_BRUTEFORCE`            | 暴力匹配，效率最高                                         | 7 s      |

> 实测环境：RTX 4090，240 张图，词袋树每张匹配 50 张，2048 个特征点。

> `-ma` 的默认值是 `FLEXGLUE`，它不支持 SIFT 特征：**用 `-ft SIFT` 时必须显式写 `-ma SIFT_BRUTEFORCE`**。

> 特征类型与匹配算法必须配套：`SIFT` 只能配 `SIFT_BRUTEFORCE`；`ALIKED_N16ROT`、`LOMA_B128` 都推荐配 `FLEXGLUE`。对应关系见第 5 节。
> 换特征类型后旧的 `distorted/` 不能复用，要用新输出目录。

---

## 6. 建图算法 `--mapper`

（命令行参数名是 `--mapper`，没有 `--mapper_alg`。）

| 取值                      | 说明                                  | 适用                                     |
| ------------------------- | ------------------------------------- | ---------------------------------------- |
| `acc`（**默认**） | 增量式建图，BA 用加速配置             | 手机图像输入时首选，速度/质量平衡        |
| `incremental`           | COLMAP 标准增量式，BA 更充分、更耗时  | 小规模、要最高精度或acc/global模式失败时 |
| `global`                | 全局式：旋转平均 + 全局定位 + 全局 BA | 大场景；有准确内参时                     |

选择建议：

1. 手机数据源用 `acc`， 激光数据源用 global；
2. 场景不大、要最高精度，或者acc、global模式失败时：`incremental`；
3. 图像多、`acc、incremental` 出现漂移或模型断裂，或图像准确内参已知时：`global`。

---

## 7. 日志输出控制

| 参数                    | 默认值    | 作用                                              |
| ----------------------- | --------- | ------------------------------------------------- |
| `--log_detail`        | `stage` | **run-sfm 自身**的控制台 + 日志文件详细程度 |
| `--log_level`         | `0`     | 透传给 COLMAP 子命令                              |
| `--record_parameters` | 关闭      | 把本次全部参数写进日志开头，便于复现              |

`--log_level` 只影响 COLMAP 子命令：`0`=INFO、`1`=WARNING、`2`=ERROR。

`--log_detail` 三档：

- `stage`：每个子步骤一行，例如 `Running: colmap feature_extractor` / `Done: colmap feature_extractor (123.4 s)`，加上全部 WARNING/ERROR。日常和产线用这一档，日志小、好读；
- `info`：再加上全部 INFO，包括 COLMAP 的逐行输出（排查失败原因时用）；
- `debug`：再加调试信息。

日志文件固定写在输出目录：`<输出目录>/run-sfm-YYYY-MM-DD-HH-MM-SS.log`，文件名带启动时刻，一次运行一个文件。结尾有分阶段耗时（特征提取、匹配、建图、去畸变、总耗时）和**注册图像数 / 输入图像数**，验收先看这一行。

注意：`--log_level` 只改 COLMAP 的啰嗦程度，不会让 `stage` 模式下出现更多 run-sfm 日志；两者互不影响。

---

## 8. 典型命令

按数据源分三类：8.1 手机图像、8.2 激光扫描仪、8.3 一般倾斜摄影。前两节按"默认 → 默认失败 → 再次失败"三步升级：前一步效果不行（注册图像明显偏少、模型断裂或漂移）再换下一步，**每一步都换新输出目录**（原因见第 9 节第 2 条）。

> `-mfn 8192` 对 `LOMA_B128` 不会真的提取 8192 个点（上限 3840），但会把 FlexGlue 稠密描述子的分辨率提到 512（见第 4 节），所以这一步确实增加了信息量，不只是数字变大。

### 8.1 手机图像

默认：`LOMA_B128`（2048 点）+ `FLEXGLUE` + `acc`。

```powershell
.\run-sfm.exe -s "E:\data\phone_scene" -o "E:\data\phone_scene\sfm-out" `
  -ft LOMA_B128 -ma FLEXGLUE -mfn 2048 --mapper acc
```

默认参数失败后：特征点加到 8192，仍用 `acc`。

```powershell
.\run-sfm.exe -s "E:\data\phone_scene" -o "E:\data\phone_scene\sfm-out-8192" `
  -ft LOMA_B128 -ma FLEXGLUE -mfn 8192 --mapper acc
```

再次失败后：8192 点 + `incremental`，BA 迭代更充分。

```powershell
.\run-sfm.exe -s "E:\data\phone_scene" -o "E:\data\phone_scene\sfm-out-8192-inc" `
  -ft LOMA_B128 -ma FLEXGLUE -mfn 8192 --mapper incremental
```

若还是失败，可以尝试(或许会成功)：`8192 点 + incremental`

```powershell
.\run-sfm.exe -s "E:\data\phone_scene" -o "E:\data\phone_scene\sfm-out-8192-inc" `
  -ft LOMA_B128 -ma FLEXGLUE -mfn 8192 --mapper global
```

**光照充分、拍摄距离适中、视角变化平缓、动态干扰少、拍摄质量好**：可以换更轻的匹配，图像特征 匹配比 `FLEXGLUE` 快接近一倍。

特征 `LOMA_B128`（2048 点）+ 匹配 `LOMA_B128` + `acc`：

```powershell
.\run-sfm.exe -s "E:\data\phone_scene" -o "E:\data\phone_scene\sfm-out-loma" `
  -ft LOMA_B128 -ma LOMA_B128 -mfn 2048 --mapper acc
```

特征 `ALIKED_N16ROT`（2048 点）+ 匹配 `ALIKED_LIGHTGLUE` + `acc`：

```powershell
.\run-sfm.exe -s "E:\data\phone_scene" -o "E:\data\phone_scene\sfm-out-aliked" `
  -ft ALIKED_N16ROT -ma ALIKED_LIGHTGLUE -mfn 2048 --mapper acc
```

### 8.2 激光扫描仪

激光数据必须带 `--image_dir "undistorted-images"` 和 `--pose_prior "lidar-sparse"`（先验内参 + 先验位姿）。

默认：`LOMA_B128`（2048 点）+ `FLEXGLUE` + `global`。

```powershell
.\run-sfm.exe `
  -s "E:\data\lidar_scene" `
  -o "E:\data\lidar_scene\3D-result" `
  --image_dir "undistorted-images" `
  --pose_prior "lidar-sparse" `
  -ft LOMA_B128 -ma FLEXGLUE -mfn 2048 `
  --mapper global
```

默认参数失败后：特征点加到 8192，仍用 `global`。

```powershell
.\run-sfm.exe `
  -s "E:\data\lidar_scene" `
  -o "E:\data\lidar_scene\3D-result-8192" `
  --image_dir "undistorted-images" `
  --pose_prior "lidar-sparse" `
  -ft LOMA_B128 -ma FLEXGLUE -mfn 8192 `
  --mapper global
```

再次失败后：8192 点 + `incremental`。

```powershell
.\run-sfm.exe `
  -s "E:\data\lidar_scene" `
  -o "E:\data\lidar_scene\3D-result-8192-inc" `
  --image_dir "undistorted-images" `
  --pose_prior "lidar-sparse" `
  -ft LOMA_B128 -ma FLEXGLUE -mfn 8192 `
  --mapper incremental
```

**光照充分、拍摄距离适中、视角变化平缓、动态干扰少、拍摄质量好**：可以换更轻的匹配，图像匹配步骤比 `FLEXGLUE` 快接近一倍。

特征 `LOMA_B128`（2048 点）+ 匹配 `LOMA_B128` + `global`：

```powershell
.\run-sfm.exe `
  -s "E:\data\lidar_scene" `
  -o "E:\data\lidar_scene\3D-result-loma" `
  --image_dir "undistorted-images" `
  --pose_prior "lidar-sparse" `
  -ft LOMA_B128 -ma LOMA_B128 -mfn 2048 `
  --mapper global
```

特征 `ALIKED_N16ROT`（2048 点）+ 匹配 `ALIKED_LIGHTGLUE` + global：

```powershell
.\run-sfm.exe `
  -s "E:\data\lidar_scene" `
  -o "E:\data\lidar_scene\3D-result-aliked" `
  --image_dir "undistorted-images" `
  --pose_prior "lidar-sparse" `
  -ft ALIKED_N16ROT -ma ALIKED_LIGHTGLUE -mfn 2048 `
  --mapper global
```

### 8.3 一般倾斜摄影数据

无人机倾斜/正射采集的影像：`SIFT`（2048 点）+ `SIFT_BRUTEFORCE` + `global`。倾斜影像数量多、纹理丰富，GPU 提取 SIFT 的耗时基本不随点数增长，配 `global` 更适合大规模建图。

```powershell
.\run-sfm.exe -s "E:\data\uav_scene" -o "E:\data\uav_scene\sfm-out" `
  -ft SIFT -ma SIFT_BRUTEFORCE -mfn 2048 --mapper global
```

---

## 9. 注意事项

1. **`-o` 默认等于 `-s`**：此时结果直接写进数据目录；若再叠加 `--clean`，会把数据源目录本身清空（包括图像）。产线务必显式给 `-o`，并与原始数据分开。
2. **重跑请换新输出目录**，或确认旧 `distorted/`、`images/`、`sparse/` 与新参数匹配；不同特征类型/参数的结果混在一个目录里会得到无法解释的模型。
3. 相对路径参数（`--image_dir`、`--pose_prior`、`--prior_camera_file`、`-o`）都相对 `-s` 解析，不是相对当前工作目录。
4. **特征与匹配算法成对修改**：`SIFT` 只配 `SIFT_BRUTEFORCE`；`ALIKED_N16ROT`、`LOMA_B128` 推荐配 `FLEXGLUE`。只改 `-ft` 不改 `-ma`，组合不匹配就会失败。
