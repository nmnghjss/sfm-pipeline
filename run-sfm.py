import os
import sys
import logging
from argparse import ArgumentParser
import shutil
import time
from datetime import datetime
from sfm.mapper_cmd import (
    get_ba_cmd,
    get_incremental_mapper_cmd,
    get_hierarchical_mapper_cmd,
    get_global_mapper_cmd,
    get_points_triangulate_cmd,
    get_pose_prior_global_mapper_cmd,
    get_pos_prior_mapper_cmd,
    get_reconstruction_refine_cmd,
    get_model_align_cmd
)
from utils.record_param import record_args
from utils.utils import (
    delete_directory,
    run_subprocess,
    check_operating_system,
    count_images_in_dir_recursive,
    get_largest_subfolder,
    get_subfolders_names,
    get_subfolders,
    clear_folder,
    move_files,
    gpu_architecture,
    log_stage,
    LOG_DETAIL_LEVELS,
)
from sfm.database import (
    ReadColmapDatabase,
    filter_matches_by_inliers,
    read_all_keypoints,
    get_matched_image_pairs,
    sample_calibration_image_list,
    ensure_rigs_and_frames,
)
from utils.visualization import visualize_image_pairs, draw_keypoints_on_image
from utils.image_utils import (
    create_image_masks,
    create_mask_for_image,
    update_cameras_for_center_crop,
)
from lidar_tools.calibration_utils import build_prior_cameras_from_calibration

from sfm.match_utils import compute_matched_image_pairs_by_pose_prior
from sfm.prior_utils import filter_and_reindex_prior_data
from sfm.database import initialize_colmap_database, initialize_colmap_database_from_prior_camera_file
from sfm.feature_extractor_cmd import get_feature_extractor_cmd
from sfm.single_view_calibrate_cmd import get_single_view_calibrate_cmd
from sfm.match_cmd import (
    get_exhaustive_matcher_cmd,
    get_sequential_matcher_cmd,
    get_spatial_matcher_cmd,
    get_matches_importer_cmd,
    get_sequential_match_list,
    get_vocab_tree_matcher_cmd,
    get_vocab_tree_retriever_cmd
)
from sfm.read_write_model import (
    read_images_binary,
    read_model,
)
from script.convert_colmap_to_json import convert_colmap_to_prior_json
from script.crop_images import crop_images_inplace

# ======================================================================
ALL_FEATURES = [
    "SIFT",
    "ALIKED_N16ROT",
    "ALIKED_N32",
    "LOMA_B",
    "LOMA_B128",
]

ENABLED_FEATURES = [
    "SIFT",
    "ALIKED_N16ROT",
    "LOMA_B128",
]

ALL_MATCHERS = [
    "FLEXGLUE",
    "SIFT_BRUTEFORCE",
    "ALIKED_BRUTEFORCE",
    "LOMA_BRUTEFORCE",
    "SIFT_LIGHTGLUE",
    "ALIKED_LIGHTGLUE",
    "LOMA_B",
    "LOMA_B128",
    "LOMA_R",
    "LOMA_L",
    "LOMA_G",
]

ENABLED_MATCHERS = [
    "FLEXGLUE",
    "SIFT_BRUTEFORCE",
    "ALIKED_LIGHTGLUE",
    "LOMA_B128",
]

ALIKED_ENGINE_SUPPORTED_ARCHITECTURES = ["sm_75", "sm_86", "sm_89"]
LIGHTGLUE_ENGINE_SUPPORTED_ARCHITECTURES = ["sm_75", "sm_86", "sm_89", "sm_120"]
LOMA_EXTRACTOR_ENGINE_SUPPORTED_ARCHITECTURES = ["sm_75", "sm_86", "sm_89", "sm_120"]
LOMA_MATCHER_ENGINE_SUPPORTED_ARCHITECTURES = ["sm_86", "sm_89", "sm_120"]
FLEXGLUE_ENGINE_SUPPORTED_ARCHITECTURES = ["sm_75", "sm_86", "sm_89", "sm_120"]

#  ========================== Argument parser ==========================
parser = ArgumentParser("Colmap converter")
parser.add_argument("--no_gpu", action='store_true')
parser.add_argument("--ba_local_backend", default="CERES", type=str, choices=["CERES", "CASPAR"], help="Local BA backend (e.g., Ceres, g2o)")
parser.add_argument("--ba_global_backend", default="CERES", type=str, choices=["CERES", "CASPAR"], help="Global BA backend (e.g., Ceres, g2o)")
parser.add_argument("--source_path", "-s", default="E:\\debug", type=str)
parser.add_argument("--image_dir", "-id", default="input", type=str, help="Path to the directory containing images")
parser.add_argument("--dense_feature_cache_dir", "-dfcd", default="flexglue_dense_features", type=str, help="Path to the directory for caching FlexGlue dense features")
parser.add_argument("--pos_file", "-pf", default="", type=str, help="Path to gps or cartesian pose file (if available)")
parser.add_argument("--output_path", "-o", default="", type=str)
parser.add_argument("--camera", default="OPENCV", type=str)
parser.add_argument("--default_focal_length_factor", default=1.0, type=float, help="Default focal length as a factor of image size (if not specified in EXIF)")
parser.add_argument("--camera_params", default="", type=str, help="Camera parameters for COLMAP")
parser.add_argument("--prior_camera_file", "-pcf", default="", type=str, help="Path to prior camera intrinsics file (one camera per line: CAMERA_ID, FOLD, MODEL, WIDTH, HEIGHT, PARAMS). When provided, the database is initialized from this file.")
parser.add_argument("--refine_focal_length", type=int, default=1, help="Whether to refine focal length during bundle adjustment")
parser.add_argument("--refine_principal_point", type=int, default=1, help="Whether to refine principal point during bundle adjustment")
parser.add_argument("--refine_extra_params", type=int, default=1, help="Whether to refine extra camera parameters during bundle adjustment")
parser.add_argument("--colmap_executable", default="", type=str)
parser.add_argument("--init_camera", action="store_true")
parser.add_argument("--single_camera", "-sc",default="0", type=str)
parser.add_argument("--single_fold", "-sf", default="1", type=str)
parser.add_argument("--single_image", "-si",default="0", type=str)
parser.add_argument("--feature_type", "-ft", type=str, default="LOMA_B128", choices=ENABLED_FEATURES, help="Feature type for COLMAP feature extraction (e.g., SIFT, ALIKED_N16ROT, ALIKED_N32)")
parser.add_argument("--max_image_size", type=int, default=-1, help="maximum image size used to extract feature")
parser.add_argument("--match_strategy", "-ms", type=str, default="vocab_tree", choices=["exhaustive", "sequential", "vocab_tree", "spatial", "by_pose_prior", "threshold", "sequential_custom", "custom"], help="Matching strategy to use")
parser.add_argument("--match_alg", "-ma", type=str, default="FLEXGLUE", choices=ENABLED_MATCHERS, help="Matching type for COLMAP (e.g., ALIKED_LIGHTGLUE, ALIKED_N32)")
parser.add_argument("--vocab_feature_num", type=int, default=0, help="vocab tree retrial feature num")
parser.add_argument("--mapper", default="acc", type=str, choices=["incremental", "acc", "global", "hierarchical", "hierarchical_acc", "pos_prior", "pose_prior_global", "pose_prior_incremental"], help="Algorithm for matching and mapping: colmap / acc / global / hierarchical / hierarchical_acc / pose_prior")
parser.add_argument("--max_feature_num", "-mfn", default=2048, type=int, choices=[2048, 3840, 8192], help="Maximum number of features to extract per image")
parser.add_argument("--anms_selected_num", "-asn", default=-1, type=int, help="Maximum number of features to retain per image after final selection")
parser.add_argument("--cell_num", "-cn", default=-1, type=int, help="Number of cells for ANMS feature selection")
parser.add_argument("--per_cell_num", "-pcn", default=-1, type=int, help="Number of features to retain per cell for ANMS feature selection")
parser.add_argument("--sift_peak_threshold", "-spt", default=0.01, type=float, help="SIFT peak threshold for feature extraction")
parser.add_argument("--sift_first_octave", "-sfo", default=0, type=int, help="SIFT first octave for feature extraction")
parser.add_argument("--sift_match_max_distance", "-smmd", default=0.6, type=float, help="SIFT match max distance for feature matching")
parser.add_argument("--sift_match_max_ratio", "-smmr", default=0.6, type=float, help="SIFT match max ratio for feature matching")
parser.add_argument("--aliked_lightglue_min_score", type=float, default=0.5, help="Minimum score threshold for ALIKED_LIGHTGLUE feature matching")
parser.add_argument("--loma_extractor_min_score", type=float, default=0.0, help="Minimum score threshold for LOMA feature extraction")
parser.add_argument("--loma_extractor_use_bf16", type=int, default=0, help="Whether to use BF16 for LOMA feature extraction")
parser.add_argument("--loma_extractor_use_fast_resize", type=int, default=0, help="Whether to use fast resize for LOMA feature extraction")
parser.add_argument("--loma_match_min_score", type=float, default=0.8, help="Minimum score threshold for LOMA feature matching")
parser.add_argument("--loma_match_use_bf16", type=int, default=0, help="Whether to use BF16 for LOMA feature matching")
parser.add_argument("--flexglue_filter_threshold", type=float, default=0.5, help="FlexGlue matching filter threshold")
parser.add_argument("--flexglue_max_distance_px", type=float, default=3.0, help="FlexGlue maximum match distance in pixels")
parser.add_argument("--flexglue_min_covisibility", type=float, default=0.5, help="FlexGlue minimum covisibility for track expansion")
parser.add_argument("--flexglue_early_stop_decay", type=float, default=0.5, help="FlexGlue early stop decay factor")
parser.add_argument("--flexglue_feature_cache_size", type=int, default=256, help="FlexGlue feature cache size")
parser.add_argument("--flexglue_descriptor_input_size", type=int, default=384, choices=[256, 384, 512], help="Input size for FlexGlue descriptors")
parser.add_argument("--flexglue_descriptor_model_path", type=str, default="", help="FlexGlue descriptor model path (url;filename;sha256)")
parser.add_argument("--flexglue_descriptor_dir_path", type=str, default="flexglue_descriptors", help="Directory to save pre-computed flexglue descriptors")
parser.add_argument("--flexglue_matcher_model_path", type=str, default="", help="FlexGlue matcher model path (url;filename;sha256)")
parser.add_argument("--flexglue_matcher_model_path_fp16", type=str, default="", help="FlexGlue fp16 matcher model path (url;filename;sha256)")
parser.add_argument("--flexglue_use_fp16", type=int, default=1, help="Whether FlexGlue runs matching with the fp16 matcher model")
parser.add_argument("--flexglue_num_workers_per_gpu", type=int, default=4, help="Number of FlexGlue workers per GPU")
parser.add_argument("--flexglue_num_inferences_per_gpu", type=int, default=2, help="Number of concurrent FlexGlue inferences per GPU")
parser.add_argument("--min_num_inliers", type=int, default=15, help="Minimum number of inliers for a valid match")
parser.add_argument("--min_inlier_ratio", type=float, default=0.1, help="Minimum inlier ratio for a valid match")
parser.add_argument("--sequential_overlap", "-so", type=int, default=15, help="Number of neighboring images to match on each side for sequential matching")
parser.add_argument("--sequential_quadratic_overlap", type=int, default=0, help="Whether to use quadratic overlap for COLMAP built-in sequential matching")
parser.add_argument("--sequential_expand_rig_images", type=int, default=1, help="Whether to expand rig images for COLMAP built-in sequential matching")
parser.add_argument("--sequential_loop_detection", type=int, default=1, help="Whether to enable loop detection for COLMAP built-in sequential matching")
parser.add_argument("--sequential_loop_detection_period", type=int, default=10, help="Loop detection period for COLMAP built-in sequential matching")
parser.add_argument("--sequential_loop_detection_num_images", type=int, default=50, help="Number of loop detection images for COLMAP built-in sequential matching")
parser.add_argument("--sequential_loop_detection_num_nearest_neighbors", type=int, default=1, help="Number of nearest neighbors per loop detection image")
parser.add_argument("--sequential_loop_detection_num_checks", type=int, default=64, help="Number of loop detection checks")
parser.add_argument("--sequential_loop_detection_num_images_after_verification", type=int, default=0, help="Number of loop detection images after verification")
parser.add_argument("--sequential_loop_detection_max_num_features", type=int, default=-1, help="Max number of features for loop detection (-1 = all)")
parser.add_argument("--two_view_geometry_max_error", "-tvgme", type=float, default=3.0, help="two viw geometry max error")
parser.add_argument("--filt_match", type=int, default=0, help="Whether to filter matches by inliers before mapping")
parser.add_argument("--filter_inlier_ratio_threshold", type=float, default=0.2, help="Inlier ratio threshold for filtering matches before mapping")
parser.add_argument("--filter_inlier_num_threshold", type=int, default=15, help="Inlier number threshold for filtering matches before mapping")
parser.add_argument("--ra_max_rotation_error_deg", type=float, default=10.0, help="Maximum rotation error in degrees for rotation averaging")
parser.add_argument("--ra_max_rotation_error_final_deg", type=float, default=10.0, help="Maximum rotation error in degrees for final rotation averaging")
parser.add_argument("--ba_num_iterations", type=int, default=3, help="Number of iterations for bundle adjustment")
parser.add_argument("--gp_max_num_iterations", type=int, default=200, help="Maximum number of iterations for global positioning")
parser.add_argument("--ba_ceres_max_num_iterations", type=int, default=200, help="Maximum number of iterations for Ceres bundle adjustment")
parser.add_argument("--max_normalized_reproj_error", type=float, default=0.01, help="Maximum normalized reprojection error")
parser.add_argument("--global_mapper_min_tri_angle_deg", type=float, default=1.0, help="Minimum triangulation angle in degrees for global mapper")
parser.add_argument("--track_min_num_views_per_track", type=int, default=3, help="Minimum number of views per track")
parser.add_argument("--final_min_num_points3D", type=int, default=5, help="Final minimum number of 3D points")
parser.add_argument("--final_min_num_covisible_images", type=int, default=3, help="Final minimum number of covisible images")
parser.add_argument("--log_level", default="0", type=int, help="Set the logging level")
parser.add_argument("--log_detail", default="stage", type=str, choices=["stage", "info", "debug"], help="Detail of run-sfm's own console/file log: 'stage' (default) only logs key pipeline milestones and warnings/errors, 'info' logs everything including COLMAP output, 'debug' logs everything plus debug messages")
parser.add_argument("--record_parameters", default=False, action="store_true", help="Whether to record the parameters to a log file")
parser.add_argument("--visualize_matches", "-vis", action="store_true", help="Whether to visualize matches")
parser.add_argument("--visualize_keypoints", "-viskpts", action="store_true", help="Whether to visualize all keypoints on each image")
parser.add_argument("--clean", action="store_true", help="Whether to clean the output directory")
parser.add_argument("--external_feature", "-ef", action="store_true", help="Whether to use external feature extraction instead of COLMAP's built-in methods")
parser.add_argument("--external_match", "-em", action="store_true", help="Whether to use external feature matcher instead of COLMAP's built-in methods")
parser.add_argument("--single_view_calibrate", action="store_true", help="Calibrate camera intrinsics with COLMAP single_view_calibrator after feature extraction")
parser.add_argument("--farest_image_distance", "-fid", type=float, default=400.0, help="Maximum distance between images for spatial matching")
parser.add_argument("--max_matches_per_image", "-mpi", type=int, default=50,
                    help="Max number of similar images to match per image (for nearest_k/quick strategies)")
parser.add_argument("--min_matches_per_image", "-mni", type=int, default=0,
                    help="Minimum number of similar images to match per image (for nearest_k/quick strategies)")
parser.add_argument("--similarity_threshold", "-st", type=float, default=0.7,
                    help="Similarity threshold for threshold-based matching strategy (0~1)")
parser.add_argument("--pose_prior", type=str, default="", help="Path to prior pose file (if available)")
parser.add_argument("--ref_is_gps", type=int, default=1, choices=[0, 1], help="Type of prior pose file (cartesian or gps)")
parser.add_argument("--voxel_size", type=float, default=None, help="Voxel size for prior pose-based image pair generation")
parser.add_argument("--max_angle", type=float, default=120, help="Maximum angle (in degrees) between camera views for prior pose-based image pair generation")
parser.add_argument("--min_overlap", type=float, default=0.2, help="Minimum frustum overlap for prior pose-based image pair generation")
parser.add_argument("--refine_num", type=int, default=1, help="refine reconstruction iterations num")
parser.add_argument("--undistort", type=int, default=1, help="Whether to undistort images after reconstruction")
parser.add_argument("--unify_output_images", action="store_true")
parser.add_argument("--monitor_memory", action="store_true", help="Monitor and report peak CPU RAM and GPU VRAM usage of COLMAP processes")
parser.add_argument("--cropped_width", type=int, default=-1, help="the cropped image width")
parser.add_argument("--cropped_height", type=int, default=-1, help="the cropped image height")
parser.add_argument("--create_mask", action="store_true", help="Create binary image masks before feature extraction")
parser.add_argument("--corner_width", type=float, default=0.0, help="Width ratio of each corner mask region, in [0, 1]")
parser.add_argument("--corner_height", type=float, default=0.0, help="Height ratio of each corner mask region, in [0, 1]")
parser.add_argument("--center_width", type=float, default=0.0, help="Width ratio of the center mask region, in [0, 1]")
parser.add_argument("--center_height", type=float, default=0.0, help="Height ratio of the center mask region, in [0, 1]")
args = parser.parse_args()


# ============================== output path ============================
if args.output_path == "":
    output_path = args.source_path
else:
    output_path = args.output_path
    if not os.path.isabs(output_path):
        output_path = os.path.join(args.source_path, output_path)
os.makedirs(output_path, exist_ok=True)


# ========================== Helper functions =========================
def resource_path() -> str:
    """Get absolute path for packaged or development scripts."""
    try:
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return base_path


# ============================ Logging setup ===============================
log_level = args.log_level  # forwarded to COLMAP only; Python handlers use --log_detail
handler_level = LOG_DETAIL_LEVELS[args.log_detail]
log_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

logger = logging.getLogger()
logger.setLevel(handler_level)

# Console handler
ch = logging.StreamHandler(sys.stdout)
ch.setLevel(handler_level)
ch.setFormatter(log_formatter)
logger.addHandler(ch)

# File handler
log_dir = output_path
os.makedirs(log_dir, exist_ok=True)
now_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
log_file = os.path.join(log_dir, f"run-sfm-{now_str}.log")
fh = logging.FileHandler(log_file, encoding="utf-8")
fh.setLevel(handler_level)
fh.setFormatter(log_formatter)
logger.addHandler(fh)

# =========================== Record parameters to log file ==========================
if args.record_parameters:
    record_args(logger, args)

# ============================ Timeing variables ===============================
start_time = time.time()
pre_match_time = 0
feature_extraction_time = 0
feature_matching_time = 0
view_graph_calibrate_time = 0
triangulate_time = 0
ba_time = 0
refine_time = 0
mapper_time = 0

# ===================== Memory monitoring accumulator ============================
peak_memory: dict = {}  # populated by run_subprocess when --monitor_memory is set

# =====================key parameter =====================================================
min_num_inliers = args.min_num_inliers
min_inlier_ratio = args.min_inlier_ratio

feature_match_type = args.match_alg
max_feature_num_for_match = args.max_feature_num
if args.feature_type != "SIFT":
    args.track_min_num_views_per_track = 3
    if args.max_feature_num > 3840:
        args.max_feature_num = 3840
        args.flexglue_descriptor_input_size = 512
else:
    max_feature_num_for_match *= 4

if args.match_strategy == "threshold":
    args.min_matches_per_image = 10
    # args.max_matches_per_image = 50

args.flexglue_max_distance_px = 3.0 * args.flexglue_descriptor_input_size / 512
# ===================== Paths and executables ============================================
os_type = check_operating_system()
gpu_arch = gpu_architecture()
current_path = resource_path()
print(f"Detected operating system: {os_type}")
if os_type == 'Windows':
    # colmap_path = os.path.join(current_path, "colmap-x64-windows-cuda-4.0.4/bin/colmap.exe")
    # colmap_path = os.path.join(current_path, "Release-colmap-ch/colmap.exe")
    colmap_path = "D:\\Codes\\Study\\colmap\\build\\src\\colmap\\exe\\Release\\colmap.exe"
    # colmap_path = "D:\\Programs\\colmap-x64-windows-cuda-4.2.1\\bin\\colmap.exe"
    # colmap_path = "D:\\Programs\\Release-colmap-dev-4.3.0-wl-20261120\\colmap.exe"
    # colmap_path = os.path.join(current_path, "Release-main_261119/colmap.exe")
    # colmap_path = os.path.join(current_path, "Release-colmap-dev-4.3.0-wl-20261016/colmap.exe")
    # colmap_path = os.path.join(current_path, "Release-colmap-dev-4.3.0-wl-20261201/colmap.exe")
    
else:
    colmap_path = "colmap"

colmap_command = args.colmap_executable if args.colmap_executable else colmap_path

anycalib_gen_path = os.path.join(current_path, "models/anycalib_gen_v1.0.0_322x322.onnx")
bruteforce_match_path = os.path.join(current_path, "models/bruteforce-matcher.onnx")

aliked_n16rot_path = os.path.join(current_path, "models/Aliked/aliked-n16rot.onnx")
aliked_n32_path = os.path.join(current_path, "models/Aliked/aliked-n32.onnx")
aliked_n32_tensorrt_engine_path = ""

if gpu_arch in ALIKED_ENGINE_SUPPORTED_ARCHITECTURES:
    aliked_n16rot_tensorrt_engine_path = os.path.join(current_path, f"models/Aliked/{gpu_arch}/aliked-n16rot_k{args.max_feature_num}_fp32.engine")
    # aliked_n16rot_tensorrt_engine_path = os.path.join(current_path, "checkpoints/Aliked/aliked-n16rot_k2048_fp32.engine")
else:
    aliked_n16rot_tensorrt_engine_path = ""

sift_lightglue_match_path = os.path.join(current_path, "models/LightGlue/sift-lightglue.onnx")
aliked_lightglue_match_path = os.path.join(current_path, "models/LightGlue/aliked-lightglue.onnx")
if gpu_arch in LIGHTGLUE_ENGINE_SUPPORTED_ARCHITECTURES:
    aliked_lightglue_tensorrt_engine_path = os.path.join(current_path, f"models/LightGlue/{gpu_arch}/aliked_lightglue_k{args.max_feature_num}_fp16.engine")
else:
    aliked_lightglue_tensorrt_engine_path = ""

loma_detector_model_path = os.path.join(current_path, "models/Loma/loma_detector.onnx")
loma_descriptor_model_path = os.path.join(current_path, "models/Loma/loma_descriptor_dedode_g.onnx")
loma_descriptor_model_path_bf16 = os.path.join(current_path, "models/Loma/loma_descriptor_dedode_g_bf16.onnx")
loma_descriptor_b128_model_path = os.path.join(current_path, "models/Loma/loma_descriptor_dedode_b.onnx")
if gpu_arch in LOMA_EXTRACTOR_ENGINE_SUPPORTED_ARCHITECTURES:
    loma_detector_engine_path = os.path.join(current_path, f"models/Loma/{gpu_arch}/loma_detector_k{args.max_feature_num}_fp32.engine")
    loma_descriptor_b128_engine_path = os.path.join(current_path, f"models/Loma/{gpu_arch}/loma_descriptor_b_fp16.engine")
else:
    loma_detector_engine_path = ""
    loma_descriptor_b128_engine_path = ""
loma_descriptor_engine_path = ""

loma_match_b_model_path = os.path.join(current_path, "models/Loma/loma_matcher_B.onnx")
loma_match_b_model_path_bf16 = os.path.join(current_path, "models/Loma/loma_matcher_B_bf16.onnx")
loma_match_b128_model_path = os.path.join(current_path, "models/Loma/loma_matcher_B128.onnx")
loma_match_b128_model_path_bf16 = os.path.join(current_path, "models/Loma/loma_matcher_B128_bf16.onnx")
loma_match_r_model_path = os.path.join(current_path, "models/Loma/loma_matcher_R.onnx")
loma_match_r_model_path_bf16 = os.path.join(current_path, "models/Loma/loma_matcher_R_bf16.onnx")
loma_match_l_model_path = os.path.join(current_path, "models/Loma/loma_matcher_L.onnx")
loma_match_l_model_path_bf16 = os.path.join(current_path, "models/Loma/loma_matcher_L_bf16.onnx")
loma_match_g_model_path = os.path.join(current_path, "models/Loma/loma_matcher_G.onnx")
loma_match_g_model_path_bf16 = os.path.join(current_path, "models/Loma/loma_matcher_G_bf16.onnx")

loma_match_b_engine_path = ""
loma_match_b128_engine_path = ""
loma_match_r_engine_path = ""
loma_match_l_engine_path = ""
loma_match_g_engine_path = ""
if gpu_arch in LOMA_MATCHER_ENGINE_SUPPORTED_ARCHITECTURES:
    loma_match_b128_engine_path = os.path.join(current_path, f"models/Loma/{gpu_arch}/loma_matcher_B128_fp16.engine")

loma_match_brute_force_min_cossim = 0.85
loma_match_brute_force_max_ratio = 1
loma_match_brute_force_cross_check = 1
loma_match_brute_force_model_path = bruteforce_match_path

flexglue_matcher_early_stop_model_path = os.path.join(current_path, f"models/FlexGlue/{args.flexglue_descriptor_input_size}x{args.flexglue_descriptor_input_size}/flexglue_matcher_early_stop.onnx")
flexglue_matcher_early_stop_model_path_fp16 = os.path.join(current_path, f"models/FlexGlue/{args.flexglue_descriptor_input_size}x{args.flexglue_descriptor_input_size}/flexglue_matcher_early_stop_fp16.onnx")
flexglue_descriptor_model_path = os.path.join(current_path, f"models/FlexGlue/{args.flexglue_descriptor_input_size}x{args.flexglue_descriptor_input_size}/flexglue_descriptor.onnx")
flexglue_matcher_model_path = flexglue_matcher_early_stop_model_path_fp16
flexglue_matcher_model_path_fp16 = flexglue_matcher_early_stop_model_path_fp16

if gpu_arch in FLEXGLUE_ENGINE_SUPPORTED_ARCHITECTURES:
    flexglue_matcher_engine_path = os.path.join(current_path, f"models/FlexGlue/{args.flexglue_descriptor_input_size}x{args.flexglue_descriptor_input_size}/{gpu_arch}/flexglue_matcher_plain_fp16.engine")
    flexglue_descriptor_engine_path = os.path.join(current_path, f"models/FlexGlue/{args.flexglue_descriptor_input_size}x{args.flexglue_descriptor_input_size}/{gpu_arch}/flexglue_descriptor_fp16.engine")
    # flexglue_matcher_engine_path = os.path.join(current_path, f"checkpoints/FlexGlue/{args.flexglue_descriptor_input_size}x{args.flexglue_descriptor_input_size}/engines/flexglue_matcher_plain_k{args.max_feature_num}_fp16.engine")
else:
    flexglue_matcher_engine_path = ""
    flexglue_descriptor_engine_path = ""

vocab_sift_path = os.path.join(current_path, "models/vocab_tree_faiss_flickr100K_words256K.bin")
vocab_aliked_n16rot_path = os.path.join(current_path, "models/vocab_tree_faiss_flickr100K_words64K_aliked_n16rot.bin")
vocab_aliked_n32_path = os.path.join(current_path, "models/vocab_tree_faiss_flickr100K_words64K_aliked_n32.bin")
vocab_loma_b_path = os.path.join(current_path, "models/vocab_tree_loma_b_flickr100k.bin")
vocab_loma_b128_path = os.path.join(current_path, "models/vocab_tree_loma_b128_flickr100k.bin")

if args.feature_type == "SIFT":
    vocab_path = vocab_sift_path
elif args.feature_type == "ALIKED_N16ROT":
    vocab_path = vocab_aliked_n16rot_path
elif args.feature_type == "ALIKED_N32":
    vocab_path = vocab_aliked_n32_path
elif args.feature_type == "LOMA_B":
    vocab_path = vocab_loma_b_path
elif args.feature_type == "LOMA_B128":
    vocab_path = vocab_loma_b128_path
else:
    vocab_path = ""

# ========================== clean output directory ==========================
if args.clean:
    log_stage(logger, f"Cleaning output directory: {output_path}")
    try:
        clear_folder(output_path)
    except Exception as e:
        logger.warning(f"Failed to clean output directory: {e}")   

# ========================== Start of the pipeline ============================
log_stage(logger, "=== Starting Structure-from-Motion Pipeline ===")
logger.info(f"Source path: {args.source_path}")
logger.info(f"Output path: {output_path}")
distorted_sparse_path = os.path.join(output_path, "distorted/sparse")
os.makedirs(distorted_sparse_path, exist_ok=True)

database_path = os.path.join(output_path, "distorted/database.db")
images_dir = os.path.join(args.source_path, args.image_dir)
matched_images_pairs_path = os.path.join(distorted_sparse_path, "image_pairs.txt")

input_img_num, images_full_path = count_images_in_dir_recursive(images_dir)
log_stage(logger, f"input images num: {input_img_num}")
image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
images_full_path = sorted(images_full_path)
images_list_path_file = ""
log_stage(logger, f"Found {len(images_full_path)} images")

if args.match_alg == "FLEXGLUE":
    flexglue_descriptor_dir_path = os.path.join(output_path, args.flexglue_descriptor_dir_path)
    os.makedirs(flexglue_descriptor_dir_path, exist_ok=True)
else:
    flexglue_descriptor_dir_path = ""

## ============= Set max matched image pairs per image for matching ===========
args.max_matches_per_image = min(args.max_matches_per_image, max(20, input_img_num // 5))
logger.info(f"Setting max_matches_per_image to {args.max_matches_per_image}")

# ======================== GPU setup ==========================================
use_gpu = 0 if args.no_gpu else 1

# ============================ find matched pairs using slam pose (optional) ==========
prior_cameras = None
prior_images = None
if args.pose_prior is not None and len(args.pose_prior) > 0:
    if not os.path.isabs(args.pose_prior):
        args.pose_prior = os.path.join(args.source_path, args.pose_prior)

    args.pos_file = os.path.join(args.source_path, "pose.json")
    convert_colmap_to_prior_json(args.pose_prior,  args.pos_file, "cartesian")
    args.ref_is_gps = 0

    read_points3D = True if args.match_strategy == "by_pose_prior" else False
    prior_cameras, prior_images, prior_points3D = read_model(args.pose_prior, read_points3D=read_points3D)

    prior_focal_length = min(
        camera.params[0]
        for camera in prior_cameras.values()
    )
    prior_focal_factor = prior_focal_length / max(
        camera.width for camera in prior_cameras.values()
    )
    args.default_focal_length_factor = prior_focal_factor

    # max_normalized_reproj_error 是归一化相机坐标下的阈值（约等于 像素误差 / 焦距），
    # 所以 3 / 最大焦距 等价于"3 像素"的重投影误差。
    max_prior_focal_length = max(
        camera.params[0]
        for camera in prior_cameras.values()
    )
    args.max_normalized_reproj_error = args.two_view_geometry_max_error / max_prior_focal_length
    logger.info(
        f"Setting max_normalized_reproj_error to {args.max_normalized_reproj_error:.6f} "
        f"(= {args.two_view_geometry_max_error} px / max prior focal length {max_prior_focal_length:.3f} px)"
    )

    (
        images_full_path,
        prior_cameras,
        prior_images,
        images_list_path,
    ) = filter_and_reindex_prior_data(
        images_full_path=images_full_path,
        images_dir=images_dir,
        prior_cameras=prior_cameras,
        prior_images=prior_images,
        logger=logger,
    )

    images_list_path_file = os.path.join(distorted_sparse_path, "images_list.txt")
    with open(images_list_path_file, 'w') as f:
        for rel_path in images_list_path:
            f.write(f"{rel_path}\n")
      
    if args.match_strategy == "by_pose_prior":
        pre_match_start = time.time()
        log_stage(logger, f"Finding image pairs based on low-pricision poses from: {args.pose_prior}")        
        _ = compute_matched_image_pairs_by_pose_prior(
            cameras=prior_cameras,
            poses=prior_images,
            points3D=prior_points3D,
            output_txt=matched_images_pairs_path,
            voxel_size=args.voxel_size,
            max_angle=args.max_angle,
            min_overlap=args.min_overlap
        )
        pre_match_time = time.time() - pre_match_start
        log_stage(logger, f"Using {len(images_full_path)} images, pre-matching time: {pre_match_time:.2f} s")

# ======================== Initialize database ==================================
# 若指定了先验相机内参文件（--prior_camera_file），则优先使用该文件初始化数据库：
# 每个子文件夹对应一个相机，相机 ID 与内参均取自文件。
database_init_success = False
prior_camera_file = args.prior_camera_file
if prior_camera_file:
    if not os.path.isabs(prior_camera_file):
        prior_camera_file = os.path.join(args.source_path, prior_camera_file)
    if not os.path.isfile(prior_camera_file):
        logger.error(f"Prior camera file not found: {prior_camera_file}")
        sys.exit(1)

    log_stage(logger, "Initializing COLMAP database from prior camera file ...")
    database_init_success = initialize_colmap_database_from_prior_camera_file(
        database_path=database_path,
        images_dir=images_dir,
        prior_camera_file=prior_camera_file,
        logger=logger,
    )
    if not database_init_success:
        logger.error("Failed to initialize database from prior camera file!")
        sys.exit(1)

# 从 calibration.json 读取相机内参先验，构建为与 prior_cameras 相同的数据结构
# 约定：left → camera 1, right → camera 2
else:
    if prior_cameras is None:
        calib_result = build_prior_cameras_from_calibration(
            calib_path=os.path.join(args.source_path, "calibration.json"),
            images_dir=images_dir,
            images_full_path=images_full_path,
            logger=logger,
        )
        if calib_result is not None:
            prior_cameras, prior_images = calib_result
            args.init_camera = True

    if args.init_camera or prior_cameras:
        camera_assignment = "global" 
        if args.single_camera == "1": 
            camera_assignment = "global"
        elif args.single_fold == "1":
            camera_assignment = "per_subfolder"
        else:
            camera_assignment = "per_image"

        log_stage(logger, "Initializing COLMAP database with metadata ...")
        database_init_success = initialize_colmap_database(
            database_path=database_path,
            images_dir= images_dir,
            input_images_path=images_full_path,
            camera_model=args.camera,
            camera_assignment=camera_assignment,
            prior_cameras=prior_cameras,
            prior_images=prior_images,
            logger=logger
        )    
        if not database_init_success:
            logger.error("Failed to initialize database!")
            sys.exit(1)

# ========================= Image mask generation =============================
camera_mask_path = ""
image_mask_path = ""
if args.create_mask:
    input_subfolders = [
        path for path in get_subfolders(images_dir)
        if os.path.basename(path) != "mask"
    ]
    mask_params = (
        args.corner_width,
        args.corner_height,
        args.center_width,
        args.center_height,
    )

    if len(input_subfolders) <= 1:
        if not images_full_path:
            logger.error("Cannot create mask: no input images found")
            sys.exit(1)
        camera_mask_path = os.path.join(args.source_path, "mask.png")
        create_mask_for_image(images_full_path[0], camera_mask_path, *mask_params)
        log_stage(logger, f"Created camera mask: {camera_mask_path}")
    else:
        image_mask_path = os.path.join(args.source_path, "mask")
        create_image_masks(
            images_dir=images_dir,
            image_paths=images_full_path,
            mask_dir=image_mask_path,
            corner_width=args.corner_width,
            corner_height=args.corner_height,
            center_width=args.center_width,
            center_height=args.center_height,
        )
        log_stage(logger, f"Created image masks under: {image_mask_path}")


# ========================= Feature extraction ==================================
image_features = None
if args.external_feature:
    log_stage(logger, "Using external feature extraction...")
    from sfm.feature_extractor_external import extract_neural_features

    if not database_init_success:
        log_stage(logger, "Initializing COLMAP database before external feature extraction ...")
        database_init_success = initialize_colmap_database(
            database_path=database_path,
            images_dir=images_dir,
            input_images_path=images_full_path,
            camera_model=args.camera,
            camera_assignment="per_subfolder" if args.single_fold == "1" else "per_image",
            logger=logger
        )
    
    # Now run SuperPoint feature extraction   
    feature_start = time.time() 
    image_features, image_id_map, feat_ext_time = extract_neural_features(
        feature_type=args.feature_type,
        local_weights_root=current_path,
        database_path=database_path,
        images_dir=images_dir,
        images_path=images_full_path,
        max_num_keypoints=args.max_feature_num,
        logger=logger
    )
    feature_extraction_time = time.time() - feature_start
    log_stage(logger, f"external feature extraction time: {feature_extraction_time:.2f} s (including database writes)")
    
else:
    feat_extraction_cmd = get_feature_extractor_cmd(
        colmap_command=colmap_command,
        log_level=log_level,
        database_path=database_path,
        images_path=images_dir,
        images_list_path=images_list_path_file,
        feature_type=args.feature_type,
        camera_mask_path=camera_mask_path,
        image_mask_path=image_mask_path,
        single_camera_per_image=int(args.single_image),
        single_camera_per_fold=int(args.single_fold),
        single_camera=int(args.single_camera),
        camera_model=args.camera,
        default_focal_length_factor=args.default_focal_length_factor,
        camera_parameters=args.camera_params,
        use_gpu=use_gpu,
        max_image_size=args.max_image_size,
        max_feature_num=args.max_feature_num,
        anms_selected_num=args.anms_selected_num,
        cell_num=args.cell_num,
        per_cell_num=args.per_cell_num,
        sift_peak_threshold=args.sift_peak_threshold,
        sift_first_octave=args.sift_first_octave,
        aliked_n16rot_path=aliked_n16rot_path,
        aliked_n32_path=aliked_n32_path,
        aliked_n16rot_engine_path=aliked_n16rot_tensorrt_engine_path,
        aliked_n32_engine_path=aliked_n32_tensorrt_engine_path,
        loma_detector_model_path=loma_detector_model_path,
        loma_descriptor_model_path=loma_descriptor_model_path,
        loma_descriptor_model_path_bf16=loma_descriptor_model_path_bf16,
        loma_descriptor_b128_model_path=loma_descriptor_b128_model_path,
        loma_detector_engine_path=loma_detector_engine_path,
        loma_descriptor_engine_path=loma_descriptor_engine_path,
        loma_descriptor_b128_engine_path=loma_descriptor_b128_engine_path,
        flexglue_descriptor_dir_path=flexglue_descriptor_dir_path,
        flexglue_descriptor_engine_path=flexglue_descriptor_engine_path,
        flexglue_descriptor_onnx_path=flexglue_descriptor_model_path)

    log_stage(logger, "Starting feature extraction with COLMAP ...")
    t0 = time.time()
    run_subprocess(feat_extraction_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)
    feature_extraction_time = time.time() - t0
    log_stage(logger, f"Feature extraction done in {feature_extraction_time:.2f} s")

# ======================== AnyCalib camera calibration (optional) ==========================
if args.single_view_calibrate:
    calibrate_images_list_path = os.path.join(distorted_sparse_path, "calibrate_images_list.txt")
    try:
        calibrate_image_names = sample_calibration_image_list(
            database_path=database_path,
            image_list_path=calibrate_images_list_path,
            images_per_subfolder=10
        )
    except RuntimeError as error:
        logger.error("Cannot run single-view calibration: %s", error)
    logger.info(
        "Selected %d calibration images from the database; list: %s",
        len(calibrate_image_names), calibrate_images_list_path
    )
    log_stage(logger, "Starting single-view camera calibration with COLMAP ...")
    single_view_calibrate_cmd = get_single_view_calibrate_cmd(
        colmap_command=colmap_command,
        database_path=database_path,
        images_path=images_dir,
        image_list_path=calibrate_images_list_path,
        log_level=log_level,
        camera_model=args.camera,
        use_gpu=use_gpu,
        anycalib_model_path=anycalib_gen_path
    )
    calibration_result = run_subprocess(
        single_view_calibrate_cmd,
        logger,
        monitor_memory=args.monitor_memory,
        peak_memory=peak_memory,
    )
    if calibration_result != 0:
        logger.error("Single-view camera calibration failed")
    log_stage(logger, "Single-view camera calibration completed successfully")

# ======================== Import prior poses (optional) ==========================
if args.pos_file:
    pose_importer_cmd = [
        colmap_command, "pose_prior_importer",
        "--log_level", str(log_level),
        "--database_path", database_path,
        "--pose_prior_json_path", args.pos_file,
    ]
    log_stage(logger, "Importing prior poses into COLMAP database using pose_prior_importer...")
    run_subprocess(pose_importer_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)

# ======================== config Rig =============================================
# input("Press Enter to continue with feature matching and mapping...")
# config_rig_cmd = [
#     colmap_command, "rig_configurator",
#     "--log_level", str(log_level),
#     "--database_path", database_path,
#     "--rig_config_path", "E:\\M3D_Test_Data\\town\\input\\rig_config.json",
#     "--input_path", "E:\\M3D_Test_Data\\town\\output-sift_0.03_8000_2000-vocab_150_0.7_0.7_filt_0.3_15-global\\distorted\\sparse\\0", # 0.5
# ]
# run_subprocess(config_rig_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)
# input("Press Enter to continue with feature matching and mapping...")

# ========================= Visualize keypoints (optional) =========================
if args.visualize_keypoints:
    log_stage(logger, "Visualizing all keypoints on images...")
    keypoints_dict, image_names = read_all_keypoints(database_path)
    if not keypoints_dict:
        logger.warning("No keypoints found in database, skipping keypoint visualization")
    else:
        vis_kpts_dir = os.path.join(output_path, 'keypoints_vis')
        os.makedirs(vis_kpts_dir, exist_ok=True)
        for img_id, kpts in keypoints_dict.items():
            img_name = image_names[img_id]
            img_path = os.path.join(images_dir, img_name)
            if not os.path.exists(img_path):
                logger.warning(f"Image not found: {img_path}, skipping")
                continue
            # 输出路径使用相对路径名避免嵌套目录
            safe_name = img_name.replace('/', '_').replace('\\', '_')
            kp_vis_output_path = os.path.join(vis_kpts_dir, f"kpts_{safe_name}")
            draw_keypoints_on_image(img_path, kpts, kp_vis_output_path, max_points=5000, radius=20)
            logger.info(f"  Visualized {len(kpts)} keypoints on {img_name}")
        logger.info(f"Keypoint visualization saved to: {vis_kpts_dir}")

# ========================= Feature matching =========================
log_stage(logger, "Starting feature matching...")

match_start = time.time()
if image_features is not None and (args.external_match or args.match_strategy == "threshold"):
    from sfm.match_external import match_features_with_lightglue

    # Run LightGlue feature matching
    # args.match_strategy = "threshold"
    logger.info(f"  Match strategy: {args.match_strategy}")
    if args.match_strategy in ["nearest_k", "threshold"]:
        logger.info(f"  Max matches per image: {args.max_matches_per_image}")    
    feature_type = "aliked" if args.feature_type.lower().startswith("aliked") else args.feature_type
    logger.info(f"Using {feature_type} features for matching")

    log_stage(logger, f"starting retrieving image pairs using vocab tree for {args.feature_type} features...")
    vocab_tree_retriever_start = time.time()
    vocab_tree_retriever_cmd = get_vocab_tree_retriever_cmd(
        colmap_command=colmap_command,
        log_level=log_level,
        database_path=database_path,
        vocab_path=vocab_path,
        output_pairs_path=matched_images_pairs_path,
        vocab_feature_num=args.max_feature_num,
        max_matches_per_image=args.max_matches_per_image,
        min_matches_per_image=args.min_matches_per_image
    )
    run_subprocess(vocab_tree_retriever_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)
    vocab_tree_retriever_time = time.time() - vocab_tree_retriever_start
    log_stage(logger, f"Vocab tree retrieval done in {vocab_tree_retriever_time:.2f} s")

   
    match_start = time.time()
    feat_match_time = match_features_with_lightglue(
        current_path,
        feature_type,
        database_path,
        image_features,
        image_id_map,
        match_list_path=matched_images_pairs_path,
        match_strategy=args.match_strategy,
        max_matches_per_image=args.max_matches_per_image,
        min_matches_per_image=args.min_matches_per_image,
        similarity_threshold=args.similarity_threshold,
        logger=logger
    )
    

    # --- Import matches using COLMAP matches_importer ---
    log_stage(logger, "Importing matches into COLMAP database using matches_importer...")
    logger.info(f"Match list path: {matched_images_pairs_path}")
    logger.info(f"Database path: {database_path}")
    # feature_match_type = "SIFT_BRUTEFORCE"
    matches_importer_cmd = get_matches_importer_cmd(
        colmap_command=colmap_command,
        log_level = log_level, 
        database_path=database_path,
        matched_images_pairs_path=matched_images_pairs_path,
        feature_match_type = feature_match_type, 
        use_gpu = use_gpu,
        max_feature_num_for_match = max_feature_num_for_match,
        min_num_inliers = min_num_inliers,
        min_inlier_ratio = min_inlier_ratio,
        two_view_geometry_max_error = args.two_view_geometry_max_error,                             
        sift_lightglue_match_path = sift_lightglue_match_path,
        bruteforce_match_path = bruteforce_match_path,
        aliked_lightglue_match_path = aliked_lightglue_match_path
    )
    run_subprocess(matches_importer_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)
    feature_matching_time = time.time() - match_start + pre_match_time
    log_stage(logger, f"Matches imported successfully, match time: {feat_match_time}, match and import time: {feature_matching_time}")    

else:  
    if args.match_strategy == "exhaustive":
        feat_matching_cmd = get_exhaustive_matcher_cmd(
            colmap_command=colmap_command,
            log_level=log_level,
            database_path=database_path,
            feature_match_type=feature_match_type,
            use_gpu=use_gpu,
            max_feature_num_for_match=max_feature_num_for_match,
            min_num_inliers=min_num_inliers,
            min_inlier_ratio=min_inlier_ratio,
            sift_match_max_distance=args.sift_match_max_distance,
            sift_match_max_ratio=args.sift_match_max_ratio,
            sift_lightglue_match_path=sift_lightglue_match_path,
            bruteforce_match_path=bruteforce_match_path,
            aliked_lightglue_match_path=aliked_lightglue_match_path,
            b_model_path=loma_match_b_model_path,
            b_model_path_bf16=loma_match_b_model_path_bf16,
            b128_model_path=loma_match_b128_model_path,
            b128_model_path_bf16=loma_match_b128_model_path_bf16,
            r_model_path=loma_match_r_model_path,
            r_model_path_bf16=loma_match_r_model_path_bf16,
            l_model_path=loma_match_l_model_path,
            l_model_path_bf16=loma_match_l_model_path_bf16,
            g_model_path=loma_match_g_model_path,
            g_model_path_bf16=loma_match_g_model_path_bf16,          
            two_view_geometry_max_error=args.two_view_geometry_max_error
        )
    elif args.match_strategy == "custom":
        log_stage(logger, f"Matching features based on custom image pairs from: {matched_images_pairs_path}")
        
        # Use matches_importer to import the sequential match list
        feat_matching_cmd = get_matches_importer_cmd(
            colmap_command=colmap_command,
            log_level=log_level,
            database_path=database_path,
            matched_images_pairs_path=matched_images_pairs_path,
            feature_match_type=feature_match_type,
            use_gpu=use_gpu,
            max_feature_num_for_match=max_feature_num_for_match,
            sift_lightglue_match_path=sift_lightglue_match_path,
            bruteforce_match_path=bruteforce_match_path,
            aliked_lightglue_match_path=aliked_lightglue_match_path,
            b_model_path=loma_match_b_model_path,
            b_model_path_bf16=loma_match_b_model_path_bf16,
            b128_model_path=loma_match_b128_model_path,
            b128_model_path_bf16=loma_match_b128_model_path_bf16,
            r_model_path=loma_match_r_model_path,
            r_model_path_bf16=loma_match_r_model_path_bf16,
            l_model_path=loma_match_l_model_path,
            l_model_path_bf16=loma_match_l_model_path_bf16,
            g_model_path=loma_match_g_model_path,
            g_model_path_bf16=loma_match_g_model_path_bf16,          
            min_num_inliers=min_num_inliers,
            min_inlier_ratio=min_inlier_ratio,
            two_view_geometry_max_error=args.two_view_geometry_max_error
        )        

    elif args.match_strategy == "sequential_custom":
        # Generate sequential match list with circular overlap
        logger.info("Generating sequential match pairs...")
        
        # Generate match pairs and save to file
        match_pairs = get_sequential_match_list(
            image_names=images_full_path,
            overlap=args.sequential_overlap,
            output_file=matched_images_pairs_path,
            logger=logger
        )
        
        log_stage(logger, f"Generated {len(match_pairs)} sequential match pairs (overlap={args.sequential_overlap})")
        
        # Use matches_importer to import the sequential match list
        feat_matching_cmd = get_matches_importer_cmd(
            colmap_command=colmap_command,
            log_level=log_level,
            database_path=database_path,
            matched_images_pairs_path=matched_images_pairs_path,
            feature_match_type=feature_match_type,
            use_gpu=use_gpu,
            max_feature_num_for_match=max_feature_num_for_match,
            sift_lightglue_match_path=sift_lightglue_match_path,
            bruteforce_match_path=bruteforce_match_path,
            aliked_lightglue_match_path=aliked_lightglue_match_path,
            b_model_path=loma_match_b_model_path,
            b_model_path_bf16=loma_match_b_model_path_bf16,
            b128_model_path=loma_match_b128_model_path,
            b128_model_path_bf16=loma_match_b128_model_path_bf16,
            r_model_path=loma_match_r_model_path,
            r_model_path_bf16=loma_match_r_model_path_bf16,
            l_model_path=loma_match_l_model_path,
            l_model_path_bf16=loma_match_l_model_path_bf16,
            g_model_path=loma_match_g_model_path,
            g_model_path_bf16=loma_match_g_model_path_bf16,          
            min_num_inliers=min_num_inliers,
            min_inlier_ratio=min_inlier_ratio
        )
    elif args.match_strategy == "sequential":
        # Use COLMAP's built-in sequential_matcher
        log_stage(logger, "Using COLMAP built-in sequential matcher...")
        feat_matching_cmd = get_sequential_matcher_cmd(
            colmap_command=colmap_command,
            log_level=log_level,
            database_path=database_path,
            feature_match_type=feature_match_type,
            use_gpu=use_gpu,
            max_feature_num_for_match=max_feature_num_for_match,
            min_num_inliers=min_num_inliers,
            min_inlier_ratio=min_inlier_ratio,
            max_distance=args.sift_match_max_distance,
            max_ratio=args.sift_match_max_ratio,
            two_view_geometry_max_error=args.two_view_geometry_max_error,
            sift_lightglue_match_path=sift_lightglue_match_path,
            bruteforce_match_path=bruteforce_match_path,
            aliked_lightglue_match_path=aliked_lightglue_match_path,
            loma_match_min_score=args.loma_match_min_score,
            loma_match_use_bf16=args.loma_match_use_bf16,
            b_model_path=loma_match_b_model_path,
            b_model_path_bf16=loma_match_b_model_path_bf16,
            b128_model_path=loma_match_b128_model_path,
            b128_model_path_bf16=loma_match_b128_model_path_bf16,
            r_model_path=loma_match_r_model_path,
            r_model_path_bf16=loma_match_r_model_path_bf16,
            l_model_path=loma_match_l_model_path,
            l_model_path_bf16=loma_match_l_model_path_bf16,
            g_model_path=loma_match_g_model_path,
            g_model_path_bf16=loma_match_g_model_path_bf16,
            overlap=args.sequential_overlap,
            quadratic_overlap=args.sequential_quadratic_overlap,
            expand_rig_images=args.sequential_expand_rig_images,
            loop_detection=args.sequential_loop_detection,
            loop_detection_period=args.sequential_loop_detection_period,
            loop_detection_num_images=args.sequential_loop_detection_num_images,
            loop_detection_num_nearest_neighbors=args.sequential_loop_detection_num_nearest_neighbors,
            loop_detection_num_checks=args.sequential_loop_detection_num_checks,
            loop_detection_num_images_after_verification=args.sequential_loop_detection_num_images_after_verification,
            loop_detection_max_num_features=args.sequential_loop_detection_max_num_features,
            vocab_tree_path=vocab_path,
        )
    elif args.match_strategy == "vocab_tree":
        feat_matching_cmd = get_vocab_tree_matcher_cmd(
            colmap_command=colmap_command,
            log_level=log_level,
            database_path=database_path,
            image_path=images_dir,
            feature_match_type=feature_match_type,
            use_gpu=use_gpu,
            vocab_path=vocab_path,  
            sift_lightglue_match_path=sift_lightglue_match_path,
            bruteforce_match_path=bruteforce_match_path,
            aliked_lightglue_match_path=aliked_lightglue_match_path,   
            aliked_lightglue_tensorrt_engine_path=aliked_lightglue_tensorrt_engine_path,
            aliked_lightglue_min_score=args.aliked_lightglue_min_score,
            flexglue_filter_threshold=args.flexglue_filter_threshold,
            flexglue_max_distance_px=args.flexglue_max_distance_px,
            flexglue_min_covisibility=args.flexglue_min_covisibility,
            flexglue_early_stop_decay=args.flexglue_early_stop_decay,
            flexglue_feature_cache_size=args.flexglue_feature_cache_size,
            flexglue_descriptor_model_path=flexglue_descriptor_model_path,
            flexglue_descriptor_engine_path=flexglue_descriptor_engine_path,
            flexglue_matcher_model_path=flexglue_matcher_model_path,
            flexglue_matcher_model_path_fp16=flexglue_matcher_model_path_fp16,           
            flexglue_matcher_engine_path=flexglue_matcher_engine_path, 
            flexglue_descriptor_dir_path=flexglue_descriptor_dir_path,
            flexglue_use_fp16=args.flexglue_use_fp16,
            flexglue_num_workers_per_gpu=args.flexglue_num_workers_per_gpu,
            flexglue_num_inferences_per_gpu=args.flexglue_num_inferences_per_gpu,
            loma_match_min_score=args.loma_match_min_score,
            b_model_path=loma_match_b_model_path,
            b_model_path_bf16=loma_match_b_model_path_bf16,
            b_engine_path=loma_match_b_engine_path,
            b128_model_path=loma_match_b128_model_path,
            b128_model_path_bf16=loma_match_b128_model_path_bf16,
            b128_engine_path=loma_match_b128_engine_path,
            r_model_path=loma_match_r_model_path,
            r_model_path_bf16=loma_match_r_model_path_bf16,
            r_engine_path=loma_match_r_engine_path,
            l_model_path=loma_match_l_model_path,
            l_model_path_bf16=loma_match_l_model_path_bf16,
            l_engine_path=loma_match_l_engine_path,
            g_model_path=loma_match_g_model_path,
            g_model_path_bf16=loma_match_g_model_path_bf16,  
            g_engine_path=loma_match_g_engine_path,                          
            max_feature_num_for_match=max_feature_num_for_match,
            max_matches_per_image=args.max_matches_per_image,
            min_matches_per_image=args.min_matches_per_image,
            min_num_inliers=min_num_inliers,
            min_inlier_ratio=min_inlier_ratio,
            sift_match_max_distance=args.sift_match_max_distance,
            sift_match_max_ratio=args.sift_match_max_ratio,
            two_view_geometry_max_error=args.two_view_geometry_max_error,
            vocab_feature_num=0
        )
    elif args.match_strategy == "spatial":
        feat_matching_cmd = get_spatial_matcher_cmd(
            colmap_command=colmap_command,
            log_level=log_level,
            database_path=database_path,
            feature_match_type=feature_match_type,
            use_gpu=use_gpu,
            sift_lightglue_match_path=sift_lightglue_match_path,
            bruteforce_match_path=bruteforce_match_path,
            aliked_lightglue_match_path=aliked_lightglue_match_path,   
            b_model_path=loma_match_b_model_path,
            b_model_path_bf16=loma_match_b_model_path_bf16,
            b128_model_path=loma_match_b128_model_path,
            b128_model_path_bf16=loma_match_b128_model_path_bf16,
            r_model_path=loma_match_r_model_path,
            r_model_path_bf16=loma_match_r_model_path_bf16,
            l_model_path=loma_match_l_model_path,
            l_model_path_bf16=loma_match_l_model_path_bf16,
            g_model_path=loma_match_g_model_path,
            g_model_path_bf16=loma_match_g_model_path_bf16,                           
            max_feature_num_for_match=max_feature_num_for_match,
            min_num_inliers=min_num_inliers,
            min_inlier_ratio=min_inlier_ratio,
            sift_match_max_distance=args.sift_match_max_distance,
            sift_match_max_ratio=args.sift_match_max_ratio,
            two_view_geometry_max_error=args.two_view_geometry_max_error,
            max_num_neighbors=args.max_matches_per_image,
            min_num_neighbors=args.min_matches_per_image,
            farest_image_distance=args.farest_image_distance
        )
    else:
        logger.error(f"Unsupported match strategy: {args.match_strategy}")
        sys.exit(1)
    run_subprocess(feat_matching_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)
    feature_matching_time = time.time() - match_start + pre_match_time
    log_stage(logger, f"Feature matching done in {feature_matching_time:.2f} s")

matched_image_pairs_num = get_matched_image_pairs(database_path)
log_stage(logger, f"Total matched image pairs: {matched_image_pairs_num}")

# ========================= Filter matches by inliers (optional) =========================
if args.filt_match:
    log_stage(logger, "Filtering matches by inliers before mapping...")
    filted_paris_num = filter_matches_by_inliers(
        database_path=database_path,
        min_num_inliers=args.filter_inlier_num_threshold,
        min_inlier_ratio=args.filter_inlier_ratio_threshold,
        logger=logger
    )
    log_stage(logger, f"Filtering done. removed pairs: {filted_paris_num}")

# ========================= Calibrate view graph =========================
view_graph_calibrate_start = time.time()
view_graph_calibrate_cmd = [
    colmap_command, "view_graph_calibrator",
    "--log_level", str(log_level),
    "--database_path", database_path,
    "--cross_validate_prior_focal_lengths", "1",
    "--min_calibrated_pair_ratio", "0.5", # 0.5
    "--reestimate_relative_pose", "1", # 1
    "--min_focal_length_ratio", "0.1",
    "--max_focal_length_ratio", "10",
    "--max_calibration_error", "2", # 2
    "--relpose_max_error", "1", # 1
    "--relpose_min_num_inliers", str(min_num_inliers), # 30
    "--relpose_min_inlier_ratio", "0.25", #str(min_inlier_ratio), # 0.25
]
run_subprocess(view_graph_calibrate_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)
view_graph_calibrate_time = time.time() - view_graph_calibrate_start
log_stage(logger, f"View graph calibrate done in {view_graph_calibrate_time:.2f} s")

# ========================= Visualize matches (optional) =========================
if args.visualize_matches:
    logger.info("Visualizing matches image pairs...")
    view_graph, cameras, images, feature_name = ReadColmapDatabase(database_path)
    if view_graph is None or cameras is None or images is None:
        logger.warning("Could not read database for visualization, skipping visualization step")
    else:
        vis_dir = os.path.join(output_path, 'visualization')
        os.makedirs(vis_dir, exist_ok=True)
        print("vis_dir: ", vis_dir)
        visualize_image_pairs(view_graph, images, images_dir, vis_dir, num_pairs=100)
        print("Visualization completed.")

# ========================= Mapper / Bundle Adjustment =========================
# input("Press Enter to start mapper or refine...")
mapper_log_path = os.path.join(output_path, "mapper.log")
log_stage(logger, "Starting mapper ...")

# The database is pre-populated from the prior model (cameras and images are
# written directly through sqlite), so colmap feature_extractor had no reason to
# create a frame for these already existing images. Give them their frames now:
# otherwise DatabaseCache falls back to "one frame per image, rig_id ==
# camera_id", which only matches the rigs written by the feature extractor by
# coincidence, and the mapper aborts with
# "Check failed: rig.HasSensor(data_id.sensor_id)" as soon as the camera
# numbering differs from the image processing order (e.g. a "front/" folder
# sorting before "left/"). No-op for databases that already have frames.
# ensure_rigs_and_frames() logs the number of frames it wrote, if any.
ensure_rigs_and_frames(database_path, logger)

mapper_start = time.time()
if args.mapper == "acc":
    log_stage(logger, "Using incremental mapper with acc mode ...")
    mapper_cmd = get_incremental_mapper_cmd(
        colmap_command=colmap_command,
        log_level=log_level,
        database_path=database_path,
        images_path=images_dir,
        distorted_sparse_path=distorted_sparse_path,
        use_gpu=use_gpu,
        ba_local_backend=args.ba_local_backend,
        ba_global_backend=args.ba_global_backend,
        ba_local_max_num_iterations=15,
        ba_local_max_refinements=2,
        ba_local_max_refinement_change=0.001,
        ba_global_max_num_iterations=25,
        ba_global_max_refinements=2,
        ba_global_frames_ratio=1.5,
        ba_global_points_ratio=1.5,
        ba_global_max_refinement_change=0.001,
        abs_pose_min_num_inliers=min_num_inliers,
        abs_pose_min_inlier_ratio=min_inlier_ratio,
        refine_focal_length=args.refine_focal_length,
        refine_principal_point=args.refine_principal_point,
        refine_extra_params=args.refine_extra_params
    )
elif args.mapper == "hierarchical":
    log_stage(logger, "Using hierarchical mapper...")
    mapper_cmd = get_hierarchical_mapper_cmd(
        colmap_command=colmap_command,
        log_level=log_level,
        database_path=database_path,
        images_path=images_dir,
        distorted_sparse_path=distorted_sparse_path,
        use_gpu=use_gpu,
        abs_pose_min_num_inliers=min_num_inliers,
        abs_pose_min_inlier_ratio=min_inlier_ratio
    )
elif args.mapper == "hierarchical_acc":
    log_stage(logger, "Using hierarchical mapper with acc mode ...")
    mapper_cmd = get_hierarchical_mapper_cmd(
        colmap_command=colmap_command,
        log_level=log_level,
        database_path=database_path,
        images_path=images_dir,
        distorted_sparse_path=distorted_sparse_path,
        use_gpu=use_gpu,
        ba_local_max_num_iterations=15,
        ba_local_max_refinements=2,
        ba_local_max_refinement_change=0.001,
        ba_global_max_num_iterations=25,
        ba_global_max_refinements=2,
        ba_global_frames_ratio=1.5,
        ba_global_points_ratio=1.5,
        ba_global_max_refinement_change=0.001,
        abs_pose_min_num_inliers=min_num_inliers,
        abs_pose_min_inlier_ratio=min_inlier_ratio,
        refine_focal_length=args.refine_focal_length,
        refine_principal_point=args.refine_principal_point,
        refine_extra_params=args.refine_extra_params
    )
elif args.mapper == "global":
    log_stage(logger, "Using global mapper...")
    mapper_cmd = get_global_mapper_cmd(
        colmap_command=colmap_command,
        log_level=log_level,
        database_path=database_path,
        images_path=images_dir,
        distorted_sparse_path=distorted_sparse_path,
        use_gpu=use_gpu,
        ba_backend=args.ba_global_backend,
        min_num_inliers=min_num_inliers,
        ba_num_iterations=args.ba_num_iterations,
        gp_max_num_iterations=args.gp_max_num_iterations,
        ba_ceres_max_num_iterations=args.ba_ceres_max_num_iterations,
        ra_max_rotation_error_deg=args.ra_max_rotation_error_deg,
        ra_max_rotation_error_final_deg=args.ra_max_rotation_error_final_deg,
        max_normalized_reproj_error=args.max_normalized_reproj_error,
        globalMapper_min_tri_angle_deg=args.global_mapper_min_tri_angle_deg,
        tri_complete_max_reproj_error=4, #15
        tri_merge_max_reproj_error=4, #15
        tri_min_angle=1.5, #1   
        track_min_num_views_per_track=args.track_min_num_views_per_track,
        refine_focal_length=args.refine_focal_length,
        refine_principal_point=args.refine_principal_point,
        refine_extra_params=args.refine_extra_params,    
        final_min_num_points3D=args.final_min_num_points3D,
        final_min_num_covisible_images=args.final_min_num_covisible_images
    )
elif args.mapper == "pose_prior_incremental":
    log_stage(logger, "Using prior-pose-based incremental mapper...")
    triangulate_cmd = get_points_triangulate_cmd(
        colmap_command=colmap_command,
        log_level=log_level,
        database_path=database_path,
        images_path=images_dir,
        distorted_sparse_path=distorted_sparse_path,
        pose_prior=args.pose_prior,
        min_num_inliers=min_num_inliers,
        tri_create_max_angle_error = 2.0, # 2.0
        tri_continue_max_angle_error = 2.0, # 2.0
        tri_merge_max_reproj_error = 4.0, # 4.0
        tri_complete_max_reproj_error = 4.0, # 4.0
        tri_complete_max_transitivity = 5, # 5
        filter_max_reproj_error = 4.0, # 4.0
        filter_min_tri_angle = 1.5, # 1.5
        tri_re_max_angle_error = 5.0 # 5       
    )
    triangulate_start = time.time()
    run_subprocess(triangulate_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)
    triangulate_time = time.time() - triangulate_start
    log_stage(logger, f"Pose prior triangulation completed in {triangulate_time:.2f} s")

    # input("Press Enter to start bundle adjustment with pose prior...")
    ba_start = time.time()
    ba_cmd = get_ba_cmd(
        colmap_command=colmap_command,
        log_level=log_level,
        input_path=distorted_sparse_path,
        output_path=distorted_sparse_path,
        refine_focal_length=1,
        refine_principal_point=1,
        refine_extra_params=1,
        refine_rig_from_world=1,
        refine_sensor_from_rig=1,
        refine_points3D=1,
        min_track_length=args.track_min_num_views_per_track,
        max_num_iterations=200,
        max_linear_solver_iterations=200,
        gradient_tolerance=0.0001,
        use_gpu=use_gpu
    )    
    run_subprocess(ba_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)

    ba_time = time.time() - ba_start
    log_stage(logger, f"Pose prior increment mapper bundle adjustment completed in {ba_time:.2f} s")
elif args.mapper == "pose_prior_global":
    log_stage(logger, "Using global mapper with pose prior...")
    max_normalized_reproj_error = args.max_normalized_reproj_error
    mapper_cmd = get_pose_prior_global_mapper_cmd(
        colmap_command=colmap_command,
        log_level=log_level,
        database_path=database_path,
        images_path=images_dir,
        prior_reconstruction_path=args.pose_prior,
        output_reconstruction_path=distorted_sparse_path,
        clear_points=1,
        use_gpu=use_gpu,
        min_num_inliers=min_num_inliers,
        ba_num_iterations=3,
        gp_max_num_iterations=args.gp_max_num_iterations,
        ba_ceres_max_num_iterations=args.ba_ceres_max_num_iterations,
        skip_rotation_averaging=0,
        skip_rotation_averaging_initialization=1,
        skip_track_establishment=0,
        skip_global_positioning=0,
        ba_skip_fixed_points_stage=1,
        ba_skip_fixed_rotation_stage=0,
        skip_bundle_adjustment=0, # 0
        skip_retriangulation=0, # 0        
        ba_skip_joint_optimization_stage=0,
        max_angular_reproj_error_deg=1.0,
        max_normalized_reproj_error=args.max_normalized_reproj_error,
        ra_max_rotation_error_deg=args.ra_max_rotation_error_deg,
        min_tri_angle_deg=args.global_mapper_min_tri_angle_deg,
        tri_complete_max_reproj_error=15, #15
        tri_merge_max_reproj_error=15, #15
        tri_min_angle= 1, #1       
        track_min_num_views_per_track=args.track_min_num_views_per_track
    )
elif args.mapper == "pos_prior":
    log_stage(logger, "Using incremental mapper with only images's position prior...")
    mapper_cmd = get_pos_prior_mapper_cmd(
        colmap_command=colmap_command,
        log_level=log_level,
        database_path=database_path,
        input_path="",
        images_path=images_dir,
        distorted_sparse_path=distorted_sparse_path,
        use_gpu=use_gpu,
        ba_local_backend=args.ba_local_backend,
        ba_global_backend=args.ba_global_backend,        
        ba_local_max_num_iterations = 25,
        ba_local_max_refinements = 2,
        ba_local_max_refinement_change = 0.001,
        ba_global_frames_ratio = 1.1,
        ba_global_points_ratio = 1.1,
        ba_global_max_num_iterations = 50,
        ba_global_max_refinements = 5,
        ba_global_max_refinement_change = 0.0005,
        ba_global_frames_freq = 500,
        ba_global_points_freq = 250000,
        min_num_inliers = 30,
        min_inlier_ratio = 0.25,
        overwrite_priors_covariance  = 1,
        prior_position_std_x  = 0.5,
        prior_position_std_y  = 0.5,
        prior_position_std_z  = 0.5      
    )
else:
    log_stage(logger, "Using incremental mapper...")
    mapper_cmd = get_incremental_mapper_cmd(
        colmap_command=colmap_command,
        log_level=log_level,
        database_path=database_path,
        images_path=images_dir,
        distorted_sparse_path=distorted_sparse_path,
        use_gpu=use_gpu,
        ba_local_backend=args.ba_local_backend,
        ba_global_backend=args.ba_global_backend,        
        ba_local_max_num_iterations=25,
        ba_local_max_refinements=2,
        ba_local_max_refinement_change=0.001,
        ba_global_max_num_iterations=50, # 50
        ba_global_max_refinements=5,
        ba_global_frames_ratio=1.1,
        ba_global_points_ratio=1.1,
        ba_global_max_refinement_change=0.0005,
        abs_pose_min_num_inliers=min_num_inliers,
        abs_pose_min_inlier_ratio=min_inlier_ratio,
        filter_max_reproj_error=4.0, #4
        filter_min_tri_angle=1.5 #1.5
    )
if args.mapper != "pose_prior_incremental":
    run_subprocess(mapper_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)
else:
    if args.refine_num > 0:
        refine_start = time.time()
        refine_cmd = get_reconstruction_refine_cmd(colmap_command=colmap_command,
            log_level=log_level,
            database_path=database_path,
            images_path=images_dir,
            prior_reconstruction_path=distorted_sparse_path,
            output_reconstruction_path=distorted_sparse_path,
            clear_points=0,
            use_gpu=use_gpu,
            min_num_inliers=min_num_inliers,
            ba_num_iterations=3,
            gp_max_num_iterations=100,
            ba_ceres_max_num_iterations=200,
            max_normalized_reproj_error=args.max_normalized_reproj_error,
            tri_complete_max_reproj_error= 5.0,
            tri_merge_max_reproj_error= 5.0)
        for it in range(0, args.refine_num):
            log_stage(logger, f" {it + 1} / {args.refine_num} reconstruction refine")
            run_subprocess(refine_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)
        refine_time = time.time() - refine_start        
mapper_time = time.time() - mapper_start + view_graph_calibrate_time
log_stage(logger, f"Mapper done in {mapper_time:.2f} s")

## ======================== Final bundle adjustment with Ceres (optional) =========================
final_ceres_ba_time = 0
if args.ba_local_backend == "CASPAR" or args.ba_global_backend == "CASPAR":
    largest_sparse_folder = get_largest_subfolder(distorted_sparse_path)
    final_ceres_ba_start = time.time()
    ba_cmd = get_ba_cmd(
        colmap_command=colmap_command,
        log_level=log_level,
        input_path=largest_sparse_folder,
        output_path=largest_sparse_folder,
        refine_focal_length=args.refine_focal_length,
        refine_principal_point=args.refine_principal_point,
        refine_extra_params=args.refine_extra_params,
        refine_rig_from_world=1,
        refine_sensor_from_rig=1,
        refine_points3D=1,
        min_track_length=0,
        max_num_iterations=200,
        max_linear_solver_iterations=200,
        gradient_tolerance=0.0001,
        use_gpu=1,
        ba_backend="CERES"
    )    
    run_subprocess(ba_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)

    final_ceres_ba_time = time.time() - final_ceres_ba_start    
    mapper_time += final_ceres_ba_time
    log_stage(logger, f"Final Ceres bundle adjustment done in {final_ceres_ba_time:.2f} s")

# ========================= Image undistortion =========================
# input("Press Enter to start image undistortion...")
start_undistort = time.time()
largest_sparse_folder = get_largest_subfolder(distorted_sparse_path)
logger.info(f"largest_sparse_folder: {largest_sparse_folder}")
images_pose = read_images_binary(os.path.join(largest_sparse_folder, "images.bin"))
registered_images_num = len(images_pose)
if args.undistort:
    input_subdirs = get_subfolders_names(images_dir)
    for subdir in input_subdirs:
        output_subdir_path = os.path.join(output_path, "images", subdir)
        os.makedirs(output_subdir_path, exist_ok=True)

    img_undist_cmd = [
        colmap_command, "image_undistorter",
        "--image_path", images_dir,
        "--input_path", largest_sparse_folder,
        "--output_path", output_path,
        "--output_type", "COLMAP"
    ]
    run_subprocess(img_undist_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)
undistort_time = time.time() - start_undistort
log_stage(logger, f"Image undistortion done, used time: {undistort_time:.2f} s.")

# ========================align sparse model to prior pose (if provided)=========================
spare_original_path = os.path.join(output_path, "sparse")
spare_aligned_path = os.path.join(spare_original_path, "0")
os.makedirs(spare_aligned_path, exist_ok=True)
get_aligned_sparse_model_cmd = get_model_align_cmd(colmap_command,
                    log_level= log_level,
                    database_path = database_path,
                    input_path = spare_original_path,
                    output_path = spare_aligned_path,
                    ref_is_gps=args.ref_is_gps,
                    alignment_max_error = 1.0)
log_stage(logger, "Aligning sparse model to prior image positions (if provided) ...")
aligned_ret = run_subprocess(get_aligned_sparse_model_cmd, logger, monitor_memory=args.monitor_memory, peak_memory=peak_memory)
if aligned_ret != 0:
    logger.warning("Sparse model alignment failed or no prior pose provided, keeping original sparse model")
    move_files(spare_original_path, spare_aligned_path)

## ============================crop images =========================
if args.cropped_width > 0 and args.cropped_height > 0:
    undistorted_images_path = os.path.join(output_path, "images")
    if not os.path.isdir(undistorted_images_path):
        raise FileNotFoundError(f"Undistorted image directory not found: {undistorted_images_path}")

    log_stage(logger, f"Cropping undistorted images to {args.cropped_width}x{args.cropped_height} (symmetric crop, output may be 1 px smaller) ...")
    crop_result = crop_images_inplace(
        input_dir=undistorted_images_path,
        crop_width=args.cropped_width,
        crop_height=args.cropped_height,
    )
    log_stage(logger, f"Image cropping completed: {crop_result}")

    ## ======================== modify intrinsic in camera.bin to adjust cropped images =============
    cameras_bin_path = os.path.join(output_path, "sparse", "0", "cameras.bin")
    if not os.path.isfile(cameras_bin_path):
        raise FileNotFoundError(f"COLMAP camera file not found: {cameras_bin_path}")

    log_stage(logger, "Updating sparse camera intrinsics for cropped images ...")
    update_cameras_for_center_crop(
        cameras_bin_path=cameras_bin_path,
        crop_width=args.cropped_width,
        crop_height=args.cropped_height,
        logger=logger,
    )
    logger.info(f"Updated camera intrinsics: {cameras_bin_path}")


## ========================= replace points3D in aligned sparse dir with prior points3D ===========================
if args.pose_prior:
    prior_sparse_path = args.pose_prior
    point_cloud_filenames = ("points3D.txt", "points3D.ply")
    for filename in point_cloud_filenames:
        prior_points_path = os.path.join(prior_sparse_path, filename)
        aligned_points_path = os.path.join(spare_aligned_path, filename)
        if not os.path.isfile(prior_points_path):
            logger.info(f"Prior point-cloud file not found, skipping: {prior_points_path}")
            continue

        shutil.copy2(prior_points_path, aligned_points_path)
        logger.info(
            f"Replaced aligned point-cloud file: {aligned_points_path} "
            f"<- {prior_points_path}"
        )
else:
    logger.info("No prior sparse directory specified; keeping aligned point-cloud files")


# --------------------------
# Remove flexglue descriptor cache
# --------------------------
if os.path.isdir(flexglue_descriptor_dir_path) and os.path.abspath(flexglue_descriptor_dir_path) != os.path.abspath(output_path):
    delete_directory(flexglue_descriptor_dir_path)
    logger.info(f"Removed flexglue descriptor cache directory: {flexglue_descriptor_dir_path}")

# --------------------------
# Timing summary
# --------------------------
total_time = time.time() - start_time
sparse_reconstruction_time = feature_extraction_time + feature_matching_time + mapper_time
pair_match_time = feature_matching_time / matched_image_pairs_num if matched_image_pairs_num > 0 else 0

log_stage(logger, "Done. Timing statistics:")
log_stage(logger, f"  Feature extraction: {int(feature_extraction_time // 60)} min {feature_extraction_time % 60:.2f} s, per image: {feature_extraction_time * 1000 / input_img_num:.1f} ms")
log_stage(logger, f"  Feature matching: {int(feature_matching_time // 60)} min {feature_matching_time % 60:.2f} s")
log_stage(logger, f"  Matched image pairs: {matched_image_pairs_num}")
log_stage(logger, f"  Average time per image pair: {pair_match_time * 1000:.1f} ms")
log_stage(logger, f"  View Grpha Calibrate time: {int(view_graph_calibrate_time // 60)} min {view_graph_calibrate_time % 60:.2f} s")
log_stage(logger, f"  Triangulation time: {int(triangulate_time // 60)} min {triangulate_time % 60:.2f} s")
log_stage(logger, f"  Bundle Adjustment time: {int(ba_time // 60)} min {ba_time % 60:.2f} s")
log_stage(logger, f"  Final Ceres BA time: {int(final_ceres_ba_time // 60)} min {final_ceres_ba_time % 60:.2f} s")
log_stage(logger, f"  Refine time: {int(refine_time // 60)} min {refine_time % 60:.2f} s")
log_stage(logger, f"  Mapper: {int(mapper_time // 60)} min {mapper_time % 60:.2f} s")
log_stage(logger, f"  Sparse reconstruction: {int(sparse_reconstruction_time // 60)} min {sparse_reconstruction_time % 60:.2f} s")
log_stage(logger, f"  Image undistortion: {int(undistort_time // 60)} min {undistort_time % 60:.2f} s")
log_stage(logger, f"  Total time: {int(total_time // 60)} min {total_time % 60:.2f} s")
log_stage(logger, f"  Number of images registered: {registered_images_num} / {input_img_num}")

# ---- cumulative peak memory summary ----
if peak_memory and (peak_memory.get("cpu_mb", 0) > 0 or peak_memory.get("gpu_mb")):
    parts = []
    cpu_mb = peak_memory.get("cpu_mb", 0)
    if cpu_mb > 0:
        parts.append(f"Peak CPU RAM: {cpu_mb:.1f} MB")
    gpu_mb = peak_memory.get("gpu_mb", {})
    if gpu_mb:
        gpu_strs = [f"GPU-{idx}: {used:.1f} MB" for idx, used in sorted(gpu_mb.items())]
        parts.append(f"Peak GPU VRAM: {', '.join(gpu_strs)}")
    if parts:
        logger.info(f"  ** Cumulative peak memory — {' | '.join(parts)} **")
