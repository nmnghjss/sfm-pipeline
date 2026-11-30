import os
import logging


FLEXGLUE_DESCRIPTOR_MODEL_PATH = "https://github.com/cvg/FlexGlue/releases/download/v0.1/flexglue_descriptor.onnx;flexglue_descriptor.onnx;93fab8a4ccde1b7331640915357d96cff0929ea87134872f37f7b0150d9914ff"
FLEXGLUE_MATCHER_MODEL_PATH = "https://github.com/cvg/FlexGlue/releases/download/v0.1/flexglue_matcher_early_stop.onnx;flexglue_matcher_early_stop.onnx;c86714cd8ffac70c17ee48c346270497e21846831336e12d307390591aa12ea7"
FLEXGLUE_MATCHER_MODEL_PATH_FP16 = "https://github.com/cvg/FlexGlue/releases/download/v0.1/flexglue_matcher_early_stop_fp16.onnx;flexglue_matcher_early_stop_fp16.onnx;01286e692e6396cdfe6eaf5944d3af60752f5043275b338a6419a97efa339e20"


def get_sequential_match_list(
    image_names: list,
    overlap: int = 30,
    output_file: str = None,
    logger: logging.Logger = None,
) -> list:
    """
    Generate sequential image matching pairs with circular overlap.

    This function creates a list of image pairs for sequential matching where:
    - Images are sorted and matched with their neighbors
    - Each image matches with N images before and after it (overlap parameter)
    - For images at the beginning, it loops to match with images at the end
    - For images at the end, it loops to match with images at the beginning

    Args:
        image_names: List of image names (will be sorted)
        overlap: Number of neighboring images to match on each side (default: 30)
        output_file: Optional path to save match list to text file
        logger: Optional logger instance

    Returns:
        List of tuples (image1_name, image2_name) representing match pairs
        Also writes to output_file if provided
    """
    if logger is None:
        logger = logging.getLogger()

    # Sort image names for consistent ordering
    sorted_images = sorted(image_names)
    n_images = len(sorted_images)

    if n_images < 2:
        logger.warning("Not enough images for sequential matching")
        return []

    # Adjust overlap to not exceed available images
    effective_overlap = min(overlap, n_images - 1)

    match_pairs = []
    match_set = set()  # To avoid duplicate pairs

    for i in range(n_images):
        img0 = sorted_images[i]

        # Generate indices for images to match with (before and after)
        # Range: [i - effective_overlap, i + effective_overlap]
        match_indices = []

        # Add images after current image
        for offset in range(1, effective_overlap + 1):
            j = (i + offset) % n_images
            match_indices.append(j)

        # Add images before current image (to complete the circle)
        for offset in range(1, effective_overlap + 1):
            j = (i - offset) % n_images
            if j < i:  # Only add if not already added
                match_indices.append(j)

        # Create match pairs ensuring i < j to avoid duplicates
        for j in match_indices:
            if i != j:
                # Create canonical pair (smaller index first)
                pair_i, pair_j = (i, j) if i < j else (j, i)
                pair_key = (pair_i, pair_j)

                if pair_key not in match_set:
                    match_set.add(pair_key)
                    match_pairs.append((sorted_images[pair_i], sorted_images[pair_j]))

    logger.info(
        f"Generated {len(match_pairs)} sequential match pairs with overlap={effective_overlap}"
    )

    # Write to file if specified
    if output_file:
        try:
            os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
            with open(output_file, "w") as f:
                for img1, img2 in match_pairs:
                    f.write(f"{img1} {img2}\n")
            logger.info(f"Match list saved to: {output_file}")
        except Exception as e:
            logger.error(f"Failed to save match list to {output_file}: {e}")

    return match_pairs


def get_matches_importer_cmd(
    colmap_command: str,
    log_level: int,
    database_path: str,
    matched_images_pairs_path: str,
    feature_match_type: str,
    use_gpu: int = 1,
    max_feature_num_for_match: int = 2048,
    min_num_inliers: int = 30,
    min_inlier_ratio: float = 0.1,
    max_distance=0.7,
    max_ratio=0.5,
    two_view_geometry_max_error: float = 4.0,
    sift_lightglue_match_path: str = "",
    bruteforce_match_path: str = "",
    aliked_lightglue_match_path: str = "",
    loma_match_min_score: float = 0.1,
    loma_match_use_bf16: int = 0,
    b_model_path: str = "",
    b_model_path_bf16: str = "",
    b128_model_path: str = "",
    b128_model_path_bf16: str = "",
    r_model_path: str = "",
    r_model_path_bf16: str = "",
    l_model_path: str = "",
    l_model_path_bf16: str = "",
    g_model_path: str = "",
    g_model_path_bf16: str = "",
):
    matches_importer_cmd = [
        colmap_command, "matches_importer",
        "--log_level", str(log_level),
        "--database_path", database_path,
        "--match_list_path", matched_images_pairs_path,
        "--match_type", "pairs",  # {'pairs', 'raw', 'inliers'}
        "--FeatureMatching.type", feature_match_type,  # UNDEFINED, SIFT, ALIKED_LIGHTGLUE, ALIKED_N32
        "--FeatureMatching.num_threads", "-1",
        "--FeatureMatching.use_gpu", str(use_gpu),
        "--FeatureMatching.gpu_index", "-1",
        "--FeatureMatching.guided_matching", "0",
        "--FeatureMatching.skip_geometric_verification", "0",
        "--FeatureMatching.rig_verification", "0",
        "--FeatureMatching.skip_image_pairs_in_same_frame", "0",
        "--FeatureMatching.max_num_matches", str(max_feature_num_for_match),
        "--SiftMatching.max_ratio", str(max_ratio),  # 0.8
        "--SiftMatching.max_distance", str(max_distance),  # 0.7
        "--SiftMatching.cross_check", "1",
        "--SiftMatching.cpu_brute_force_matcher", "0",
        "--SiftMatching.lightglue_min_score", "0.1",
        "--SiftMatching.lightglue_model_path", sift_lightglue_match_path,
        "--AlikedMatching.brute_force_min_cossim", "0.85",
        "--AlikedMatching.brute_force_max_ratio", "1",
        "--AlikedMatching.brute_force_cross_check", "1",
        "--AlikedMatching.bruteforce_model_path", bruteforce_match_path,
        "--AlikedMatching.lightglue_min_score", "0.1",
        "--AlikedMatching.lightglue_model_path", aliked_lightglue_match_path,
        "--LomaMatching.min_score", str(loma_match_min_score),
        "--LomaMatching.use_bf16", str(loma_match_use_bf16),
        "--LomaMatching.b_model_path", b_model_path,
        "--LomaMatching.b_model_path_bf16", b_model_path_bf16,
        "--LomaMatching.b128_model_path", b128_model_path,
        "--LomaMatching.b128_model_path_bf16", b128_model_path_bf16,
        "--LomaMatching.r_model_path", r_model_path,
        "--LomaMatching.r_model_path_bf16", r_model_path_bf16,
        "--LomaMatching.l_model_path", l_model_path,
        "--LomaMatching.l_model_path_bf16", l_model_path_bf16,
        "--LomaMatching.g_model_path", g_model_path,
        "--LomaMatching.g_model_path_bf16", g_model_path_bf16,
        "--LomaMatching.brute_force_min_cossim", "0.85",
        "--LomaMatching.brute_force_max_ratio", "1",
        "--LomaMatching.brute_force_cross_check", "1",
        "--LomaMatching.brute_force_model_path", bruteforce_match_path,
        "--TwoViewGeometry.min_num_inliers", str(min_num_inliers),  # 15
        "--TwoViewGeometry.multiple_models", "0",
        "--TwoViewGeometry.compute_relative_pose", "0",
        "--TwoViewGeometry.detect_watermark", "1",
        "--TwoViewGeometry.multiple_ignore_watermark", "1",
        "--TwoViewGeometry.watermark_detection_max_error", "4",
        "--TwoViewGeometry.filter_stationary_matches", "0",
        "--TwoViewGeometry.stationary_matches_max_error", "4",
        "--TwoViewGeometry.max_error", str(two_view_geometry_max_error),
        "--TwoViewGeometry.confidence", "0.999",
        "--TwoViewGeometry.max_num_trials", "10000",
        "--TwoViewGeometry.min_inlier_ratio", str(min_inlier_ratio),  # 0.25
        "--TwoViewGeometry.random_seed", "-1",
    ]

    return matches_importer_cmd


def get_sequential_matcher_cmd(
    colmap_command: str,
    log_level: int,
    database_path: str,
    feature_match_type: str,
    use_gpu: int = 1,
    max_feature_num_for_match: int = 8192,
    min_num_inliers: int = 30,
    min_inlier_ratio: float = 0.1,
    max_distance=0.7,
    max_ratio=0.5,
    two_view_geometry_max_error: float = 4.0,
    sift_lightglue_match_path: str = "",
    bruteforce_match_path: str = "",
    aliked_lightglue_match_path: str = "",
    loma_match_min_score: float = 0.1,
    loma_match_use_bf16: int = 0,
    b_model_path: str = "",
    b_model_path_bf16: str = "",
    b128_model_path: str = "",
    b128_model_path_bf16: str = "",
    r_model_path: str = "",
    r_model_path_bf16: str = "",
    l_model_path: str = "",
    l_model_path_bf16: str = "",
    g_model_path: str = "",
    g_model_path_bf16: str = "",
    overlap: int = 10,
    quadratic_overlap: int = 1,
    expand_rig_images: int = 1,
    loop_detection: int = 1,
    loop_detection_period: int = 10,
    loop_detection_num_images: int = 50,
    loop_detection_num_nearest_neighbors: int = 1,
    loop_detection_num_checks: int = 64,
    loop_detection_num_images_after_verification: int = 0,
    loop_detection_max_num_features: int = -1,
    vocab_tree_path: str = "",
    num_threads: int = -1,
):
    sequential_matcher_cmd = [
        colmap_command, "sequential_matcher",
        "--default_random_seed", "0",
        "--log_level", str(log_level),
        "--log_severity", str(log_level),
        "--log_color", "1",
        "--database_path", database_path,
        "--FeatureMatching.type", feature_match_type,  # UNDEFINED, SIFT, ALIKED_LIGHTGLUE, ALIKED_N32
        "--FeatureMatching.num_threads", "-1",
        "--FeatureMatching.use_gpu", str(use_gpu),
        "--FeatureMatching.gpu_index", "-1",
        "--FeatureMatching.guided_matching", "0",
        "--FeatureMatching.skip_geometric_verification", "0",
        "--FeatureMatching.rig_verification", "0",
        "--FeatureMatching.skip_image_pairs_in_same_frame", "0",
        "--FeatureMatching.max_num_matches", str(max_feature_num_for_match),
        "--SiftMatching.max_ratio", str(max_ratio),  # 0.8
        "--SiftMatching.max_distance", str(max_distance),  # 0.7
        "--SiftMatching.cross_check", "1",
        "--SiftMatching.cpu_brute_force_matcher", "0",
        "--SiftMatching.lightglue_min_score", "0.1",
        "--SiftMatching.lightglue_model_path", sift_lightglue_match_path,
        "--AlikedMatching.brute_force_min_cossim", "0.85",  # 0.85
        "--AlikedMatching.brute_force_max_ratio", "1",  # 1
        "--AlikedMatching.brute_force_cross_check", "1",  # 1
        "--AlikedMatching.bruteforce_model_path", bruteforce_match_path,  # (model path)
        "--AlikedMatching.lightglue_min_score", "0.1",  # 0.1
        "--AlikedMatching.lightglue_model_path", aliked_lightglue_match_path,  # (model path)
        "--LomaMatching.min_score", str(loma_match_min_score),  # 0.1
        "--LomaMatching.use_bf16", str(loma_match_use_bf16),  # 0
        "--LomaMatching.b_model_path", b_model_path,  # (model path)
        "--LomaMatching.b_model_path_bf16", b_model_path_bf16,  # (model path)
        "--LomaMatching.b128_model_path", b128_model_path,  # (model path)
        "--LomaMatching.b128_model_path_bf16", b128_model_path_bf16,  # (model path)
        "--LomaMatching.r_model_path", r_model_path,  # (model path)
        "--LomaMatching.r_model_path_bf16", r_model_path_bf16,  # (model path)
        "--LomaMatching.l_model_path", l_model_path,  # (model path)
        "--LomaMatching.l_model_path_bf16", l_model_path_bf16,  # (model path)
        "--LomaMatching.g_model_path", g_model_path,  # (model path)
        "--LomaMatching.g_model_path_bf16", g_model_path_bf16,  # (model path)
        "--LomaMatching.brute_force_min_cossim", "0.85",  # 0.85
        "--LomaMatching.brute_force_max_ratio", "1",  # 1
        "--LomaMatching.brute_force_cross_check", "1",  # 1
        "--LomaMatching.brute_force_model_path", bruteforce_match_path,  # (model path)
        "--TwoViewGeometry.min_num_inliers", str(min_num_inliers),  # 15
        "--TwoViewGeometry.multiple_models", "0",  # 0
        "--TwoViewGeometry.compute_relative_pose", "0",  # 0
        "--TwoViewGeometry.detect_watermark", "0",  # 1
        "--TwoViewGeometry.multiple_ignore_watermark", "1",  # 1
        "--TwoViewGeometry.watermark_detection_max_error", "4",  # 4
        "--TwoViewGeometry.filter_stationary_matches", "0",  # 0
        "--TwoViewGeometry.stationary_matches_max_error", "4",  # 4
        "--TwoViewGeometry.use_degensac", "1",  # 0
        "--TwoViewGeometry.max_error", str(two_view_geometry_max_error),  # 4
        "--TwoViewGeometry.confidence", "0.999",  # 0.999
        "--TwoViewGeometry.max_num_trials", "10000",  # 10000
        "--TwoViewGeometry.min_inlier_ratio", str(min_inlier_ratio),  # 0.25
        "--TwoViewGeometry.random_seed", "-1",  # -1
        "--SequentialMatching.overlap", str(overlap),  # 10
        "--SequentialMatching.quadratic_overlap", str(quadratic_overlap),  # 1
        "--SequentialMatching.expand_rig_images", str(expand_rig_images),  # 1
        "--SequentialMatching.loop_detection", str(loop_detection),  # 0
        "--SequentialMatching.loop_detection_period", str(loop_detection_period),  # 10
        "--SequentialMatching.loop_detection_min_index_distance", str(loop_detection_period),  # 0
        "--SequentialMatching.loop_detection_num_images", str(loop_detection_num_images),  # 50
        "--SequentialMatching.loop_detection_num_nearest_neighbors", str(loop_detection_num_nearest_neighbors),  # 1
        "--SequentialMatching.loop_detection_num_checks", str(loop_detection_num_checks),  # 64
        "--SequentialMatching.loop_detection_num_images_after_verification", str(loop_detection_num_images_after_verification),  # 0
        "--SequentialMatching.loop_detection_max_num_features", str(loop_detection_max_num_features),  # -1
        "--SequentialMatching.vocab_tree_path", vocab_tree_path,  # ""
        "--SequentialMatching.num_threads", str(num_threads),  # -1
    ]

    return sequential_matcher_cmd


def get_exhaustive_matcher_cmd(
    colmap_command: str,
    log_level: int,
    database_path: str,
    feature_match_type: str,
    use_gpu: int,
    max_feature_num_for_match: int,
    min_num_inliers: int,
    min_inlier_ratio: float,
    sift_lightglue_match_path: str,
    bruteforce_match_path: str,
    aliked_lightglue_match_path: str,
    loma_match_min_score: float = 0.1,
    loma_match_use_bf16: int = 0,
    b_model_path: str = "",
    b_model_path_bf16: str = "",
    b128_model_path: str = "",
    b128_model_path_bf16: str = "",
    r_model_path: str = "",
    r_model_path_bf16: str = "",
    l_model_path: str = "",
    l_model_path_bf16: str = "",
    g_model_path: str = "",
    g_model_path_bf16: str = "",
    sift_match_max_distance: float = 0.7,
    sift_match_max_ratio: float = 0.8,
    two_view_geometry_max_error: float = 4.0,
):

    if feature_match_type.lower().startswith("sift"):
        guided_matching = "1"
    else:
        guided_matching = "0"

    exhaustive_matcher_cmd = [
        colmap_command, "exhaustive_matcher",
        "--log_level", str(log_level),  # 0
        "--database_path", database_path,
        "--ExhaustiveMatching.block_size", "200",  # 50
        "--FeatureMatching.type", feature_match_type,  # UNDEFINED, SIFT_BRUTEFORCE, ALIKED_LIGHTGLUE, ALIKED_N32
        # "--FeatureMatching.num_threads", str(args.num_threads),
        "--FeatureMatching.use_gpu", str(use_gpu),
        # "--FeatureMatching.gpu_index", str(args.gpu_index),
        "--FeatureMatching.guided_matching", guided_matching,
        # "--FeatureMatching.skip_geometric_verification", str(args.skip_geometric_verification),
        "--FeatureMatching.rig_verification", "0",
        "--FeatureMatching.skip_image_pairs_in_same_frame", "0",
        "--FeatureMatching.max_num_matches", str(max_feature_num_for_match),
        "--SiftMatching.max_ratio", str(sift_match_max_ratio),  # 0.8
        "--SiftMatching.max_distance", str(sift_match_max_distance),  # 0.7
        "--SiftMatching.cross_check", "1",
        "--SiftMatching.cpu_brute_force_matcher", "0",
        "--SiftMatching.lightglue_min_score", "0.1",
        "--SiftMatching.lightglue_model_path", sift_lightglue_match_path,
        "--AlikedMatching.brute_force_min_cossim", "0.85",
        "--AlikedMatching.brute_force_max_ratio", "1",
        "--AlikedMatching.brute_force_cross_check", "1",
        "--AlikedMatching.bruteforce_model_path", bruteforce_match_path,
        "--AlikedMatching.lightglue_min_score", "0.1",
        "--AlikedMatching.lightglue_model_path", aliked_lightglue_match_path,
        "--LomaMatching.min_score", str(loma_match_min_score),
        "--LomaMatching.use_bf16", str(loma_match_use_bf16),
        "--LomaMatching.b_model_path", b_model_path,
        "--LomaMatching.b_model_path_bf16", b_model_path_bf16,
        "--LomaMatching.b128_model_path", b128_model_path,
        "--LomaMatching.b128_model_path_bf16", b128_model_path_bf16,
        "--LomaMatching.r_model_path", r_model_path,
        "--LomaMatching.r_model_path_bf16", r_model_path_bf16,
        "--LomaMatching.l_model_path", l_model_path,
        "--LomaMatching.l_model_path_bf16", l_model_path_bf16,
        "--LomaMatching.g_model_path", g_model_path,
        "--LomaMatching.g_model_path_bf16", g_model_path_bf16,
        "--LomaMatching.brute_force_min_cossim", "0.85",
        "--LomaMatching.brute_force_max_ratio", "1",
        "--LomaMatching.brute_force_cross_check", "1",
        "--LomaMatching.brute_force_model_path", bruteforce_match_path,
        "--TwoViewGeometry.min_num_inliers", str(min_num_inliers),  # 15
        "--TwoViewGeometry.multiple_models", "0",
        "--TwoViewGeometry.compute_relative_pose", "0",
        "--TwoViewGeometry.detect_watermark", "1",
        "--TwoViewGeometry.multiple_ignore_watermark", "1",
        "--TwoViewGeometry.watermark_detection_max_error", "4",
        "--TwoViewGeometry.filter_stationary_matches", "0",
        "--TwoViewGeometry.stationary_matches_max_error", "4",
        "--TwoViewGeometry.max_error", str(two_view_geometry_max_error),
        "--TwoViewGeometry.confidence", "0.999",
        "--TwoViewGeometry.max_num_trials", "10000",
        "--TwoViewGeometry.min_inlier_ratio", str(min_inlier_ratio),  # 0.25
        "--TwoViewGeometry.random_seed", "-1",
    ]

    return exhaustive_matcher_cmd


def get_vocab_tree_matcher_cmd(
    colmap_command: str,
    log_level: int,
    database_path: str,
    image_path: str,
    feature_match_type: str,
    use_gpu: int,
    vocab_path: str,
    sift_lightglue_match_path: str,
    bruteforce_match_path: str,
    aliked_lightglue_match_path: str,
    aliked_lightglue_tensorrt_engine_path: str,
    aliked_lightglue_min_score: float = 0.2,
    flexglue_filter_threshold: float = 0.1,
    flexglue_max_distance_px: float = 3.0,
    flexglue_min_covisibility: float = 0.5,
    flexglue_early_stop_decay: float = 0.5,
    flexglue_feature_cache_size: int = 128,
    flexglue_descriptor_model_path: str = FLEXGLUE_DESCRIPTOR_MODEL_PATH,
    flexglue_matcher_model_path: str = FLEXGLUE_MATCHER_MODEL_PATH,
    flexglue_matcher_model_path_fp16: str = FLEXGLUE_MATCHER_MODEL_PATH_FP16,
    flexglue_use_fp16: int = 1,
    flexglue_descriptor_engine_path: str = "",    
    flexglue_matcher_engine_path: str = "",
    flexglue_descriptor_dir_path: str = "",
    # flexglue_matcher_engine_staged_manifest_path: str = "",    
    flexglue_num_workers_per_gpu: int = 4,
    flexglue_num_inferences_per_gpu: int = 2,
    loma_match_min_score: float = 0.1,
    loma_match_use_bf16: int = 0,
    b_model_path: str = "",
    b_model_path_bf16: str = "",
    b_engine_path: str = "",
    b128_model_path: str = "",
    b128_model_path_bf16: str = "",
    b128_engine_path: str = "",
    r_model_path: str = "",
    r_model_path_bf16: str = "",
    r_engine_path: str = "",
    l_model_path: str = "",
    l_model_path_bf16: str = "",
    l_engine_path: str = "",
    g_model_path: str = "",
    g_model_path_bf16: str = "",
    g_engine_path: str = "",
    vocab_feature_num: int = 0,
    max_feature_num_for_match: int = 2048,
    max_matches_per_image: int = 150,
    min_matches_per_image: int = 0,
    min_num_inliers: int = 15,
    min_inlier_ratio: float = 0.25,
    sift_match_max_distance: float = 0.7,
    sift_match_max_ratio: float = 0.5,
    two_view_geometry_max_error: float = 4.0,
):

    if feature_match_type.lower().startswith("sift"):
        guided_matching = "0"
    else:
        guided_matching = "0"
    vocab_tree_matcher_cmd = [
        colmap_command, "vocab_tree_matcher",
        "--log_level", str(log_level),
        "--database_path", database_path,
        "--FeatureMatching.use_gpu", str(use_gpu),
        "--FeatureMatching.gpu_index", "-1",
        "--FeatureMatching.type", feature_match_type,
        "--FeatureMatching.num_threads", "-1",
        "--FeatureMatching.guided_matching", guided_matching,
        "--FeatureMatching.skip_geometric_verification", "0",
        "--FeatureMatching.rig_verification", "0",
        "--FeatureMatching.skip_image_pairs_in_same_frame", "0",
        "--FeatureMatching.max_num_matches", str(max_feature_num_for_match),
        "--SiftMatching.max_ratio", str(sift_match_max_ratio),
        "--SiftMatching.max_distance", str(sift_match_max_distance),
        "--SiftMatching.cross_check", "1",
        "--SiftMatching.cpu_brute_force_matcher", "0",
        "--SiftMatching.lightglue_min_score", "0.1",
        "--SiftMatching.lightglue_model_path", sift_lightglue_match_path,
        "--AlikedMatching.brute_force_min_cossim", "0.85",
        "--AlikedMatching.brute_force_max_ratio", "1",
        "--AlikedMatching.brute_force_cross_check", "1",
        "--AlikedMatching.bruteforce_model_path", bruteforce_match_path,
        "--AlikedMatching.lightglue_min_score", str(aliked_lightglue_min_score),
        "--AlikedMatching.lightglue_model_path", aliked_lightglue_match_path,
        "--AlikedMatching.lightglue_tensorrt_engine_path", aliked_lightglue_tensorrt_engine_path,
        "--AlikedMatching.lightglue_tensorrt_min_score", str(aliked_lightglue_min_score),
        "--LomaMatching.min_score", str(loma_match_min_score),
        "--LomaMatching.use_bf16", str(loma_match_use_bf16),
        "--LomaMatching.b_model_path", b_model_path,        
        "--LomaMatching.b_model_path_bf16", b_model_path_bf16,
        "--LomaMatching.b_engine_path", b_engine_path,
        "--LomaMatching.b128_model_path", b128_model_path,
        "--LomaMatching.b128_model_path_bf16", b128_model_path_bf16,
        "--LomaMatching.b128_engine_path", b128_engine_path,
        "--LomaMatching.r_model_path", r_model_path,
        "--LomaMatching.r_model_path_bf16", r_model_path_bf16,
        "--LomaMatching.r_engine_path", r_engine_path,
        "--LomaMatching.l_model_path", l_model_path,
        "--LomaMatching.l_model_path_bf16", l_model_path_bf16,
        "--LomaMatching.l_engine_path", l_engine_path,
        "--LomaMatching.g_model_path", g_model_path,
        "--LomaMatching.g_model_path_bf16", g_model_path_bf16,
        "--LomaMatching.g_engine_path", g_engine_path,
        "--LomaMatching.brute_force_min_cossim", "0.85",
        "--LomaMatching.brute_force_max_ratio", "1",
        "--LomaMatching.brute_force_cross_check", "1",
        "--LomaMatching.brute_force_model_path", bruteforce_match_path,
        "--FlexGlueMatching.image_path", image_path,
        "--FlexGlueMatching.filter_threshold", str(flexglue_filter_threshold),
        "--FlexGlueMatching.max_distance_px", str(flexglue_max_distance_px),
        "--FlexGlueMatching.min_covisibility", str(flexglue_min_covisibility),
        "--FlexGlueMatching.early_stop_decay", str(flexglue_early_stop_decay),
        "--FlexGlueMatching.feature_cache_size", str(flexglue_feature_cache_size),
        "--FlexGlueMatching.descriptor_model_path", flexglue_descriptor_model_path,
        "--FlexGlueMatching.descriptor_engine_path", flexglue_descriptor_engine_path,
        "--FlexGlueMatching.matcher_model_path", flexglue_matcher_model_path,
        "--FlexGlueMatching.matcher_model_path_fp16", flexglue_matcher_model_path_fp16,  
        "--FlexGlueMatching.matcher_engine_path", flexglue_matcher_engine_path,    
        "--FlexGlueMatching.dense_features_dir", flexglue_descriptor_dir_path,      
        "--FlexGlueMatching.use_fp16", str(flexglue_use_fp16),
        "--FlexGlueMatching.num_workers_per_gpu", str(flexglue_num_workers_per_gpu),
        "--FlexGlueMatching.num_inferences_per_gpu", str(flexglue_num_inferences_per_gpu),
        "--TwoViewGeometry.min_num_inliers", str(min_num_inliers),  # 15
        "--TwoViewGeometry.multiple_models", "0",
        "--TwoViewGeometry.compute_relative_pose", "0",
        "--TwoViewGeometry.detect_watermark", "0",
        "--TwoViewGeometry.multiple_ignore_watermark", "1",
        "--TwoViewGeometry.watermark_detection_max_error", "4",
        "--TwoViewGeometry.filter_stationary_matches", "0",
        "--TwoViewGeometry.stationary_matches_max_error", "4",
        "--TwoViewGeometry.max_error", str(two_view_geometry_max_error),
        "--TwoViewGeometry.confidence", "0.9999",
        "--TwoViewGeometry.max_num_trials", "10000",
        "--TwoViewGeometry.min_inlier_ratio", str(min_inlier_ratio),  # 0.25
        "--TwoViewGeometry.random_seed", "-1",
        "--VocabTreeMatching.num_images", str(max_matches_per_image),  # 100
        "--VocabTreeMatching.num_nearest_neighbors", "5",  # 5
        "--VocabTreeMatching.num_checks", "64",
        "--VocabTreeMatching.num_images_after_verification", str(min_matches_per_image),  # 0
        "--VocabTreeMatching.max_num_features", str(vocab_feature_num),
        "--VocabTreeMatching.vocab_tree_path", vocab_path,
        # "--VocabTreeMatching.match_list_path", match_list_path,
        "--VocabTreeMatching.num_threads", "-1",
    ]

    return vocab_tree_matcher_cmd


def get_vocab_tree_retriever_cmd(
    colmap_command: str,
    log_level: int,
    database_path: str,
    vocab_path: str,
    output_pairs_path: str = "",
    vocab_feature_num: int = 0,
    max_matches_per_image: int = 100,
    min_matches_per_image: int = 0,
):
    vocab_tree_retriever_cmd = [
        colmap_command, "vocab_tree_retriever",
        "--log_level", str(log_level),
        "--database_path", database_path,
        "--vocab_tree_path", vocab_path,    
        "--output_pairs_path", output_pairs_path,
        "--num_images", str(max_matches_per_image),  # 100
        "--num_neighbors", "5",  # 5
        "--num_checks", "64",
        "--num_images_after_verification", str(min_matches_per_image),  # 0
        "--max_num_features", str(vocab_feature_num),   
        # "--match_list_path", match_list_path,
        "--num_threads", "-1",
    ]

    return vocab_tree_retriever_cmd

def get_spatial_matcher_cmd(
    colmap_command: str,
    log_level: int,
    database_path: str,
    feature_match_type: str,
    use_gpu: int,
    sift_lightglue_match_path: str,
    bruteforce_match_path: str,
    aliked_lightglue_match_path: str,
    loma_match_min_score: float = 0.1,
    loma_match_use_bf16: int = 0,
    b_model_path: str = "",
    b_model_path_bf16: str = "",
    b128_model_path: str = "",
    b128_model_path_bf16: str = "",
    r_model_path: str = "",
    r_model_path_bf16: str = "",
    l_model_path: str = "",
    l_model_path_bf16: str = "",
    g_model_path: str = "",
    g_model_path_bf16: str = "",
    max_feature_num_for_match: int = 2048,
    min_num_inliers: int = 15,
    min_inlier_ratio: float = 0.25,
    sift_match_max_distance: float = 0.7,
    sift_match_max_ratio: float = 0.5,
    two_view_geometry_max_error: float = 4.0,
    ignore_z: int = 1,
    max_num_neighbors: int = 300,
    min_num_neighbors: int = 50,
    farest_image_distance: float = 100,
):

    if feature_match_type.lower().startswith("sift"):
        guided_matching = "1"
    else:
        guided_matching = "0"
    spatial_matcher_cmd = [
        colmap_command, "spatial_matcher",
        "--log_level", str(log_level),
        "--database_path", database_path,
        "--FeatureMatching.use_gpu", str(use_gpu),
        "--FeatureMatching.gpu_index", "-1",
        "--FeatureMatching.type", feature_match_type,
        "--FeatureMatching.num_threads", "-1",
        "--FeatureMatching.guided_matching", guided_matching,
        "--FeatureMatching.skip_geometric_verification", "0",
        "--FeatureMatching.rig_verification", "0",
        "--FeatureMatching.skip_image_pairs_in_same_frame", "0",
        "--FeatureMatching.max_num_matches", str(max_feature_num_for_match),
        "--SiftMatching.max_ratio", str(sift_match_max_ratio),
        "--SiftMatching.max_distance", str(sift_match_max_distance),
        "--SiftMatching.cross_check", "1",
        "--SiftMatching.cpu_brute_force_matcher", "0",
        "--SiftMatching.lightglue_min_score", "0.1",
        "--SiftMatching.lightglue_model_path", sift_lightglue_match_path,
        "--AlikedMatching.brute_force_min_cossim", "0.85",
        "--AlikedMatching.brute_force_max_ratio", "1",
        "--AlikedMatching.brute_force_cross_check", "1",
        "--AlikedMatching.bruteforce_model_path", bruteforce_match_path,
        "--AlikedMatching.lightglue_min_score", "0.1",
        "--AlikedMatching.lightglue_model_path", aliked_lightglue_match_path,
        "--LomaMatching.min_score", str(loma_match_min_score),
        "--LomaMatching.use_bf16", str(loma_match_use_bf16),
        "--LomaMatching.b_model_path", b_model_path,
        "--LomaMatching.b_model_path_bf16", b_model_path_bf16,
        "--LomaMatching.b128_model_path", b128_model_path,
        "--LomaMatching.b128_model_path_bf16", b128_model_path_bf16,
        "--LomaMatching.r_model_path", r_model_path,
        "--LomaMatching.r_model_path_bf16", r_model_path_bf16,
        "--LomaMatching.l_model_path", l_model_path,
        "--LomaMatching.l_model_path_bf16", l_model_path_bf16,
        "--LomaMatching.g_model_path", g_model_path,
        "--LomaMatching.g_model_path_bf16", g_model_path_bf16,
        "--LomaMatching.brute_force_min_cossim", "0.85",
        "--LomaMatching.brute_force_max_ratio", "1",
        "--LomaMatching.brute_force_cross_check", "1",
        "--LomaMatching.brute_force_model_path", bruteforce_match_path,
        "--TwoViewGeometry.min_num_inliers", str(min_num_inliers),  # 15
        "--TwoViewGeometry.multiple_models", "0",
        "--TwoViewGeometry.compute_relative_pose", "0",
        "--TwoViewGeometry.detect_watermark", "1",
        "--TwoViewGeometry.multiple_ignore_watermark", "1",
        "--TwoViewGeometry.watermark_detection_max_error", "4",
        "--TwoViewGeometry.filter_stationary_matches", "0",
        "--TwoViewGeometry.stationary_matches_max_error", "4",
        "--TwoViewGeometry.max_error", str(two_view_geometry_max_error),
        "--TwoViewGeometry.confidence", "0.999",
        "--TwoViewGeometry.max_num_trials", "10000",
        "--TwoViewGeometry.min_inlier_ratio", str(min_inlier_ratio),
        "--TwoViewGeometry.random_seed", "-1",
        "--SpatialMatching.ignore_z", str(ignore_z),
        "--SpatialMatching.max_num_neighbors", str(max_num_neighbors),
        "--SpatialMatching.min_num_neighbors", str(min_num_neighbors),
        "--SpatialMatching.max_distance", str(farest_image_distance),
    ]
    return spatial_matcher_cmd
