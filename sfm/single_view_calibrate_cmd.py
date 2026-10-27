def get_single_view_calibrate_cmd(
    colmap_command: str,
    database_path: str,
    images_path: str,
    image_list_path: str = "",
    # project_path: str = "",
    default_random_seed: int = 0,
    # log_target: str = "stderr_and_file",
    # log_path: str = "",
    log_level: int = 0,
    log_severity: int = 0,
    log_color: int = 1,
    calibration_type: str = "ANYCALIB",
    camera_model: str = "",
    num_threads: int = -1,
    use_gpu: int = 1,
    gpu_index: int = -1,
    min_focal_length_ratio: float = 0.1,
    max_focal_length_ratio: float = 10.0,
    max_extra_param: float = 1.0,
    anycalib_model_path: str = (
        "https://github.com/colmap/colmap/releases/download/"
        "models-anycalib-v1.0.0/"
        "anycalib_gen_v1.0.0_322x322.onnx;"
        "anycalib_gen_v1.0.0_322x322.onnx;"
        "a3afb0d236bb5021c6c34dda6dcf5377687d39c541d06b779d420aca2e28e0ff"
    ),
    max_num_iterations: int = 50,
    max_num_points: int = 16384,
    prior_focal_length_weight: float = 0.0,
) -> list:
    command = [colmap_command, "single_view_calibrator"]

    optional_paths = (
        ("--image_list_path", image_list_path),
    )
    for option, value in optional_paths:
        if value:
            command.extend([option, value])

    command.extend([
        "--default_random_seed", str(default_random_seed),
        # "--log_target", log_target,
        "--log_level", str(log_level),
        "--log_severity", str(log_severity),
        "--log_color", str(log_color),
        "--database_path", database_path,
        "--image_path", images_path,
        "--SingleViewCalibration.type", calibration_type,
        "--SingleViewCalibration.num_threads", str(num_threads),
        "--SingleViewCalibration.use_gpu", str(use_gpu),
        "--SingleViewCalibration.gpu_index", str(gpu_index),
        "--SingleViewCalibration.min_focal_length_ratio", str(min_focal_length_ratio),
        "--SingleViewCalibration.max_focal_length_ratio", str(max_focal_length_ratio),
        "--SingleViewCalibration.max_extra_param", str(max_extra_param),
        "--SingleViewCalibration.anycalib_model_path", anycalib_model_path,
        "--SingleViewCalibration.max_num_iterations", str(max_num_iterations),
        "--SingleViewCalibration.max_num_points", str(max_num_points),
        "--SingleViewCalibration.prior_focal_length_weight", str(prior_focal_length_weight),
    ])
    if camera_model:
        command.extend(["--SingleViewCalibration.camera_model", camera_model])

    return command
