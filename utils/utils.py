
import ctypes
import sys
import os
import subprocess
import logging
import time
import threading
from typing import Optional, Tuple, Dict
import shutil
from typing import List


# ---------------------------------------------------------------------------
#  Logging: "stage" level (between INFO and WARNING) for key pipeline nodes
# ---------------------------------------------------------------------------
STAGE_LOG_LEVEL = 25
logging.addLevelName(STAGE_LOG_LEVEL, "STAGE")

# Maps the --log_detail choice to the minimum level written to console and file.
LOG_DETAIL_LEVELS = {
    "stage": STAGE_LOG_LEVEL,   # only key pipeline milestones + warnings/errors
    "info": logging.INFO,       # full INFO output, including subprocess output
    "debug": logging.DEBUG,
}


def log_stage(logger: logging.Logger, message: str, *args) -> None:
    """Log a key pipeline milestone that stays visible in ``stage`` detail mode."""
    logger.log(STAGE_LOG_LEVEL, message, *args)


def describe_command(cmd: list) -> str:
    """Short ``<executable> <subcommand>`` label used for stage-level logging."""
    parts = [os.path.basename(str(cmd[0]))]
    if len(cmd) > 1 and not str(cmd[1]).startswith("-"):
        parts.append(str(cmd[1]))
    return " ".join(parts)


# ---------------------------------------------------------------------------
#  GPU memory monitoring – multi-fallback: pynvml → nvidia-smi
# ---------------------------------------------------------------------------
_GPU_MONITOR_AVAILABLE = False
_GPU_MONITOR_METHOD = ""

# Method 1: pynvml (most detailed)
try:
    import pynvml
    pynvml.nvmlInit()
    _GPU_MONITOR_AVAILABLE = True
    _GPU_MONITOR_METHOD = "pynvml"
except Exception:
    pass

def _get_gpu_memory_usage() -> Dict[int, Tuple[int, int]]:
    """Return {gpu_index: (used_bytes, total_bytes)} for each NVIDIA GPU.
    Returns an empty dict if no GPU monitoring method is available or fails.
    Tries: pynvml → nvidia-smi subprocess.
    """
    result: Dict[int, Tuple[int, int]] = {}

    if not _GPU_MONITOR_AVAILABLE:
        return result

    # ---- pynvml ----
    if _GPU_MONITOR_METHOD == "pynvml":
        try:
            device_count = pynvml.nvmlDeviceGetCount()
            for i in range(device_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                result[i] = (info.used, info.total)
            return result
        except Exception:
            # Fall through to nvidia-smi
            pass

    # ---- nvidia-smi (last resort) ----
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        )
        for line in output.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3:
                idx = int(parts[0])
                used_mib = float(parts[1])
                total_mib = float(parts[2])
                result[idx] = (int(used_mib * 1024 * 1024), int(total_mib * 1024 * 1024))
    except Exception:
        pass

    return result


# ---------------------------------------------------------------------------
#  Memory Monitor – polls CPU/GPU memory of a process tree in a background thread
# ---------------------------------------------------------------------------
_PROCESS_MONITOR_AVAILABLE = False
try:
    import psutil
    _PROCESS_MONITOR_AVAILABLE = True
except Exception:
    pass


class MemoryMonitor:
    """Poll CPU RAM and GPU VRAM usage of a process tree at a fixed interval."""

    def __init__(self, pid: int, interval: float = 0.5):
        """
        Parameters
        ----------
        pid : int
            Root process ID to monitor.
        interval : float
            Polling interval in seconds.
        """
        self._pid = pid
        self._interval = interval
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Peak values
        self.peak_cpu_bytes: int = 0
        self.peak_gpu_bytes: Dict[int, int] = {}  # gpu_index -> peak used bytes
        self._lock = threading.Lock()

    @property
    def peak_cpu_mb(self) -> float:
        return self.peak_cpu_bytes / (1024 * 1024)

    @property
    def peak_gpu_mb(self) -> Dict[int, float]:
        return {idx: used / (1024 * 1024) for idx, used in self.peak_gpu_bytes.items()}

    def start(self):
        """Start background monitoring thread."""
        if not _PROCESS_MONITOR_AVAILABLE and not _GPU_MONITOR_AVAILABLE:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        """Signal the monitoring thread to stop and wait for it."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def _run(self):
        """Background loop: poll memory until stopped."""
        while not self._stop_event.is_set():
            try:
                # --- CPU memory (process tree) ---
                try:
                    proc = psutil.Process(self._pid)
                    # Include all children
                    total_rss = proc.memory_info().rss
                    for child in proc.children(recursive=True):
                        try:
                            total_rss += child.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                    with self._lock:
                        if total_rss > self.peak_cpu_bytes:
                            self.peak_cpu_bytes = total_rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass

                # --- GPU memory (whole system – the COLMAP process is the main user) ---
                gpu_info = _get_gpu_memory_usage()
                with self._lock:
                    for idx, (used, total) in gpu_info.items():
                        prev = self.peak_gpu_bytes.get(idx, 0)
                        if used > prev:
                            self.peak_gpu_bytes[idx] = used

            except Exception:
                pass

            self._stop_event.wait(self._interval)

    def summary(self) -> str:
        """Return a human-readable summary string."""
        parts = []
        if self.peak_cpu_bytes > 0:
            parts.append(f"Peak CPU RAM: {self.peak_cpu_mb:.1f} MB")
        if self.peak_gpu_bytes:
            gpu_strs = []
            for idx in sorted(self.peak_gpu_bytes.keys()):
                gpu_strs.append(f"GPU-{idx}: {self.peak_gpu_mb[idx]:.1f} MB")
            parts.append(f"Peak GPU VRAM: {', '.join(gpu_strs)}")
        return " | ".join(parts) if parts else "(memory monitoring unavailable)"


def check_operating_system():
    """
    判断当前操作系统类型（Windows/Linux）
    返回值：字符串 'Windows' 或 'Linux' 或 'Unknown'
    """
    # 方法1：使用 sys.platform（推荐）
    platform = sys.platform
    print(f"sys.platform: {platform}")
    
    if platform.startswith('win'):
        os_type = 'Windows'
    elif platform in ('linux', 'linux2'):  # linux2 是 Python2 的返回值，linux 是 Python3 的返回值
        os_type = 'Linux'
    else:
        os_type = 'Unknown'

    return os_type



def gpu_architecture():
    """The compute capability of the build GPU, as an engine directory name.

    A TensorRT plan only loads on the SM architecture it was built for, so the
    engines of a model directory are kept apart by it. `nvidia-smi` reports the
    capability as `8.9` for an RTX 4090, which CUDA and TensorRT call `sm_89`;
    `--arch` covers a machine where the query does not work.
    """
    command = [
        "nvidia-smi",
        "--query-gpu=compute_cap",
        "--format=csv,noheader",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError:
        result = None
    values = []
    if result is not None and result.returncode == 0:
        values = [line.strip() for line in result.stdout.splitlines()]
        values = [value for value in values if value]
    if not values:
        if result is None:
            detail = "nvidia-smi not found"
        else:
            detail = result.stderr.strip() or "no output"
        raise SystemExit(
            f"cannot read the GPU architecture ({detail}); pass --arch"
        )
    major, _, minor = values[0].partition(".")
    if not (major.isdigit() and minor.isdigit()):
        raise SystemExit(
            f"unexpected compute capability {values[0]!r}; pass --arch"
        )
    return f"sm_{major}{minor}"


def run_subprocess(
    cmd: list,
    logger: Optional[logging.Logger] = None,
    monitor_memory: bool = False,
    peak_memory: Optional[Dict] = None,
) -> int:
    """
    Run a subprocess command, print stdout/stderr in real-time and save to log file.
    Windows compatible. Uses the provided logger (per-folder) if given.

    Parameters
    ----------
    cmd : list
        Command and arguments as a list.
    logger : logging.Logger, optional
        Logger to use.  Falls back to a default "sfm" logger.
    monitor_memory : bool
        If True, track peak CPU RAM and GPU VRAM usage of the process tree
        and log a summary when the process exits.  Requires psutil (CPU).
        GPU monitoring tries: pynvml → nvidia-smi.
    peak_memory : dict, optional
        If provided, this dict is updated with the cumulative peak memory
        across multiple calls.  Keys: 'cpu_mb' (float), 'gpu_mb' (dict[int, float]).

    Returns:
        0 if the command succeeded, -1 if it failed or crashed.
    """
    if logger is None:
        logger = logging.getLogger("sfm")

    # Check if the logger has any StreamHandler attached (robust check)
    has_stream_handler = any(
        isinstance(h, logging.StreamHandler)
        for h in logger.handlers
    )

    # Key-node markers: the short command label and its duration stay visible in
    # "stage" detail mode; the full command line is kept for "info" mode.
    stage_start = time.time()
    stage_label = describe_command(cmd)
    logger.info(f"Running: {subprocess.list2cmdline([str(part) for part in cmd])}")
    log_stage(logger, f"Running: {stage_label}")

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,  # line-buffered
            shell=False  # Windows, using list command
        )
    except Exception as e:
        logger.error(f"Error: Failed to start process: {e}")
        return -1

    # ---- optional memory monitoring ----
    mem_monitor: Optional[MemoryMonitor] = None
    if monitor_memory:
        mem_monitor = MemoryMonitor(pid=process.pid, interval=0.5)
        mem_monitor.start()
        if not _PROCESS_MONITOR_AVAILABLE:
            logger.warning(
                "Memory monitoring: psutil not installed (CPU RAM unavailable). "
                "Install with: pip install psutil"
            )
        if _GPU_MONITOR_AVAILABLE:
            logger.info(f"Memory monitoring: GPU VRAM via {_GPU_MONITOR_METHOD}")
        else:
            logger.warning(
                "Memory monitoring: no GPU method available (VRAM unavailable). "
                "Install nvidia-ml-py (pip install nvidia-ml-py) or ensure nvidia-smi is available."
            )

    # Real-time printing and logging
    try:
        for line in process.stdout:
            line = line.rstrip()
            if line:
                if has_stream_handler:
                    logger.info(line)
                else:
                    print(line, flush=True)
                    logger.info(line)
    except Exception as e:
        logger.error(f"Error reading process output: {e}")
        try:
            process.kill()
        except Exception:
            logger.error("Error: Failed to kill process after output read error.")
            pass
        if mem_monitor is not None:
            mem_monitor.stop()
        return -1

    process.wait()
    elapsed_time = time.time() - stage_start

    # ---- report & accumulate memory usage ----
    if mem_monitor is not None:
        mem_monitor.stop()
        summary = mem_monitor.summary()
        if summary:
            logger.info(f"Memory usage — {summary}")

        # Update cumulative peak accumulator
        if peak_memory is not None:
            peak_memory.setdefault("cpu_mb", 0.0)
            peak_memory.setdefault("gpu_mb", {})
            if mem_monitor.peak_cpu_mb > peak_memory["cpu_mb"]:
                peak_memory["cpu_mb"] = mem_monitor.peak_cpu_mb
            for idx, used_mb in mem_monitor.peak_gpu_mb.items():
                prev = peak_memory["gpu_mb"].get(idx, 0.0)
                if used_mb > prev:
                    peak_memory["gpu_mb"][idx] = used_mb

    if process.returncode != 0:
        logger.error(f"Command failed with exit code {process.returncode} after {elapsed_time:.2f} s.")
        return -1
    else:
        log_stage(logger, f"Done: {stage_label} ({elapsed_time:.2f} s)")
        return 0


def configure_logger(output_path: str, level: int, logger_name: Optional[str] = None) -> logging.Logger:
    """Create or reconfigure a named logger for each run to avoid duplicate handlers.

    If logger_name is provided, a distinct logger will be used for that data folder, enabling
    separate log files and isolation between iterations.
    """
    if logger_name is None:
        logger_name = "sfm"

    # Normalize level: if user passed 0 or invalid small number, default to INFO
    if level <= 0:
        level = logging.INFO
    else:
        level = int(level)

    logger = logging.getLogger(logger_name)
    # Remove existing handlers to avoid duplicate logs when reconfiguring
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    logger.setLevel(level)
    logger.propagate = False

    log_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    # Console handler -> explicitly send to stdout so it appears in terminal
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(log_formatter)
    logger.addHandler(ch)

    # File handler (overwrite per run)
    os.makedirs(output_path, exist_ok=True)
    log_file = os.path.join(output_path, "run-sfm.log")
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(log_formatter)
    logger.addHandler(fh)

    # Emit a small verification message (both print and logger) so terminal visibility can be tested
    print(f"[sfm] Logger '{logger_name}' configured for '{output_path}' (level={level})", flush=True)
    logger.info(f"Logger '{logger_name}' configured (level={level}) for '{output_path}'")

    return logger


def get_subfolders(parent_dir: str) -> list:
    """Return a list of subfolder paths in the given parent directory."""
    if not os.path.isdir(parent_dir):
        raise ValueError(f"Path not found or not a directory: {parent_dir}")
    subfolders = []
    for name in os.listdir(parent_dir):
        sub_path = os.path.join(parent_dir, name)
        if os.path.isdir(sub_path):
            subfolders.append(sub_path)
    return subfolders

def get_subfolders_names(parent_dir: str) -> list:
    """Return a list of subfolder names in the given parent directory."""
    if not os.path.isdir(parent_dir):
        raise ValueError(f"Path not found or not a directory: {parent_dir}")
    subfolders = []
    for name in os.listdir(parent_dir):
        sub_path = os.path.join(parent_dir, name)
        if os.path.isdir(sub_path):
            subfolders.append(name)
    return subfolders


def get_largest_subfolder(parent_dir: str) -> Optional[str]:
    """Return the subfolder with the largest total file size."""
    if not os.path.isdir(parent_dir):
        raise ValueError(f"Path not found or not a directory: {parent_dir}")
    max_size = -1
    largest_subfolder = parent_dir
    for name in os.listdir(parent_dir):
        sub_path = os.path.join(parent_dir, name)
        if not os.path.isdir(sub_path):
            continue
        total_size = 0
        for root, _, files in os.walk(sub_path):
            for file in files:
                try:
                    total_size += os.path.getsize(os.path.join(root, file))
                except OSError:
                    pass
        if total_size > max_size:
            max_size = total_size
            largest_subfolder = sub_path
    return largest_subfolder


def count_images_in_dir(folder_path: str) -> tuple:
    """
    统计指定文件夹路径下的图像文件数量（仅当前文件夹，不包含子文件夹）
    """
    # 定义常见的图像文件扩展名（转小写，方便统一判断）
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif', '.webp'}

    image_count = 0
    images_list = []
    all_files_num = 0
    if not os.path.exists(folder_path):
        print(f"错误：文件夹路径 '{folder_path}' 不存在！")
        return 0, 0, []
    if not os.path.isdir(folder_path):
        print(f"错误：'{folder_path}' 不是一个有效的文件夹路径！")
        return 0, 0, []

    # 遍历文件夹中的所有文件
    for file_name in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file_name)
        all_files_num += 1
        if os.path.isfile(file_path):
            file_ext = os.path.splitext(file_name)[1].lower()
            if file_ext in image_extensions:
                image_count += 1
                images_list.append(file_path)

    return image_count, all_files_num, images_list



def count_images_in_dir_recursive(root_dir, image_extensions=None):
    if image_extensions is None:
        image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff', '.tif','.webp'}

    from pathlib import Path
    root = Path(root_dir)
    # 转为小写便于比较
    image_extensions = {ext.lower() for ext in image_extensions}
    
    count = 0
    images_list = []
    for file in root.rglob('*'):
        if file.is_file() and file.suffix.lower() in image_extensions:
            count += 1
            images_list.append(file)
    return count, images_list


def clear_folder(folder_path):
    """
    清空指定文件夹内的所有内容（包括文件和子文件夹）
    
    Args:
        folder_path (str): 目标文件夹的路径
        
    Raises:
        FileNotFoundError: 如果指定的文件夹路径不存在
        PermissionError: 如果没有操作该文件夹的权限
    """
    # 检查文件夹是否存在
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"文件夹不存在: {folder_path}")
    
    # 检查是否是文件夹（而非文件）
    if not os.path.isdir(folder_path):
        raise NotADirectoryError(f"{folder_path} 不是一个有效的文件夹")
    
    # 遍历文件夹内的所有内容
    for item_name in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item_name)
        
        try:
            # 如果是文件或符号链接，直接删除
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.unlink(item_path)
                print(f"已删除文件: {item_path}")
            # 如果是文件夹，递归删除
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)
                print(f"已删除文件夹及其内容: {item_path}")
        except Exception as e:
            print(f"删除 {item_path} 时出错: {e}")


def delete_directory(path):
    """递归删除目录及其所有内容"""
    try:
        if os.path.exists(path):
            shutil.rmtree(path)
            return True
        else:
            return False
    except Exception as e:
        return False


def delete_file(path):
    """删除单个文件"""
    try:
        if os.path.exists(path):
            os.remove(path)
            return True
        else:
            return False
    except Exception as e:
        return False

def copy_file(src, dst):
    try:
        shutil.copy2(src, dst)  # copy2会保留元数据（修改时间等）
        return True
    except Exception as e:
        return False
    

def get_first_level_subdirs(parent_dir: str) -> List[str]:
    """
    获取指定目录下的第一级子目录（不递归）

    返回的是完整路径列表
    """
    subdirs = []

    with os.scandir(parent_dir) as it:
        for entry in it:
            if entry.is_dir():
                subdirs.append(entry.path)

    return subdirs

def count_image_files(folder_path: str) -> int:
    """
    统计指定文件夹路径下的图像文件数量（仅当前文件夹，不包含子文件夹）
    """
    # 定义常见的图像文件扩展名（转小写，方便统一判断）
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif', '.webp'}

    image_count = 0

    if not os.path.exists(folder_path):
        print(f"错误：文件夹路径 '{folder_path}' 不存在！")
        return 0
    if not os.path.isdir(folder_path):
        print(f"错误：'{folder_path}' 不是一个有效的文件夹路径！")
        return 0

    # 遍历文件夹中的所有文件
    for file_name in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file_name)
        if os.path.isfile(file_path):
            file_ext = os.path.splitext(file_name)[1].lower()
            if file_ext in image_extensions:
                image_count += 1

    return image_count


def find_directories_by_name(root_folder, target_name):
    """
    递归搜索指定目录下所有名为 target_name 的子目录。
    
    Args:
        root_folder (str): 起始搜索的根目录路径
        target_name (str): 要寻找的目录名称（例如 "images" 或 "output"）
        
    Returns:
        list: 包含所有匹配目录绝对路径的列表
    """
    matched_directories = []

    # os.walk 会生成三元组 (当前路径, 当前路径下的子目录列表, 当前路径下的文件列表)
    for root, dirs, files in os.walk(root_folder):
        # 我们在 dirs 列表中寻找匹配的名称
        if target_name in dirs:
            # 拼接出完整的绝对路径
            full_path = os.path.abspath(os.path.join(root, target_name))
            print(f"find directory: {full_path}")
            matched_directories.append(full_path)
            
            # 优化提示：
            # 如果你确定 target_name 目录下面不会再有同名的子目录，
            # 可以通过修改 dirs 来阻止 os.walk 继续深入这个分支，提高效率：
            # dirs.remove(target_name) 

    return matched_directories


def move_folder(source_dir: str, target_parent_dir: str) -> bool:
    """
    将源文件夹移动到指定的目标父文件夹中
    
    Args:
        source_dir: 源文件夹的路径（绝对/相对路径均可）
        target_parent_dir: 目标父文件夹的路径（源文件夹会被移动到这个文件夹下）
    
    Returns:
        bool: 移动成功返回True，失败返回False
    
    Raises:
        无（内部捕获所有常见异常并打印提示，返回False）
    """
    # 1. 规范化路径（处理末尾斜杠、相对路径等问题）
    source_dir = os.path.abspath(source_dir)
    target_parent_dir = os.path.abspath(target_parent_dir)
    
    # 2. 获取源文件夹的名称（用于拼接最终目标路径）
    source_folder_name = os.path.basename(source_dir)
    # 最终目标路径：目标父文件夹 + 源文件夹名
    final_target_dir = os.path.join(target_parent_dir, source_folder_name)
    
    try:
        # 3. 校验源目录是否存在且是文件夹
        if not os.path.exists(source_dir):
            print(f"错误：源文件夹 '{source_dir}' 不存在！")
            return False
        if not os.path.isdir(source_dir):
            print(f"错误：'{source_dir}' 不是一个文件夹！")
            return False
        
        # 4. 校验目标父目录是否存在，不存在则创建
        if not os.path.exists(target_parent_dir):
            print(f"目标父文件夹 '{target_parent_dir}' 不存在，正在创建...")
            os.makedirs(target_parent_dir, exist_ok=True)  # exist_ok=True 避免重复创建报错
        
        # 5. 检查目标路径是否已存在（避免覆盖）
        if os.path.exists(final_target_dir):
            print(f"错误：目标路径 '{final_target_dir}' 已存在，无法移动（避免覆盖）！")
            return False
        
        # 6. 执行文件夹移动（核心操作）
        shutil.move(source_dir, target_parent_dir)
        print(f"成功！文件夹已从 '{source_dir}' 移动到 '{final_target_dir}'")
        return True
    
    except PermissionError:
        print(f"错误：权限不足，无法移动文件夹 '{source_dir}'！")
        return False
    except Exception as e:
        print(f"移动失败：未知错误 - {str(e)}")
        return False
    

# Helper function to convert Chinese paths to short paths on Windows
def get_short_path_name(long_path):
    """
    Convert a long path to its short (8.3) path format on Windows.
    This helps handle paths with non-ASCII characters (like Chinese).
    
    Args:
        long_path: The long path to convert
        
    Returns:
        Short path if on Windows, original path otherwise
    """
    if sys.platform != 'win32':
        return long_path
    
    try:
        buffer = ctypes.create_unicode_buffer(260)
        if ctypes.windll.kernel32.GetShortPathNameW(long_path, buffer, len(buffer)):
            short_path = buffer.value
            logger.debug(f"Converted path: {long_path} -> {short_path}")
            return short_path
    except Exception as e:
        logger.warning(f"Failed to convert path to short format: {e}")
    
    return long_path  # Fallback to the original path if conversion fails


def move_files(input_dir: str, output_dir: str, overwrite: bool = False, logger: Optional[logging.Logger] = None) -> None:
    """
    将 input_dir 文件夹下的所有文件移动到 output_dir（仅顶层文件，不包含子文件夹）。
    :param input_dir: 源文件夹路径
    :param output_dir: 目标文件夹路径
    :param overwrite: 目标存在同名文件时是否覆盖（默认 False，跳过）
    """
    if logger is None:
        logger = logging.getLogger("file mover")

    # 1. 校验源路径
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"输入文件夹不存在: {input_dir}")

    # 2. 自动创建目标文件夹（含缺失的父目录）
    os.makedirs(output_dir, exist_ok=True)

    # 3. 遍历并移动文件
    for filename in os.listdir(input_dir):
        src_path = os.path.join(input_dir, filename)
        dst_path = os.path.join(output_dir, filename)

        if os.path.isdir(src_path):
            continue  # 只处理文件，跳过子文件夹

        # 处理同名文件冲突
        if os.path.exists(dst_path):
            if not overwrite:
                logger.warning(f" 跳过已存在文件: {filename}")
                continue
            else:
                os.remove(dst_path)  # 覆盖模式：先删除旧文件
        try:
            # shutil.move 兼容跨磁盘移动，且自动处理权限
            shutil.move(src_path, dst_path)
            # logger.info(f" 已移动: {filename}")
        except Exception as e:
            logger.error(f" 移动失败 {filename}: {e}")