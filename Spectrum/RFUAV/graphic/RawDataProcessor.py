# Tool to process raw data
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，避免多线程问题
import matplotlib.pyplot as plt
from scipy.signal import stft, windows
import numpy as np
import os
from io import BytesIO
import imageio
from PIL import Image
from typing import Union, Optional, Tuple
from scipy.fft import fft
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from collections import OrderedDict
import queue

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import torch as _torch
except ImportError:
    _torch = None


def configure_compute_threads(max_threads=2):
    """Limit BLAS/OpenCV/PyTorch thread pools to avoid CPU oversubscription."""
    max_threads = max(1, int(max_threads))
    os.environ.setdefault("OMP_NUM_THREADS", str(max_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(max_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(max_threads))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(max_threads))
    if cv2 is not None:
        try:
            cv2.setNumThreads(max_threads)
        except Exception:
            pass
    if _torch is not None:
        try:
            _torch.set_num_threads(max_threads)
        except Exception:
            pass
        if hasattr(_torch, "set_num_interop_threads"):
            try:
                _torch.set_num_interop_threads(max(1, max_threads // 2))
            except RuntimeError:
                pass


class _LRUFFTCache:
    """Bounded FFT cache to avoid unbounded growth during long live runs."""

    def __init__(self, max_entries=8192):
        self._data = {}
        self._order = []
        self._max = max(256, int(max_entries))
        self._lock = Lock()

    def clear(self):
        with self._lock:
            self._data.clear()
            self._order.clear()

    def get(self, key):
        with self._lock:
            val = self._data.get(key)
            if val is not None:
                return val
            return None

    def put(self, key, value):
        with self._lock:
            if key in self._data:
                return
            self._data[key] = value
            self._order.append(key)
            while len(self._order) > self._max:
                old = self._order.pop(0)
                self._data.pop(old, None)


class RawDataProcessor:
    """transform raw data into images, video, and save the result locally
    func:
    - TransRawDataintoSpectrogram() can process raw data in batches and save the results locally
    - TransRawDataintoVideo() can transform raw data into video and save the result locally
    - ShowSpectrogram() can show the spectrum of the raw data in prev 0.1s to check the raw data quicly
    """

    def TransRawDataintoSpectrogram(self,
                                    fig_save_path: str,
                                    data_path: str,
                                    sample_rate: Union[int, float] = 100e6,
                                    stft_point: int = 2048,
                                    duration_time: float = 0.1,
                                    file_type=np.float32
                                    ):
        """transform the raw data into spectromgrams and save the results locally
        :param fig_save_path: the target dir path to save the image result.
        :param data_path: the input raw data dir path.
        :param sample_rate: the simple rate when collect the raw frequency data using USRP, ref: https://en.wikipedia.org/wiki/Sampling_(signal_processing)
        :param stft_point: the STFT points using in STFT transformation, you better set this to 2**n (n is a Non-negative integer).
        :param duration_time: the duration time of single spectromgram.
        """
        DrawandSave(fig_save_path=fig_save_path, file_path=data_path, fs=sample_rate,
                    stft_point=stft_point, duration_time=duration_time, file_type=file_type)

    def TransRawDataintoVideo(self,
                              save_path: str,
                              data_path: str,
                              sample_rate: Union[int, float] = 100e6,
                              stft_point: int = 2048,
                              duration_time: float = 0.1,
                              fps: int = 5,
                              file_type=np.float32
                              ):
        """transform the raw data into video and save the result locally
        :param save_path: the target dir path to save the image result.
        :param data_path: the input raw data dir path.
        :param sample_rate: the simple rate when collect the raw frequency data using USRP, ref: https://en.wikipedia.org/wiki/Sampling_(signal_processing)
        :param stft_point: the STFT points using in STFT transformation, you better set this to 2**n (n is a Non-negative integer). ref: https://en.wikipedia.org/wiki/Short-time_Fourier_transform#Inverse_STFT
        :param duration_time: the duration time of single spectromgram.
        :param fps: control the fps of generated video.
        """
        save_as_video(datapack=data_path, save_path=save_path, fs=sample_rate,
                      stft_point=stft_point, duration_time=duration_time, fps=fps, file_type=file_type)

    def ShowSpectrogram(self,
                        data_path: str,
                        drone_name: str = 'test',
                        sample_rate: Union[int, float] = 100e6,
                        stft_point: int = 2048,
                        duration_time: float = 0.1,
                        oneside: bool = False,
                        Middle_Frequency: float = 2400e6,
                        file_type=np.float32
                        ):
        """tool used to observe the spectrograms from a local datapack
        :param save_path: the target dir path to save the image result.
        :param data_path: the input raw data file path.
        :param sample_rate: the simple rate when collect the raw frequency data using USRP, ref: https://en.wikipedia.org/wiki/Sampling_(signal_processing)
        :param stft_point: the STFT points using in STFT transformation, you better set this to 2**n (n is a Non-negative integer). ref: https://en.wikipedia.org/wiki/Short-time_Fourier_transform#Inverse_STFT
        :param duration_time: the duration time of single spectromgram.
        :param oneside: set 'True' if you want to observe the real & imaginary parts separately, set 'False' to show the complete spectrogram
        :param Middle_Frequency: the middle frequency set to collect data using USRP in the frequency band, ref: https://en.wikipedia.org/wiki/Center_frequency
        """

        if oneside:
            show_half_only(datapack=data_path, drone_name=drone_name,
                           fs=sample_rate, stft_point=stft_point, duration_time=duration_time, file_type=file_type)

        else:
            show_spectrum(datapack=data_path, drone_name=drone_name, fs=sample_rate, stft_point=stft_point,
                           duration_time=duration_time, Middle_Frequency=Middle_Frequency, file_type=file_type)


def generate_images(datapack: str = None,
                    file: str = None,
                    pack: str = None,
                    fs: int = 100e6,
                    stft_point: int = 1024,
                    duration_time: float = 0.1,
                    ratio: int = 1,  # 控制产生图片时间间隔的倍率，默认为1生成视频的倍率
                    location: str = 'buffer',
                    file_type=np.float32
                    ):
    """
    Generates images from the given data using Short-Time Fourier Transform (STFT).

    Parameters:
    - datapack (str): Path to the data file.
    - file (str): File name.
    - pack (str): Pack name.
    - fs (int): Sampling frequency, default is 100 MHz. ref: https://en.wikipedia.org/wiki/Sampling_(signal_processing)
    - stft_point (int): Number of points for STFT, default is 1024. ref: https://en.wikipedia.org/wiki/Short-time_Fourier_transform#Inverse_STFT
    - duration_time (float): Duration time for each segment, default is 0.1 seconds.
    - ratio (int): Controls the time interval ratio for generating images, default is 1.
    - location (str): Location to save the images, default is 'buffer'.

    Returns:
    - list: List of images if `location` is 'buffer'.
    """
    slice_point = int(fs * duration_time)
    data = np.fromfile(datapack, dtype=file_type)
    data = data[::2] + data[1::2] * 1j
    if location == 'buffer': images = []

    i = 0
    while (i + 1) * slice_point <= len(data):

        f, t, Zxx = STFT(data[int(i * slice_point): int((i + 1) * slice_point)],
                         stft_point=stft_point, fs=fs, duration_time=duration_time, onside=False)
        f = np.fft.fftshift(f)
        Zxx = np.fft.fftshift(Zxx, axes=0)
        aug = 10 * np.log10(np.abs(Zxx))
        extent = [t.min(), t.max(), f.min(), f.max()]

        plt.figure()
        plt.imshow(aug, extent=extent, aspect='auto', origin='lower', cmap='jet')
        plt.axis('off')
        plt.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=None, hspace=None)

        if location == 'buffer':
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=300)
            plt.close()

            buffer.seek(0)
            images.append(Image.open(buffer))

        else:
            plt.savefig(location + (file + '/' if file else '') + (pack + '/' if pack else '') + file + ' (' + str(i) + ').jpg', dpi=300)
            plt.close()

        i += 2 ** (-ratio)

    if location == 'buffer':
        return images


def save_as_video(datapack: str,
                  save_path: str,
                  fs: int = 100e6,
                  stft_point: int = 1024,
                  duration_time: float = 0.1,
                  fps: int = 5,  # 视频帧率
                  file_type=np.float32
                  ):
    """
    Saves the generated images as a video.

    Parameters:
    - datapack (str): Path to the data file.
    - save_path (str): Path to save the video.
    - fs (int): Sampling frequency, default is 100 MHz.
    - stft_point (int): Number of points for STFT, default is 1024.
    - duration_time (float): Duration time for each segment, default is 0.1 seconds.
    - fps (int): Frame rate of the video, default is 5.
    """

    if not os.path.exists(save_path):
        os.mkdir(save_path)
    if not os.path.exists(datapack):
        raise ValueError('File not found!')

    images = generate_images(datapack=datapack, fs=fs, stft_point=stft_point, duration_time=duration_time, file_type=file_type)
    imageio.mimsave(save_path+'video.mp4', images, fps=fps)


def show_spectrum(datapack: str = '',
                  drone_name: str = 'test',
                  fs: int = 100e6,
                  stft_point: int = 2048,
                  duration_time: float = 0.1,
                  Middle_Frequency: float = 2400e6,
                  file_type=np.float32
                  ):

    """
    Displays the spectrum of the given data.

    Parameters:
    - datapack (str): Path to the data file.
    - drone_name (str): Name of the drone, default is 'test'.
    - fs (int): Sampling frequency, default is 100 MHz.
    - stft_point (int): Number of points for STFT, default is 2048.
    - duration_time (float): Duration time for each segment, default is 0.1 seconds.
    - Middle_Frequency (float): Middle frequency, default is 2400 MHz.
    """

    with open(datapack, 'rb') as fp:
        print("reading raw data...")
        read_data = np.fromfile(fp, dtype=file_type)

        data = read_data[::2] + read_data[1::2] * 1j
        print('STFT transforming')

        f, t, Zxx = STFT(data, stft_point=stft_point, fs=fs, duration_time=duration_time, onside=False)
        f = np.linspace(Middle_Frequency-fs / 2, Middle_Frequency+fs / 2, stft_point)
        Zxx = np.fft.fftshift(Zxx, axes=0)

        plt.figure()
        aug = 10 * np.log10(np.abs(Zxx))
        extent = [t.min(), t.max(), f.min(), f.max()]
        plt.imshow(aug, extent=extent, aspect='auto', origin='lower')
        plt.colorbar()
        plt.title(drone_name)
        plt.xlabel('Time (s)')
        plt.ylabel('Frequency (Hz)')
        plt.show()


def show_half_only(datapack: str = '',
                   drone_name: str = 'test',
                   fs: int = 100e6,
                   stft_point: int = 2048,
                   duration_time: float = 0.1,
                   file_type=np.float32
                   ):

    """
    Displays I and Q components of the given data separately.

    Parameters:
    - datapack (str): Path to the data file.
    - drone_name (str): Name of the drone, default is 'test'.
    - fs (int): Sampling frequency, default is 100 MHz.
    - stft_point (int): Number of points for STFT, default is 2048.
    - duration_time (float): Duration time for each segment, default is 0.1 seconds.
    """

    with open(datapack, 'rb') as fp:
        print("reading raw data...")
        read_data = np.fromfile(fp, dtype=file_type)
        dataI = read_data[::2]
        dataQ = read_data[1::2]

        f_I, t_I, Zxx_I = STFT(dataI, fs=fs, stft_point=stft_point, duration_time=duration_time)
        f_Q, t_Q, Zxx_Q = STFT(dataQ, fs=fs, stft_point=stft_point, duration_time=duration_time)

        # I部分數據的時頻圖
        print('Drawing')
        plt.figure()
        aug_I = 10 * np.log10(np.abs(Zxx_I))
        plt.pcolormesh(t_I, f_I, np.abs(aug_I))
        plt.title(drone_name + " I")
        plt.xlabel('Time (s)')
        plt.ylabel('Frequency (Hz)')
        plt.colorbar()
        plt.show()
        print("figure I done")

        # Q部分數據的時頻圖
        plt.figure()
        aug_Q = 10 * np.log10(np.abs(Zxx_Q))
        plt.pcolormesh(t_Q, f_Q, np.abs(aug_Q), cmap='jet')
        plt.title(drone_name + " Q")
        plt.xlabel('Time (s)')
        plt.ylabel('Frequency (Hz)')
        plt.colorbar()
        plt.show()
        print("figure Q done")


def DrawandSave(
        fig_save_path: str,
        file_path: str,
        fs: int = 100e6,
        stft_point: int = 2048,
        duration_time: float = 0.1,
        file_type=np.float32
):

    """
    Draw and save the images from the given data files.

    Parameters:
    - fig_save_path (str): Path to save the figures.
    - file_path (str): Path to the data files.
    - fs (int): Sampling frequency, default is 100 MHz.
    - stft_point (int): Number of points for STFT, default is 2048.
    - duration_time (float): Duration time for each segment, default is 0.1 seconds.

    Your raw data should organize like this:
    file_path
        Drone 1
            data pack1.iq
            data pack2.iq
            ...
            data packn.iq
        Drone 2
            data pack1.iq
            data pack2.iq
            ...
            data packn.iq
        Drone 3
            data pack1.iq
            data pack2.iq
            ...
            data packn.iq
        .....
        Drone n
            ...
    """
    re_files = os.listdir(file_path)

    for file in re_files:
        packlist = os.listdir(os.path.join(file_path, file))
        for pack in packlist:
            check_folder(os.path.join(fig_save_path, file, pack))
            generate_images(datapack=os.path.join(file_path, file, pack),
                            file=file,
                            pack=pack,
                            fs=fs,
                            stft_point=stft_point,
                            duration_time=duration_time,
                            ratio=0,
                            location=fig_save_path,
                            file_type=file_type
                            )

            print(pack + ' Done')
        print(file + ' Done')
    print('All Done')


def check_folder(folder_path):
    """
    Checks and creates the folder if it does not exist.

    Parameters:
    - folder_path (str): Path to the folder.
    """
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"folder '{folder_path}' created。")
    else:
        print(f"folder '{folder_path}' existed。")


def STFT(data,
         onside: bool = True,
         stft_point: int = 1024,
         fs: int = 100e6,
         duration_time: float = 0.1,
         ):

    """
    Performs Short-Time Fourier Transform (STFT) on the given data.

    Parameters:
    - data (array-like): Input data.
    - onside (bool): Whether to return one-sided or two-sided STFT, default is True.
    - stft_point (int): Number of points for STFT, default is 1024.
    - fs (int): Sampling frequency, default is 100 MHz.
    - duration_time (float): Duration time for each segment, default is 0.1 seconds.

    Returns:
    - f (array): Frequencies.
    - t (array): Times.
    - Zxx (array): STFT result.
    """

    slice_point = int(fs * duration_time)

    f, t, Zxx = stft(data[0: slice_point], fs,
         return_onesided=onside, window=windows.hamming(stft_point), nperseg=stft_point)

    return f, t, Zxx


def _fft_magnitude_rows(frames, window):
    """Vectorized FFT magnitude for shape (N, fft_size)."""
    windowed = np.asarray(frames, dtype=np.complex64) * window
    spectrum = np.fft.fft(windowed, axis=1)
    return np.abs(np.fft.fftshift(spectrum, axes=1)).astype(np.float32, copy=False)


def _compute_fft_frame(data_segment, fft_size, window, frame_idx, fft_cache, cache_lock):
    """
    计算单个帧的FFT，支持数据复用缓存。
    """
    cache_key = (frame_idx, fft_size)
    if isinstance(fft_cache, _LRUFFTCache):
        cached = fft_cache.get(cache_key)
        if cached is not None:
            return frame_idx, cached
    else:
        with cache_lock:
            if cache_key in fft_cache:
                return frame_idx, fft_cache[cache_key]

    frame_data = np.asarray(data_segment, dtype=np.complex64) * window
    magnitude = np.abs(np.fft.fftshift(fft(frame_data))).astype(np.float32, copy=False)

    if isinstance(fft_cache, _LRUFFTCache):
        fft_cache.put(cache_key, magnitude)
    else:
        with cache_lock:
            fft_cache[cache_key] = magnitude

    return frame_idx, magnitude


def _compute_fft_frames_batch(data_block, fft_size, window, start_frame_idx, fft_cache, cache_lock):
    """Compute consecutive FFT rows in one vectorized pass."""
    count = len(data_block) // fft_size
    if count <= 0:
        return []

    out = [None] * count
    missing_idx = []
    missing_segments = []

    for i in range(count):
        frame_idx = start_frame_idx + i
        cache_key = (frame_idx, fft_size)
        if isinstance(fft_cache, _LRUFFTCache):
            cached = fft_cache.get(cache_key)
        else:
            with cache_lock:
                cached = fft_cache.get(cache_key)
        if cached is not None:
            out[i] = cached
        else:
            missing_idx.append(frame_idx)
            missing_segments.append(i)

    if not missing_segments:
        return out

    seg_arr = np.asarray(data_block, dtype=np.complex64).reshape(count, fft_size)
    batch_idx = np.asarray(missing_segments, dtype=np.int64)
    computed = _fft_magnitude_rows(seg_arr[batch_idx], window)

    for offset, frame_idx in enumerate(missing_idx):
        mag = computed[offset]
        if isinstance(fft_cache, _LRUFFTCache):
            fft_cache.put((frame_idx, fft_size), mag)
        else:
            with cache_lock:
                fft_cache[(frame_idx, fft_size)] = mag
        out[frame_idx - start_frame_idx] = mag

    return out


def _spectrogram_color_limits(log_mag, color_state, style="official", percentile_every=12):
    """Adaptive display range; percentile is expensive so refresh periodically."""
    refresh = True
    if color_state is not None:
        frame_no = color_state.get("_frame", 0)
        color_state["_frame"] = frame_no + 1
        refresh = ("vmin" not in color_state) or (frame_no % max(1, percentile_every) == 0)
    if refresh:
        # Subsample: a full-frame percentile is the single most expensive step of
        # the render and shows up as a periodic hitch every `percentile_every`
        # frames. The display range is stable enough on a strided sample.
        sample = log_mag.reshape(-1)
        if sample.size > 65536:
            sample = sample[:: max(1, sample.size // 65536)]
        p2, p98 = np.percentile(sample, (1, 99))
    else:
        p2 = p98 = None

    if color_state is not None:
        alpha = 0.97 if style == "official" else 0.93
        if refresh:
            if "vmin" in color_state:
                color_state["vmin"] = alpha * color_state["vmin"] + (1 - alpha) * p2
                color_state["vmax"] = alpha * color_state["vmax"] + (1 - alpha) * p98
            else:
                color_state["vmin"] = p2
                color_state["vmax"] = p98
        return color_state["vmin"], color_state["vmax"]

    if refresh:
        return p2, p98
    return float(log_mag.min()), float(log_mag.max())


def spectrogram_to_bgr(spectrogram_data, width=960, height=480, color_state=None, style="official", use_gpu=False, use_opencl=True):
    """Render spectrogram as BGR image.

    style='official' matches RFUAV README / matplotlib jet waterfall appearance.
    use_opencl: use Intel/AMD iGPU via OpenCV OpenCL when available.
    """
    if cv2 is None:
        raise RuntimeError("opencv-python is required for cv2 rendering")

    spec = np.asarray(spectrogram_data, dtype=np.float32)
    log_mag = np.log10(spec.T + 1e-12)
    if style == "official":
        log_mag = np.flipud(log_mag)

    vmin, vmax = _spectrogram_color_limits(log_mag, color_state, style=style)
    if vmax <= vmin:
        vmax = vmin + 1e-6

    gpu_ok = (
        use_gpu
        and _torch is not None
        and _torch.cuda.is_available()
        and log_mag.shape[0] * log_mag.shape[1] >= 65536
    )
    opencl_ok = (
        use_opencl
        and not gpu_ok
        and hasattr(cv2, "ocl")
        and cv2.ocl.haveOpenCL()
    )
    if opencl_ok:
        try:
            cv2.ocl.setUseOpenCL(True)
        except Exception:
            opencl_ok = False

    if gpu_ok:
        t = _torch.as_tensor(log_mag, device="cuda")
        norm = ((t.clamp(vmin, vmax) - vmin) / (vmax - vmin) * 255.0).to(_torch.uint8)
        norm_cpu = norm.detach().cpu().numpy()
        colored = cv2.applyColorMap(norm_cpu, cv2.COLORMAP_JET)
    else:
        clipped = np.clip(log_mag, vmin, vmax)
        norm = ((clipped - vmin) / (vmax - vmin) * 255.0).astype(np.uint8)
        if opencl_ok:
            u_norm = cv2.UMat(norm)
            colored_u = cv2.applyColorMap(u_norm, cv2.COLORMAP_JET)
            colored = colored_u.get()
        else:
            colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)

    h, w = colored.shape[:2]
    if w != width or h != height:
        interp = cv2.INTER_AREA if (w > width or h > height) else cv2.INTER_LINEAR
        if opencl_ok:
            u_col = cv2.UMat(colored)
            colored = cv2.resize(u_col, (width, height), interpolation=interp).get()
        else:
            colored = cv2.resize(colored, (width, height), interpolation=interp)
    return colored


def draw_waterfall_axes(bgr, fs=100e6, fft_size=256, center_freq=2400e6, frame_idx=0, 
                         total_frames=0, time_scale=512, frame_gap=150, display_mode="rolling"):
    """Draw frequency Y-axis and time/frame X-axis labels on waterfall image.
    
    Matches the example.gif style: frequency labels on left, frame numbers on top/bottom.
    """
    h, w = bgr.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Reserve margins for axes
    left_margin = 70
    bottom_margin = 28
    top_margin = 32
    
    # Create larger canvas with margins
    canvas = np.zeros((h + bottom_margin + top_margin, w + left_margin, 3), dtype=np.uint8)
    canvas[:] = (17, 17, 23)  # Dark background
    
    # Place waterfall image
    canvas[top_margin:top_margin + h, left_margin:left_margin + w] = bgr
    
    # Draw border around waterfall
    cv2.rectangle(canvas, (left_margin - 1, top_margin - 1), 
                  (left_margin + w, top_margin + h), (48, 54, 61), 1, cv2.LINE_AA)
    
    # --- Y-axis: Frequency labels (MHz) ---
    f_min = (center_freq - fs / 2) / 1e6  # MHz
    f_max = (center_freq + fs / 2) / 1e6  # MHz
    
    num_y_ticks = 5
    for i in range(num_y_ticks):
        frac = i / (num_y_ticks - 1)
        freq_mhz = f_max - frac * (f_max - f_min)
        y_pos = top_margin + int(frac * h)
        label = f"{freq_mhz:.0f}M"
        cv2.putText(canvas, label, (4, y_pos + 4), font, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
        # Tick mark
        cv2.line(canvas, (left_margin - 6, y_pos), (left_margin - 1, y_pos), (100, 100, 100), 1, cv2.LINE_AA)
    
    # Y-axis label
    freq_label = "Freq (MHz)"
    (tw, th), _ = cv2.getTextSize(freq_label, font, 0.35, 1)
    cv2.putText(canvas, freq_label, (4, top_margin + h // 2 + th // 2), 
                font, 0.35, (150, 150, 150), 1, cv2.LINE_AA)
    
    # --- X-axis: Frame/time labels on top ---
    if display_mode == "rolling":
        # Show recent frame range
        start_frame = max(0, frame_idx - time_scale)
        current_frame = frame_idx + 1
    else:
        start_frame = 0
        current_frame = time_scale
    
    num_x_ticks = 6
    for i in range(num_x_ticks):
        frac = i / (num_x_ticks - 1)
        x_pos = left_margin + int(frac * (w - 1))
        if display_mode == "rolling":
            tick_val = int(start_frame + frac * (current_frame - start_frame))
        else:
            tick_val = int(frac * time_scale)
        cv2.putText(canvas, str(tick_val), (x_pos - 10, top_margin - 6),
                    font, 0.35, (180, 180, 180), 1, cv2.LINE_AA)
        # Tick mark
        cv2.line(canvas, (x_pos, top_margin - 1), (x_pos, top_margin + 4), (100, 100, 100), 1, cv2.LINE_AA)
    
    # X-axis label
    x_label = "Frame"
    (tw, th), _ = cv2.getTextSize(x_label, font, 0.35, 1)
    cv2.putText(canvas, x_label, (left_margin + w // 2 - tw // 2, top_margin - 10),
                font, 0.35, (150, 150, 150), 1, cv2.LINE_AA)
    
    # --- Bottom status line ---
    if total_frames > 0:
        status = f"frame {frame_idx + 1}/{total_frames}"
    else:
        status = f"frame {frame_idx + 1}"
    cv2.putText(canvas, status, (left_margin + 4, canvas.shape[0] - 6),
                font, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    
    return canvas


def spectrogram_log_spec(spectrogram_data):
    """Shared log10 spectrogram in (freq_bins, time_bins) layout for detection."""
    spec = np.asarray(spectrogram_data, dtype=np.float32)
    return np.log10(np.maximum(spec.T, 1e-12))


def rf_energy_db(spectrogram_data, log_spec=None, log_spec_freq_time=False):
    """Estimate peak-to-noise in dB for gating inference."""
    if log_spec is None:
        log_spec = np.log10(np.maximum(np.asarray(spectrogram_data), 1e-12))
    else:
        log_spec = np.asarray(log_spec)
    peak = float(log_spec.max())
    noise = float(np.percentile(log_spec, 30))
    return (peak - noise) * 10.0


def display_snr_threshold(energy_db, energy_min_db=5.0):
    """Adaptive per-box SNR gate: suppress noise FP while keeping real signals.
    Returns lower thresholds for better sensitivity at low SNR."""
    if energy_db < 5.0:
        return max(2.5, energy_db * 0.5)
    elif energy_db < 10.0:
        return max(3.0, energy_db * 0.40)
    else:
        return max(4.0, energy_db * 0.30)


def bbox_snr_db(spectrogram_data, bbox, img_shape, log_spec=None, log_spec_freq_time=False):
    """Peak-to-local-noise SNR (dB) inside a pixel bbox on the waterfall."""
    if log_spec is None:
        log_spec = np.log10(np.maximum(np.asarray(spectrogram_data), 1e-12))
        log_spec_freq_time = False
    else:
        log_spec = np.asarray(log_spec)

    if log_spec_freq_time:
        freq_bins, time_bins = log_spec.shape
    else:
        time_bins, freq_bins = log_spec.shape

    h, w = img_shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    t_lo = max(0, min(time_bins - 1, int(x1 / max(w, 1) * time_bins)))
    t_hi = max(0, min(time_bins - 1, int((max(x2, x1 + 1) - 1) / max(w, 1) * time_bins)))
    f_hi = max(0, min(freq_bins - 1, int((h - y1) / max(h, 1) * freq_bins)))
    f_lo = max(0, min(freq_bins - 1, int((h - y2) / max(h, 1) * freq_bins)))
    if f_lo > f_hi:
        f_lo, f_hi = f_hi, f_lo
    if t_lo > t_hi:
        t_lo, t_hi = t_hi, t_lo

    if log_spec_freq_time:
        patch = log_spec[f_lo : f_hi + 1, t_lo : t_hi + 1]
        band = log_spec[f_lo : f_hi + 1, :]
        outside_parts = []
        if t_lo > 0:
            outside_parts.append(band[:, :t_lo].ravel())
        if t_hi < time_bins - 1:
            outside_parts.append(band[:, t_hi + 1 :].ravel())
    else:
        patch = log_spec[t_lo : t_hi + 1, f_lo : f_hi + 1]
        band = log_spec[:, f_lo : f_hi + 1]
        outside_parts = []
        if t_lo > 0:
            outside_parts.append(band[:t_lo, :].ravel())
        if t_hi < time_bins - 1:
            outside_parts.append(band[t_hi + 1 :, :].ravel())

    if patch.size == 0:
        return 0.0
    peak = float(patch.max())

    if outside_parts:
        noise = float(np.percentile(np.concatenate(outside_parts), 50))
    else:
        noise = float(np.percentile(log_spec, 30))
    return max(0.0, (peak - noise) * 10.0)


SPECTRUM_GUARD_FRAC = 0.02


def spectrum_guard_bins(freq_bins):
    """Number of bins at each spectrum edge to ignore for detection.

    The DC bin and the Nyquist/roll-off bins carry instrumental leakage that is often
    the strongest thing in an otherwise empty frame (measured ~10 dB above the noise
    floor on quiet frames), so boxes latch onto the top and bottom image edges. They
    are never drone signals, so detection skips them.
    """
    return max(2, int(round(float(freq_bins) * SPECTRUM_GUARD_FRAC)))


def bbox_signal_db(spectrogram_data, bbox, img_shape, log_spec=None,
                   log_spec_freq_time=False, floor_percentile=40):
    """Box strength in dB for box-track gating, robust to spectrum-edge artefacts.

    Two guards on top of bbox_snr_db: DC/Nyquist bins are excluded, and the peak must
    also clear the frame-wide noise floor. The latter matters because bbox_snr_db
    references the box's own frequency band, and in the roll-off rows that reference
    sits far below the in-band noise, scoring 15+ dB on pure artefact.
    """
    if log_spec is None:
        log_spec = np.log10(np.maximum(np.asarray(spectrogram_data), 1e-12))
        log_spec_freq_time = False
    else:
        log_spec = np.asarray(log_spec)

    if log_spec_freq_time:
        freq_bins, time_bins = log_spec.shape
    else:
        time_bins, freq_bins = log_spec.shape
    h, w = img_shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    t_lo = max(0, min(time_bins - 1, int(x1 / max(w, 1) * time_bins)))
    t_hi = max(0, min(time_bins - 1, int((max(x2, x1 + 1) - 1) / max(w, 1) * time_bins)))
    f_hi = max(0, min(freq_bins - 1, int((h - y1) / max(h, 1) * freq_bins)))
    f_lo = max(0, min(freq_bins - 1, int((h - y2) / max(h, 1) * freq_bins)))
    if f_lo > f_hi:
        f_lo, f_hi = f_hi, f_lo
    if t_lo > t_hi:
        t_lo, t_hi = t_hi, t_lo

    guard = spectrum_guard_bins(freq_bins)
    f_lo = max(f_lo, guard)
    f_hi = min(f_hi, freq_bins - 1 - guard)
    if f_hi < f_lo:
        return 0.0

    if log_spec_freq_time:
        patch = log_spec[f_lo : f_hi + 1, t_lo : t_hi + 1]
        band = log_spec[f_lo : f_hi + 1, :]
        outside = []
        if t_lo > 0:
            outside.append(band[:, :t_lo].ravel())
        if t_hi < time_bins - 1:
            outside.append(band[:, t_hi + 1 :].ravel())
    else:
        patch = log_spec[t_lo : t_hi + 1, f_lo : f_hi + 1]
        band = log_spec[:, f_lo : f_hi + 1]
        outside = []
        if t_lo > 0:
            outside.append(band[:t_lo, :].ravel())
        if t_hi < time_bins - 1:
            outside.append(band[t_hi + 1 :, :].ravel())
    if patch.size == 0:
        return 0.0

    peak = float(patch.max())
    # Subsampled: this runs once per box per frame, and a full percentile over the
    # whole spectrogram cost ~1ms each. Thousands of samples still pin a 40th pct.
    floor = float(np.percentile(log_spec[::3, ::3], floor_percentile))
    if outside:
        local_noise = float(np.percentile(np.concatenate(outside), 50))
    else:
        local_noise = floor
    local = max(0.0, (peak - local_noise) * 10.0)
    absolute = max(0.0, (peak - floor) * 10.0)
    return min(local, absolute)


def _generate_spectrogram_image(spectrogram_data, fs, fft_size, num_frames, frame_id,
                                backend="matplotlib", width=960, height=480):
    """
    生成时频图（颜色映射）。

    Parameters:
    - backend: 'cv2' for fast real-time render, 'matplotlib' for high-quality PNG buffer
    """
    if backend == "cv2":
        bgr = spectrogram_to_bgr(spectrogram_data, width=width, height=height)
        ok, enc = cv2.imencode(".jpg", bgr)
        if not ok:
            raise RuntimeError("cv2.imencode failed")
        return frame_id, BytesIO(enc.tobytes())

    plt.figure(figsize=(10, 6))
    plt.imshow(np.log10(spectrogram_data.T), aspect='auto', cmap='jet', origin='lower',
               extent=[0, num_frames * (fft_size) / fs, -fs / 2, fs / 2])
    plt.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=None, hspace=None)
    plt.axis('off')

    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()
    buffer.seek(0)

    return frame_id, BytesIO(buffer.getvalue())


def waterfall_spectrogram_optimized(datapack, fft_size, fs, location, time_scale,
                                     target_frame_gap=150, num_workers=4,
                                     return_spectrograms=False, render_backend="matplotlib",
                                     render_width=960, render_height=480, max_frames=0):
    """
    优化的瀑布图生成函数，支持数据复用、并行处理和不阻塞流水线。

    Parameters:
    - datapack: 原始数据路径或numpy数组
    - fft_size: FFT窗口大小
    - fs: 采样率
    - location: 保存位置，'buffer'表示内存，否则为文件路径
    - time_scale: 时间尺度，控制何时开始滚动
    - target_frame_gap: 目标帧之间的间隔（小帧数）
    - num_workers: 并行工作线程数
    - return_spectrograms: 为 True 且 location='buffer' 时，返回 (image_buffer, spectrogram) 元组列表

    Returns:
    - images: 图像列表（当location='buffer'时）或None
    - 若 return_spectrograms=True: [(image_buffer, spectrogram_array), ...]
    """
    # 加载整段原始信号
    if isinstance(datapack, str):
        data = np.fromfile(datapack, dtype=np.float32)
        data = data[::2] + data[1::2] * 1j
    elif isinstance(datapack, np.ndarray):
        data = datapack
    else:
        raise ValueError("datapack must be str or np.ndarray")
    
    window = np.hanning(fft_size)
    num_small_frames = len(data) // fft_size
    
    # 计算目标帧（视频帧）的切分点
    target_frame_indices = []
    if num_small_frames > time_scale:
        # 第一个目标帧在time_scale处
        target_frame_indices.append(time_scale)
        # 后续目标帧每隔target_frame_gap个小帧
        current = time_scale + target_frame_gap
        while current < num_small_frames:
            target_frame_indices.append(current)
            current += target_frame_gap
    
    if not target_frame_indices:
        return [] if location == 'buffer' else None

    if max_frames and max_frames > 0:
        target_frame_indices = target_frame_indices[:max_frames]
    
    # 创建保存目录
    if location != 'buffer':
        if not os.path.exists(location):
            os.makedirs(location)
        images = None
    else:
        images = []
    
    # FFT结果缓存（带时间顺序的哈希表）
    fft_cache = {}
    fft_cache_lock = Lock()
    fft_results = OrderedDict()  # 维护时间顺序
    
    # 时频图结果缓存（带时间顺序的哈希表）
    spectrogram_images = OrderedDict()
    spectrogram_lock = Lock()
    
    # 并行处理FFT
    def process_fft_for_target_frame(target_frame_idx):
        """为目标帧计算所需的FFT结果"""
        # 计算该目标帧需要的所有小帧的FFT
        start_frame = max(0, target_frame_idx - time_scale)
        end_frame = target_frame_idx + 1
        
        frame_ffts = []
        for small_frame_idx in range(start_frame, end_frame):
            data_segment = data[small_frame_idx * fft_size: (small_frame_idx + 1) * fft_size]
            _, magnitude = _compute_fft_frame(data_segment, fft_size, window, 
                                             small_frame_idx, fft_cache, fft_cache_lock)
            frame_ffts.append(magnitude)
        
        # 组装成频谱图
        spectrogram = np.array(frame_ffts)
        return target_frame_idx, spectrogram
    
    # 使用线程池并行处理所有目标帧的FFT
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        fft_futures = {executor.submit(process_fft_for_target_frame, idx): idx 
                      for idx in target_frame_indices}
        
        # 收集FFT结果
        for future in as_completed(fft_futures):
            target_frame_idx, spectrogram = future.result()
            fft_results[target_frame_idx] = spectrogram
    
    # 并行生成时频图（颜色映射）
    def generate_image_for_frame(target_frame_idx):
        """为目标帧生成时频图"""
        spectrogram = fft_results[target_frame_idx]
        _, image_buffer = _generate_spectrogram_image(
            spectrogram, fs, fft_size, num_small_frames, target_frame_idx,
            backend=render_backend, width=render_width, height=render_height,
        )
        return target_frame_idx, image_buffer
    
    # 并行生成所有时频图
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        image_futures = {executor.submit(generate_image_for_frame, idx): idx 
                        for idx in target_frame_indices}
        
        # 收集时频图结果（按完成顺序，但保持时间顺序）
        for future in as_completed(image_futures):
            target_frame_idx, image_buffer = future.result()
            with spectrogram_lock:
                spectrogram_images[target_frame_idx] = image_buffer
    
    # 按时间顺序重组结果
    if location == 'buffer':
        sorted_indices = sorted(spectrogram_images.keys())
        if return_spectrograms:
            return [
                (spectrogram_images[idx], fft_results[idx])
                for idx in sorted_indices
            ]
        return [spectrogram_images[idx] for idx in sorted_indices]
    else:
        for j, idx in enumerate(sorted(spectrogram_images.keys())):
            image_buffer = spectrogram_images[idx]
            image_buffer.seek(0)
            img = Image.open(image_buffer)
            img.save(os.path.join(location, f'{j}_waterfall_spectrogram.jpg'), 'JPEG', quality=95)
        return None


def waterfall_spectrogram(datapack, fft_size, fs, location, time_scale):
    """
    生成瀑布图（保持向后兼容的接口，内部调用优化版本）。
    
    Parameters:
    - datapack: 原始数据路径或numpy数组
    - fft_size: FFT窗口大小
    - fs: 采样率
    - location: 保存位置
    - time_scale: 时间尺度
    
    Returns:
    - images: 图像列表或None
    """
    return waterfall_spectrogram_optimized(datapack, fft_size, fs, location, time_scale)


# Usage-----------------------------------------------------------------------------------------------------------------
def main():

    """
    data_path = data_path
    save_path = save_path
    test = RawDataProcessor()
    test.TransRawDataintoSpectrogram(fig_save_path=save_path,
                                     data_path=data_path,
                                     sample_rate=100e6,
                                     stft_point=1024,
                                     duration_time=0.1,
                                     )
    """

    """
    data_path = ''
    test.ShowSpectrogram(data_path=data_path,
                         drone_name='DJ FPV COMBO',
                         sample_rate=100e6,
                         stft_point=2048,
                         duration_time=0.1,
                         Middle_Frequency=2400e6
                         )
    """

    """
    save_path = ''
    data_path = ''
    test.TransRawDataintoSpectrogram(fig_save_path=save_path,
                                 data_path=data_path,
                                 sample_rate=100e6,
                                 stft_point=2048,
                                 duration_time=0.1,
                                 )
    """

    """
    datapack = ''
    save_path = ''
    save_as_video(datapack=datapack,
                  save_path=save_path,
                  fs=100e6,
                  stft_point=1024,
                  duration_time=0.1,
                  fps=5,
                  )

    show_spectrum(datapack=datapack,
                  drone_name='test',
                  fs=100e6,
                  stft_point=2048,
                  duration_time=0.1,
                  )
    show_half_only(datapack, 
                   drone_name='test',
                   fs=100e6,
                   stft_point=2048,
                   duration_time=0.1,
                   )
    """


if __name__ == '__main__':
    main()