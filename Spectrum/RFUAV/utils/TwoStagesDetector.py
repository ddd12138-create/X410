import os
import glob

import torch
from PIL import Image
import cv2
from graphic.RawDataProcessor import waterfall_spectrogram_optimized
from logger import colorful_logger
import json
import numpy as np
from benchmark import Classify_Model, Detection_Model, is_valid_file, raw_data_ext, image_ext
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from threading import Lock, Event
from collections import OrderedDict


class TwoStagesDetector:

    def __init__(self, cfg: str = ''):

        """A data flow processing class for a two-stage model, providing public interfaces.

        Args:
            cfg (str): Path to the configuration file.
        """

        self.logger = colorful_logger('Inference')
        det, cla, save_path, target_dir = load_model_from_json(cfg)
        self.det = det
        self.cla = cla
        self.save_path = save_path
        self.target_dir = target_dir

        if not cla and det:
            self.DroneDetector(cfg=det)
        elif not det and cla:
            self.DroneClassifier(cfg=cla['cfg'], weight_path=cla['weight_path'], save=True)
        elif det and cla:
            self.DroneDetector(cfg=det)
            self.DroneClassifier(cfg=cla['cfg'], weight_path=cla['weight_path'], save=True)
        else:
            raise ValueError("No model is selected")

        if not os.path.exists(save_path):
            os.mkdir(save_path)
        self.logger.log_with_color(f"Saving results to: {save_path}")

        if not os.path.exists(target_dir):
            raise ValueError(f"Source {target_dir} dose not exit")

        # dir detect
        if os.path.isdir(target_dir):
            data_list = glob.glob(os.path.join(target_dir, '*'))

            for data in data_list:
                # detect images in dir
                if is_valid_file(data, image_ext):
                    self.ImgProcessor(data)
                # detect raw datas in dir
                elif is_valid_file(data, raw_data_ext):
                    self.RawdataProcess(data)
                else:
                    continue

        # detect single image
        elif is_valid_file(target_dir, image_ext):
            self.ImgProcessor(target_dir)

        # detect single pack of raw data
        elif is_valid_file(target_dir, raw_data_ext):
            self.RawdataProcess(target_dir)

    def ImgProcessor(self, source, save=True):

        """Processes an image source using the first and second stage models.

        Args:
            source: The image source to be processed.
            save (bool): Whether to save the processed image.

        Returns:
            Processed image if `save` is False, otherwise None.
        """

        if self.S1.S1model:
            if save:
                with torch.no_grad:
                    res = self.S1.S1model.inference(source=source, save_dir=self.target_dir)
            else:
                source.seek(0)
                temp = np.asarray(bytearray(source.read()), dtype=np.uint8)
                temp = cv2.imdecode(temp, cv2.IMREAD_COLOR)
                res = self.S1.S1model.inference(source=temp)
            if not self.S2model:
                if save:
                    cv2.imwrite(self.save_path, res)
                else:
                    return res

        if self.S2model:
            if save: name = os.path.basename(source)[:-4]
            origin_image = Image.open(source).convert('RGB')
            preprocessed_image = self.S2model.preprocess(source)

            probability, predicted_class_name = self.S2model.forward(preprocessed_image)

            if not self.S1.S1model:
                res = self.S2model.add_result(res=predicted_class_name,
                                              probability=predicted_class_name,
                                              image=origin_image)
                if save:
                    res.save(os.path.join(self.save_path, name + '.jpg'))
                else:
                    return res

            else:
                res = put_res_on_img(res, predicted_class_name, probability=probability)

                if save:
                    cv2.imwrite(self.save_path, res)
                else:
                    return res

    def RawdataProcess(self, source, fft_size=256, fs=100e6, time_scale=39062, 
                       target_frame_gap=150, num_workers=4, fps=30):
        """
        优化的原始数据处理流程：流水线处理、并行、不阻塞。
        
        处理流程：
        1. 输入整段原始信号
        2. 根据视频帧切分数据生成目标帧
        3. 对每一帧做FFT（数据复用）
        4. 并行生成时频图
        5. 一旦有时频图生成，立即用二阶段模型处理
        6. 按时间顺序重组为视频文件

        Parameters:
        - source (str): 原始数据路径
        - fft_size (int): FFT窗口大小
        - fs (float): 采样率
        - time_scale (int): 时间尺度
        - target_frame_gap (int): 目标帧间隔
        - num_workers (int): 并行工作线程数
        - fps (int): 输出视频帧率
        """
        name = os.path.splitext(os.path.basename(source))
        
        # 使用优化的瀑布图生成函数，返回带时间顺序的时频图
        self.logger.log_with_color(f"开始处理原始数据: {name[0]}")
        self.logger.log_with_color(f"正在生成时频图（并行处理，数据复用）...")
        
        # 生成时频图（并行、数据复用）
        images_list = waterfall_spectrogram_optimized(
            source, fft_size=fft_size, fs=fs, location='buffer', 
            time_scale=time_scale, target_frame_gap=target_frame_gap, 
            num_workers=num_workers
        )
        
        if not images_list:
            self.logger.log_with_color(f"警告: 未生成任何时频图")
            return
        
        self.logger.log_with_color(f"生成了 {len(images_list)} 个时频图，开始模型推理...")
        
        # 处理结果缓存（带时间顺序的哈希表）
        processed_results = OrderedDict()
        results_lock = Lock()
        video_initialized = False
        video = None
        
        def process_single_image(frame_idx, image_buffer):
            """处理单个时频图"""
            try:
                result = self.ImgProcessor(image_buffer, save=False)
                return frame_idx, result
            except Exception as e:
                self.logger.log_with_color(f"处理帧 {frame_idx} 时出错: {e}")
                return frame_idx, None
        
        # 并行处理所有时频图（不阻塞）
        with torch.no_grad():
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                # 提交所有任务（images_list已经按时间顺序排列）
                futures = {executor.submit(process_single_image, idx, img): idx 
                          for idx, img in enumerate(images_list)}
                
                # 按完成顺序收集结果（但保持时间顺序）
                completed_count = 0
                next_expected_frame = 0  # 下一个期望的帧索引
                
                for future in as_completed(futures):
                    frame_idx, result = future.result()
                    
                    if result is not None:
                        with results_lock:
                            processed_results[frame_idx] = result
                            completed_count += 1
                            
                            # 初始化视频写入器（在第一次获得结果时）
                            if not video_initialized:
                                height, width, layers = result.shape
                                video_name = name[0] + '_output.avi'
                                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                                video_path = os.path.join(self.save_path, video_name)
                                video = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
                                video_initialized = True
                                self.logger.log_with_color(f"视频写入器已初始化: {width}x{height}, {fps}fps")
                            
                            # 一旦有新结果，立即写入视频（按时间顺序）
                            if video_initialized:
                                # 检查是否可以写入连续帧（从next_expected_frame开始）
                                while next_expected_frame in processed_results:
                                    video.write(processed_results[next_expected_frame])
                                    del processed_results[next_expected_frame]
                                    next_expected_frame += 1
                            
                            if completed_count % 10 == 0:
                                self.logger.log_with_color(f"已处理 {completed_count}/{len(images_list)} 帧，已写入 {next_expected_frame} 帧到视频")
        
        # 写入剩余的结果（按时间顺序）
        if video_initialized:
            for frame_idx in sorted(processed_results.keys()):
                if frame_idx >= next_expected_frame:
                    video.write(processed_results[frame_idx])
                    next_expected_frame = frame_idx + 1
        
        # 释放视频写入器
        if video_initialized and video is not None:
            video.release()
            self.logger.log_with_color(f"视频已保存: {os.path.join(self.save_path, name[0] + '_output.avi')}")
        
        self.logger.log_with_color(f"完成处理 {name[0]}，共处理 {len(images_list)} 帧")

    def DroneDetector(self, cfg):

        """Initializes the first stage model.

        Args:
            cfg: Configuration for the detector model.
        """

        self.S1 = Detection_Model(cfg)

    def DroneClassifier(self, cfg, weight_path, save=True):

        """Initializes the second stage model.

        Args:
            cfg: Configuration for the classifier model.
            weight_path: Path to the weights for the classifier model.
            save (bool): Whether to save the model.
        """

        self.S2model = Classify_Model(cfg=cfg, weight_path=weight_path)

    @property
    def set_logger(self):

        """
        Sets up the logger.

        Returns:
        - logger (colorful_logger): Logger instance.
        """

        logger = colorful_logger('Inference')
        return logger


def load_model_from_json(cfg):

    """Loads configuration from a JSON file.

    Args:
        cfg (str): Path to the configuration file.

    Returns:
        Tuple containing detector configuration, classifier configuration, save path, and target directory.
    """

    with open(cfg, 'r') as f:
        _ = json.load(f)
        return _['detector'] if 'detector' in _ else None, _['classifier'] if 'classifier' in _ else None, _['save_dir'], _['target_dir']


def _contiguous_runs(mask):
    """Return list of (start, end) inclusive indices where mask is True."""
    mask = np.asarray(mask, dtype=bool).ravel()
    if mask.size == 0:
        return []
    runs = []
    start = None
    for i, val in enumerate(mask):
        if val and start is None:
            start = i
        elif not val and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, mask.size - 1))
    return runs


def _freq_band_from_recent(recent, percentile=88):
    """Estimate frequency band from recent spectrogram columns."""
    row_max = recent.max(axis=1)
    if row_max.size == 0 or row_max.max() <= row_max.min():
        return None
    row_thr = max(row_max.max() - 0.55, np.percentile(row_max, max(percentile - 8, 65)))
    if row_max.max() <= row_thr:
        return None

    peak_freq = int(np.argmax(row_max))
    f_lo = f_hi = peak_freq
    freq_bins = recent.shape[0]
    # Lower spill multiplier → expand further into yellow jet fringe.
    spill = 0.20
    while f_lo > 0 and row_max[f_lo - 1] > row_thr * spill:
        f_lo -= 1
    while f_hi < freq_bins - 1 and row_max[f_hi + 1] > row_thr * spill:
        f_hi += 1

    min_freq_bins = max(10, int(freq_bins * 0.05))
    if f_hi - f_lo + 1 < min_freq_bins:
        center = (f_lo + f_hi) // 2
        half = min_freq_bins // 2
        f_lo = max(0, center - half)
        f_hi = min(freq_bins - 1, f_lo + min_freq_bins - 1)
    clipped = _clip_band_to_guard(f_lo, f_hi, freq_bins)
    if clipped is None:
        return None
    return clipped


def detect_live_signal_bbox(
    spectrogram_data,
    img_shape,
    tail_fraction=0.38,
    percentile=88,
    scroll_cols=None,
    hint_bbox=None,
    full_packet=False,
    log_spec=None,
):
    """Locate the latest moving signal burst on the trailing edge of the waterfall.

    Drone bursts appear as compact rectangles that scroll horizontally. This finds
    the rightmost high-energy column cluster instead of spanning full history.
    """
    if log_spec is None:
        log_spec = np.log10(np.maximum(np.asarray(spectrogram_data).T, 1e-12))
    else:
        log_spec = np.asarray(log_spec)
    log_spec = _mask_spectrum_guard(log_spec)
    freq_bins, time_bins = log_spec.shape
    h, w = img_shape[:2]
    if time_bins < 8 or freq_bins < 8:
        return None

    if full_packet:
        row_max = log_spec.max(axis=1)
        row_peak = float(row_max.max())
        if row_peak <= float(row_max.min()):
            return None
        row_pct = float(np.percentile(row_max, max(percentile - 15, 68)))
        row_thr = min(row_pct, row_peak - 0.06)
        row_thr = max(row_thr, float(row_max.min()) + 0.04)
        peak_freq = int(np.argmax(row_max))
        f_lo = f_hi = peak_freq
        while f_lo > 0 and row_max[f_lo - 1] > row_thr * 0.65:
            f_lo -= 1
        while f_hi < freq_bins - 1 and row_max[f_hi + 1] > row_thr * 0.65:
            f_hi += 1
        min_freq_bins = max(8, int(freq_bins * 0.04))
        if f_hi - f_lo + 1 < min_freq_bins:
            center = (f_lo + f_hi) // 2
            half = min_freq_bins // 2
            f_lo = max(0, center - half)
            f_hi = min(freq_bins - 1, f_lo + min_freq_bins - 1)
        clipped = _clip_band_to_guard(f_lo, f_hi, freq_bins)
        if clipped is None:
            return None
        f_lo, f_hi = clipped

        band = log_spec[f_lo : f_hi + 1, :]
        col_max = band.max(axis=0)
        col_thr = _col_threshold_for_band(col_max, percentile=percentile)
        scroll = max(1, int(scroll_cols or max(1, time_bins // 4)))
        if hint_bbox is not None:
            hx1, _, hx2, _ = hint_bbox
            peak = int(((hx1 + hx2) * 0.5) / max(w, 1) * time_bins)
            peak = int(np.clip(peak, 0, time_bins - 1))
            if col_max[peak] < col_thr:
                span = _signal_time_span(col_max, col_thr, time_bins, scroll_cols=scroll)
            else:
                lo = hi = peak
                while lo > 0 and col_max[lo - 1] >= col_thr:
                    lo -= 1
                while hi < time_bins - 1 and col_max[hi + 1] >= col_thr:
                    hi += 1
                if hi - lo + 1 > max(8, int(time_bins * 0.82)):
                    tight = max(col_thr, float(col_max.max()) - 0.32)
                    lo = hi = peak
                    while lo > 0 and col_max[lo - 1] >= tight:
                        lo -= 1
                    while hi < time_bins - 1 and col_max[hi + 1] >= tight:
                        hi += 1
                span = (lo, hi)
        else:
            span = _signal_time_span(col_max, col_thr, time_bins, scroll_cols=scroll)
        if span is None:
            return None
        t_lo, t_hi = span
        result = _bbox_for_band(
            log_spec, f_lo, f_hi, t_lo, t_hi, freq_bins, time_bins, h, w,
            row_max, col_max, min_snr_db=4.0,
        )
        return result[0] if result else None

    if scroll_cols is not None and scroll_cols > 0:
        tail_cols = max(64, min(int(scroll_cols * 4.5), int(time_bins * 0.65)))
    else:
        tail_cols = max(64, int(time_bins * tail_fraction))
    tail_cols = min(tail_cols, time_bins)
    t_offset = time_bins - tail_cols
    recent = log_spec[:, t_offset:]

    col_energy = recent.max(axis=0)
    if col_energy.max() <= col_energy.min():
        return None

    scroll = max(1, int(scroll_cols or max(1, tail_cols // 3)))
    if hint_bbox is not None:
        hx1, _, hx2, _ = hint_bbox
        cx = (hx1 + hx2) * 0.5
        shift = -scroll / max(time_bins, 1) * w
        cx_pred = cx + shift
        anchor_col = int(cx_pred / max(w, 1) * time_bins) - t_offset
        anchor_col = int(np.clip(anchor_col, 0, tail_cols - 1))
        win = max(12, int(tail_cols * 0.18))
        lo_s = max(0, anchor_col - win)
        hi_s = min(tail_cols, anchor_col + win + 1)
        local = col_energy[lo_s:hi_s]
        if local.size > 0 and local.max() > col_energy.max() - 0.4:
            peak_col = lo_s + int(np.argmax(local))
        else:
            search_start = max(0, int(tail_cols * 0.55))
            peak_col = search_start + int(np.argmax(col_energy[search_start:]))
    else:
        search_start = max(0, int(tail_cols * 0.20))
        search_energy = col_energy[search_start:]
        if search_energy.size > 0 and search_energy.max() > col_energy.max() - 0.25:
            peak_col = search_start + int(np.argmax(search_energy))
        else:
            peak_col = int(np.argmax(col_energy))
    col_thr = max(
        col_energy.max() - 0.70,
        np.percentile(col_energy, max(percentile - 32, 48)),
    )

    lo = hi = peak_col
    while lo > 0 and col_energy[lo - 1] > col_thr:
        lo -= 1
    while hi < tail_cols - 1 and col_energy[hi + 1] > col_thr:
        hi += 1

    min_w = max(6, int(tail_cols * 0.06))
    max_w = max(min_w + 2, int(tail_cols * 0.85))
    if hi - lo + 1 < min_w:
        center = (lo + hi) // 2
        lo = max(0, center - min_w // 2)
        hi = min(tail_cols - 1, lo + min_w - 1)
    if hi - lo + 1 > max_w and not full_packet:
        # Expand to capture more of the signal burst in rolling mode
        lo = max(0, hi - max_w + 1)

    sub = recent[:, lo : hi + 1]
    band = _freq_band_from_recent(sub, percentile=percentile)
    if band is None:
        row_max = sub.max(axis=1)
        peak_freq = int(np.argmax(row_max))
        half = max(4, int(freq_bins * 0.03))
        f_lo = max(0, peak_freq - half)
        f_hi = min(freq_bins - 1, peak_freq + half)
    else:
        f_lo, f_hi = band

    t_lo = t_offset + lo
    t_hi = t_offset + hi

    x1 = int(t_lo / time_bins * w)
    x2 = int((t_hi + 1) / time_bins * w)
    y1 = h - int((f_hi + 1) / freq_bins * h)
    y2 = h - int(f_lo / freq_bins * h)

    pad_x = max(6, int((x2 - x1) * 0.65))
    pad_y = max(8, int((y2 - y1) * 0.70))
    x1 = max(0, x1 - pad_x)
    x2 = min(w, x2 + pad_x)
    y1 = max(0, y1 - pad_y)
    y2 = min(h, y2 + pad_y)

    box_w = x2 - x1
    box_h = y2 - y1
    if box_w <= 6 or box_h <= 4:
        return None
    if box_h < h * 0.012:
        return None
    if box_w / max(box_h, 1) < 0.20:
        return None
    return _clamp_box_out_of_guard((x1, y1, x2, y2), h, freq_bins)


def _merge_runs(runs, gap):
    if not runs:
        return []
    merged = [list(runs[0])]
    for lo, hi in runs[1:]:
        if lo - merged[-1][1] <= gap:
            merged[-1][1] = hi
        else:
            merged.append([lo, hi])
    return [tuple(r) for r in merged]


def _box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _box_containment(a, b):
    """Intersection over the smaller area.

    IoU collapses for nested boxes (a narrow burst inside a wide band scores
    ~0.02), so IoU-only dedup keeps both and one signal gets several boxes.
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(min(area_a, area_b))


def _box_union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _same_signal(a, b, iou_thr=0.30, contain_thr=0.55):
    return _box_iou(a, b) >= iou_thr or _box_containment(a, b) >= contain_thr


def _nms_boxes(scored_boxes, iou_thr=0.42):
    """scored_boxes: list of (bbox, score)."""
    if not scored_boxes:
        return []
    scored_boxes = sorted(scored_boxes, key=lambda x: -x[1])
    kept = []
    for box, score in scored_boxes:
        if all(_box_iou(box, k[0]) < iou_thr for k in kept):
            kept.append((box, score))
    return kept


def _spec_bbox_to_pixels(f_lo, f_hi, t_lo, t_hi, freq_bins, time_bins, h, w, pad_x=0, pad_y=0):
    x1 = int(t_lo / time_bins * w)
    x2 = int((t_hi + 1) / time_bins * w)
    y1 = h - int((f_hi + 1) / freq_bins * h)
    y2 = h - int(f_lo / freq_bins * h)
    if pad_x:
        x1 = max(0, x1 - pad_x)
        x2 = min(w, x2 + pad_x)
    if pad_y:
        y1 = max(0, y1 - pad_y)
        y2 = min(h, y2 + pad_y)
    if x2 - x1 < 8 or y2 - y1 < 6:
        return None
    return x1, y1, x2, y2


def _signal_time_span(col_max, col_thr, time_bins, scroll_cols=None):
    """Expand from trailing peak to cover one connected packet; tighten if too wide."""
    if col_max.size == 0 or col_max.max() < col_thr:
        return None
    tail_start = 0
    if scroll_cols is not None and scroll_cols > 0:
        tail_start = max(0, time_bins - int(3.5 * max(scroll_cols, 1)))
    tail = col_max[tail_start:]
    peak = tail_start + int(np.argmax(tail))

    def _expand(thr):
        lo = hi = peak
        while lo > 0 and col_max[lo - 1] >= thr:
            lo -= 1
        while hi < time_bins - 1 and col_max[hi + 1] >= thr:
            hi += 1
        return lo, hi

    lo, hi = _expand(col_thr)
    if hi - lo + 1 > max(8, int(time_bins * 0.82)):
        tight = max(col_thr, float(col_max.max()) - 0.32)
        lo, hi = _expand(tight)
    return lo, hi


def _active_time_runs(col_max, col_thr, time_bins, t_merge, min_col_bins, t_offset=0):
    """Time runs for active columns, merged across intra-packet gaps."""
    rel_runs = [(lo, hi) for lo, hi in _contiguous_runs(col_max >= col_thr)]
    rel_runs = _merge_time_runs_by_valley(rel_runs, col_max, col_thr, t_merge)
    runs = [(t_offset + lo, t_offset + hi) for lo, hi in rel_runs]
    return [(lo, hi) for lo, hi in runs if hi - lo + 1 >= min_col_bins]


def _col_threshold_for_band(col_max, percentile=88):
    col_peak = float(col_max.max())
    col_noise = float(np.percentile(col_max, 28))
    col_thr = max(col_noise + 0.08, col_peak - 0.55, float(np.percentile(col_max, max(percentile - 12, 65))))
    return min(col_thr, col_peak - 0.04)


def _merge_time_runs_by_valley(time_runs, col_max, col_thr, t_merge, valley_ratio=0.72):
    """Merge time runs separated by shallow energy valleys (same packet scroll)."""
    if not time_runs:
        return []
    runs = list(time_runs)
    for _ in range(8):
        merged = [list(runs[0])]
        changed = False
        for lo, hi in runs[1:]:
            gap_lo = merged[-1][1] + 1
            gap_hi = lo - 1
            can_merge = lo - merged[-1][1] <= t_merge
            if not can_merge and gap_lo <= gap_hi:
                valley = float(col_max[gap_lo : gap_hi + 1].min())
                if valley >= col_thr * valley_ratio:
                    can_merge = True
            if can_merge:
                if merged[-1][1] != hi:
                    changed = True
                merged[-1][1] = hi
            else:
                merged.append([lo, hi])
        runs = [tuple(r) for r in merged]
        if not changed:
            break
    return runs


def _merge_runs_with_valley(runs, gap, row_max, valley_db=0.80):
    """Merge adjacent frequency runs unless a deep spectral valley separates them."""
    if not runs:
        return []
    merged = [list(runs[0])]
    for lo, hi in runs[1:]:
        gap_lo = merged[-1][1] + 1
        gap_hi = lo - 1
        can_merge = lo - merged[-1][1] <= gap
        if can_merge and gap_lo <= gap_hi:
            valley = float(row_max[gap_lo : gap_hi + 1].min())
            peak_a = float(row_max[merged[-1][0] : merged[-1][1] + 1].max())
            peak_b = float(row_max[lo : hi + 1].max())
            if min(peak_a, peak_b) - valley >= valley_db:
                can_merge = False
        if can_merge:
            merged[-1][1] = hi
        else:
            merged.append([lo, hi])
    return [tuple(r) for r in merged]


def _prune_fragment_boxes(scored, img_w, min_frac=0.22):
    """Drop narrow trailing fragments when a wider box exists in the same view."""
    if len(scored) < 2:
        return scored
    scored = sorted(scored, key=lambda x: -(x[0][2] - x[0][0]))
    main_w = scored[0][0][2] - scored[0][0][0]
    min_w = max(int(img_w * min_frac), int(main_w * 0.28))
    kept = [scored[0]]
    for box, score in scored[1:]:
        if box[2] - box[0] >= min_w:
            kept.append((box, score))
    return kept


def _region_snr_db(log_spec, f_lo, f_hi, t_lo, t_hi):
    """SNR of a freq/time region vs local background in the same band."""
    patch = log_spec[f_lo : f_hi + 1, t_lo : t_hi + 1]
    if patch.size == 0:
        return 0.0
    peak = float(patch.max())
    band = log_spec[f_lo : f_hi + 1, :]
    outside = np.concatenate(
        [band[:, :t_lo].ravel(), band[:, t_hi + 1 :].ravel()]
    ) if (t_lo > 0 or t_hi < band.shape[1] - 1) else np.array([])
    if outside.size >= 8:
        noise = float(np.percentile(outside, 50))
    else:
        noise = float(np.percentile(log_spec, 30))
    return max(0.0, (peak - noise) * 10.0)


def _tighten_burst_core(log_spec, f_lo, f_hi, t_lo, t_hi, drop_db=0.95, min_bins=2):
    """Shrink a loose energy region toward the signal core (freq then time).

    drop_db is in log10 units (0.95 ≈ 9.5 dB below patch peak — keeps yellow fringe).
    Returns tightened (f_lo, f_hi, t_lo, t_hi) or None if empty.
    """
    freq_bins, time_bins = log_spec.shape
    f_lo = int(np.clip(f_lo, 0, freq_bins - 1))
    f_hi = int(np.clip(f_hi, 0, freq_bins - 1))
    t_lo = int(np.clip(t_lo, 0, time_bins - 1))
    t_hi = int(np.clip(t_hi, 0, time_bins - 1))
    if f_hi < f_lo or t_hi < t_lo:
        return None

    patch = log_spec[f_lo : f_hi + 1, t_lo : t_hi + 1]
    if patch.size == 0:
        return None
    peak = float(patch.max())
    # A) Frequency: keep bins near peak inside this time window.
    row_peak = patch.max(axis=1)
    f_thr = peak - float(drop_db)
    mask_f = row_peak >= f_thr
    if not np.any(mask_f):
        # Fallback: top-energy fraction of the band.
        k = max(min_bins, int(np.ceil(row_peak.size * 0.35)))
        idx = np.argsort(row_peak)[-k:]
        mask_f = np.zeros_like(row_peak, dtype=bool)
        mask_f[idx] = True
    f_idx = np.flatnonzero(mask_f)
    nf_lo = f_lo + int(f_idx.min())
    nf_hi = f_lo + int(f_idx.max())
    if nf_hi - nf_lo + 1 < min_bins:
        mid = (nf_lo + nf_hi) // 2
        half = min_bins // 2
        nf_lo = max(f_lo, mid - half)
        nf_hi = min(f_hi, nf_lo + min_bins - 1)

    # B) Time: within tightened band, keep columns near peak (looser for fringe).
    core = log_spec[nf_lo : nf_hi + 1, t_lo : t_hi + 1]
    col_peak = core.max(axis=0)
    c_peak = float(col_peak.max())
    c_thr = max(c_peak - float(drop_db) * 0.95, float(np.percentile(col_peak, 58)))
    mask_t = col_peak >= c_thr
    if not np.any(mask_t):
        j = int(np.argmax(col_peak))
        mask_t = np.zeros_like(col_peak, dtype=bool)
        mask_t[max(0, j - 2) : min(col_peak.size, j + 3)] = True
    t_idx = np.flatnonzero(mask_t)
    nt_lo = t_lo + int(t_idx.min())
    nt_hi = t_lo + int(t_idx.max())
    if nt_hi < nt_lo:
        return None
    return nf_lo, nf_hi, nt_lo, nt_hi


def _bbox_for_band(log_spec, f_lo, f_hi, t_lo, t_hi, freq_bins, time_bins, h, w, row_max, col_max, min_snr_db=5.0, tight=False):
    """Build one official-style bbox for a freq/time region; None if invalid."""
    freq_height = f_hi - f_lo + 1
    time_width = t_hi - t_lo + 1
    # Burst hops are often tall/narrow; small compact blocks are near-square.
    min_aspect = 0.02 if tight else 1.2
    if time_width / max(freq_height, 1) < min_aspect:
        return None
    max_area_frac = 0.45 if tight else 0.42
    if time_width * freq_height > freq_bins * time_bins * max_area_frac:
        return None

    x1 = int(t_lo / time_bins * w)
    x2 = int((t_hi + 1) / time_bins * w)
    y1 = h - int((f_hi + 1) / freq_bins * h)
    y2 = h - int(f_lo / freq_bins * h)

    core_w = x2 - x1
    core_h = y2 - y1
    if core_w < 3 or core_h < 3:
        return None
    if tight:
        # Allow small compact patches (a few pixels) for export recall.
        if core_h < 3 or core_w < 3:
            return None
    else:
        if core_h < h * 0.02:
            return None
        if core_w < w * 0.08:
            return None
        if core_w / max(core_h, 1) < min_aspect:
            return None
    if _region_snr_db(log_spec, f_lo, f_hi, t_lo, t_hi) < min_snr_db:
        return None

    if tight:
        pad_x = 1
        pad_y = 1
    else:
        pad_x = max(4, int(core_w * 0.18))
        pad_y = max(6, int(core_h * 0.45))
    x1 = max(0, x1 - pad_x)
    x2 = min(w, x2 + pad_x)
    y1 = max(0, y1 - pad_y)
    y2 = min(h, y2 + pad_y)

    box_w = x2 - x1
    box_h = y2 - y1
    if box_w / w > 0.92 and box_h / h < 0.08:
        return None

    score = float(col_max[t_lo : t_hi + 1].mean() + row_max[f_lo : f_hi + 1].mean())
    return (x1, y1, x2, y2), score


def _mask_spectrum_guard(log_spec):
    """Floor DC/Nyquist guard rows so energy proposals cannot latch onto leakage.

    bbox_signal_db already ignores these bins, but a proposal box is taller than
    the 2% guard. After the box grows past the guard, the leftover interior still
    scores above the birth gate and a bottom/top strip becomes a track.
    """
    from graphic.RawDataProcessor import spectrum_guard_bins

    log_spec = np.array(log_spec, copy=True)
    if log_spec.ndim != 2:
        return log_spec
    freq_bins = int(log_spec.shape[0])
    guard = int(spectrum_guard_bins(freq_bins))
    if guard <= 0 or freq_bins <= 2 * guard + 4:
        return log_spec
    interior = log_spec[guard : freq_bins - guard]
    fill = float(np.percentile(interior[::2, ::3], 30))
    log_spec[:guard, :] = fill
    log_spec[-guard:, :] = fill
    return log_spec


def _clip_band_to_guard(f_lo, f_hi, freq_bins):
    """Keep a frequency band inside the DC/Nyquist guard."""
    from graphic.RawDataProcessor import spectrum_guard_bins

    guard = int(spectrum_guard_bins(freq_bins))
    lo = max(int(f_lo), guard)
    hi = min(int(f_hi), int(freq_bins) - 1 - guard)
    if hi < lo:
        return None
    return lo, hi


def _clamp_box_out_of_guard(box, img_h, freq_bins):
    """Stop padded boxes from growing back onto the DC/Nyquist image edges."""
    if box is None:
        return None
    from graphic.RawDataProcessor import spectrum_guard_bins

    x1, y1, x2, y2 = [int(v) for v in box]
    guard = int(spectrum_guard_bins(freq_bins))
    edge = max(2, int(round(float(img_h) * float(guard) / max(float(freq_bins), 1.0))))
    y1 = max(y1, edge)
    y2 = min(y2, int(img_h) - edge)
    if y2 - y1 < 4 or x2 - x1 < 6:
        return None
    cy = 0.5 * (y1 + y2)
    if cy <= edge or cy >= float(img_h) - edge:
        return None
    return x1, y1, x2, y2


def detect_signal_frame_bboxes(
    spectrogram_data,
    img_shape,
    percentile=88,
    max_boxes=4,
    min_col_frac=0.025,
    scroll_cols=None,
    min_snr_db=5.0,
    full_span=True,
    log_spec=None,
    burst_mode=False,
    tail_fraction=None,
):
    """Detect multiple drone signal frames via freq clusters + merged time runs.

    burst_mode: per-hop boxes (export demo) — do not merge full history into one span.
    full_span=False: propose on trailing time ROI (latest energy / hop follow).
    tail_fraction: optional right-time window fraction when full_span=False.
    """
    if log_spec is None:
        log_spec = np.log10(np.maximum(np.asarray(spectrogram_data).T, 1e-12))
    else:
        log_spec = np.asarray(log_spec)
    if log_spec.ndim != 2:
        return []
    log_spec = _mask_spectrum_guard(log_spec)
    freq_bins, time_bins = log_spec.shape
    h, w = img_shape[:2]

    row_max = log_spec.max(axis=1)
    row_peak = float(row_max.max())
    row_floor = float(row_max.min())
    if row_peak <= row_floor:
        return []

    row_pct_floor = 52 if burst_mode else 68
    row_pct_q = max(percentile - (22 if burst_mode else 15), row_pct_floor)
    row_pct = float(np.percentile(row_max, row_pct_q))
    row_thr = min(row_pct, row_peak - 0.04)
    row_thr = max(row_thr, row_floor + 0.03)
    row_runs = _contiguous_runs(row_max >= row_thr)
    min_freq_bins = max(2 if burst_mode else 4, int(freq_bins * (0.010 if burst_mode else 0.022)))
    if burst_mode:
        min_col_frac = min(float(min_col_frac), 0.005)
    min_col_bins = max(2 if burst_mode else 4, int(time_bins * min_col_frac))
    if burst_mode:
        # Conservative merge: keep hop bands separate (taller boxes = more sidelobe).
        gap_merge = max(1, int(freq_bins * 0.004))
        valley_db = 0.35
    else:
        gap_merge = max(3, int(freq_bins * 0.018))
        valley_db = 0.80
    scroll = max(1, int(scroll_cols or max(1, time_bins // 4)))
    if burst_mode:
        # Keep hops separate: only merge tiny gaps inside one pulse.
        t_merge = max(1, int(scroll * 0.04), min_col_bins)
    else:
        t_merge = max(min_col_bins * 2, int(time_bins * 0.04), int(scroll * 0.35))

    freq_clusters = _merge_runs_with_valley(
        [(lo, hi) for lo, hi in row_runs if hi - lo + 1 >= min_freq_bins],
        gap_merge,
        row_max,
        valley_db=valley_db,
    )

    scored = []
    for f_lo, f_hi in freq_clusters:
        band = log_spec[f_lo : f_hi + 1, :]
        col_max = band.max(axis=0)
        if col_max.size == 0:
            continue
        col_peak = float(col_max.max())
        col_noise = float(np.percentile(col_max, 28))
        if (col_peak - col_noise) * 10.0 < min_snr_db * 0.3:
            continue
        col_thr = _col_threshold_for_band(col_max, percentile=percentile)

        primary = None
        if burst_mode:
            time_runs = _active_time_runs(
                col_max, col_thr, time_bins, t_merge, min_col_bins, t_offset=0,
            )
        elif full_span:
            span = _signal_time_span(col_max, col_thr, time_bins, scroll_cols=scroll)
            time_runs = [span] if span is not None else []
            if span is not None and span[1] - span[0] + 1 < min_col_bins:
                time_runs = _active_time_runs(
                    col_max, col_thr, time_bins, t_merge, min_col_bins, t_offset=0,
                )
        else:
            # Latest-energy / right ROI: prefer trailing columns (new bursts).
            if tail_fraction is not None and float(tail_fraction) > 0:
                t_start = max(0, time_bins - max(8, int(time_bins * float(tail_fraction))))
            elif scroll_cols:
                t_start = max(0, time_bins - int(3 * scroll))
            else:
                t_start = 0
            tail = col_max[t_start:]
            col_thr_tail = _col_threshold_for_band(tail, percentile=percentile)
            span = _signal_time_span(tail, col_thr_tail, tail.size, scroll_cols=scroll)
            extra_runs = _active_time_runs(
                tail, col_thr_tail, time_bins, t_merge, min_col_bins, t_offset=t_start,
            )
            # Keep the trailing packet, and also earlier hops in the same freq
            # cluster. _signal_time_span alone drops a still-visible older burst.
            time_runs = []
            primary = None
            if span is not None:
                primary = (t_start + span[0], t_start + span[1])
                time_runs.append(primary)
            for run in extra_runs:
                if primary is not None and not (run[1] < primary[0] or run[0] > primary[1]):
                    continue
                time_runs.append(run)
            if not time_runs:
                time_runs = list(extra_runs)

        full_col_max = col_max
        use_tight = bool(burst_mode or not full_span)
        # Live tail: looser core (keep yellow fringe). Burst export stays tighter.
        core_drop = 0.42 if burst_mode else 0.95
        for t_lo, t_hi in time_runs:
            uf_lo, uf_hi, ut_lo, ut_hi = f_lo, f_hi, t_lo, t_hi
            if burst_mode or not full_span:
                tightened = _tighten_burst_core(
                    log_spec, f_lo, f_hi, t_lo, t_hi, drop_db=core_drop, min_bins=2
                )
                if tightened is None:
                    continue
                uf_lo, uf_hi, ut_lo, ut_hi = tightened
            result = _bbox_for_band(
                log_spec, uf_lo, uf_hi, ut_lo, ut_hi, freq_bins, time_bins, h, w,
                row_max, full_col_max, min_snr_db=min_snr_db, tight=use_tight,
            )
            if result is not None:
                box, _score = result
                extra_run = (
                    (not full_span)
                    and primary is not None
                    and (t_hi < primary[0] or t_lo > primary[1])
                )
                # Extra hops must stay compact. Wide leftover runs on the ROI
                # mask score as detections and then coast as giant ghosts.
                if extra_run and (box[2] - box[0]) > 0.40 * w:
                    continue
                scored.append(result)

    scored = _nms_boxes(scored, iou_thr=0.22 if burst_mode else 0.45)
    # full_span history mode prefers wide packets; tight/tail mode keeps hop fragments.
    if not burst_mode and full_span:
        scored = _prune_fragment_boxes(scored, w)
    scored.sort(key=lambda x: -x[1])
    return [box for box, _ in scored[:max_boxes]]


def detect_signal_frame_bbox(spectrogram_data, img_shape, percentile=88):
    """Single best signal frame bbox (backward compatible)."""
    boxes = detect_signal_frame_bboxes(spectrogram_data, img_shape, percentile=percentile, max_boxes=1)
    return boxes[0] if boxes else None


def detect_official_tracked_bbox(
    spectrogram_data,
    img_shape,
    scroll_cols=150,
    hint_bbox=None,
    percentile=88,
):
    """Prefer full signal-frame bbox; fall back to legacy compact detector."""
    frame_box = detect_signal_frame_bbox(spectrogram_data, img_shape, percentile=percentile)
    if frame_box is not None:
        return frame_box
    return detect_signal_bbox(spectrogram_data, img_shape, percentile=percentile)


def _cap_bbox_geometry(box, img_w, img_h, max_width_frac=0.55, max_area_frac=0.40, prefer_right=True):
    """Cap box width/area. prefer_right keeps newest edge (live); False centers (export)."""
    if box is None:
        return None
    x1, y1, x2, y2 = [float(v) for v in box]
    img_w = max(1, int(img_w))
    img_h = max(1, int(img_h))
    max_w = max(24.0, float(img_w) * float(max_width_frac))
    bw = x2 - x1
    if bw > max_w:
        if prefer_right:
            # Rolling waterfall: newest energy is on the right.
            x2 = min(float(img_w), x2)
            x1 = max(0.0, x2 - max_w)
        else:
            cx = 0.5 * (x1 + x2)
            x1 = max(0.0, cx - 0.5 * max_w)
            x2 = min(float(img_w), x1 + max_w)
            x1 = max(0.0, x2 - max_w)
    bh = max(2.0, y2 - y1)
    bw = max(2.0, x2 - x1)
    area_frac = (bw * bh) / float(img_w * img_h)
    if area_frac > float(max_area_frac):
        max_area = float(max_area_frac) * img_w * img_h
        max_w2 = max(24.0, max_area / bh)
        if bw > max_w2:
            if prefer_right:
                x2 = min(float(img_w), x2)
                x1 = max(0.0, x2 - max_w2)
            else:
                cx = 0.5 * (x1 + x2)
                x1 = max(0.0, cx - 0.5 * max_w2)
                x2 = min(float(img_w), x1 + max_w2)
                x1 = max(0.0, x2 - max_w2)
    if x2 - x1 < 6 or y2 - y1 < 4:
        return None
    return (
        int(max(0, min(img_w - 2, round(x1)))),
        int(max(0, min(img_h - 2, round(y1)))),
        int(max(0, min(img_w, round(x2)))),
        int(max(0, min(img_h, round(y2)))),
    )


def detect_rfuav_demo_export_bboxes(
    spectrogram_data,
    img_shape,
    scroll_cols=128,
    percentile=68,
    max_boxes=24,
    min_snr_db=1.2,
    log_spec=None,
):
    """Exact box pipeline used for Desktop RFUAV_demo_export.mp4 (Jul 29).

    Matches the burst_mode export annotator of that day: no width/area geometry
    cap, IoU dedupe 0.22, detect_signal_frame_bboxes(..., burst_mode=True).
    Live/console paths should keep using detect_official_tracked_bboxes.
    """
    from graphic.RawDataProcessor import bbox_snr_db

    if log_spec is None:
        log_spec = np.log10(np.maximum(np.asarray(spectrogram_data).T, 1e-12))
    else:
        log_spec = np.asarray(log_spec)

    snr_kw = dict(log_spec=log_spec, log_spec_freq_time=True)
    max_boxes = max(int(max_boxes), 16)
    boxes = []

    def _try_add(box):
        if box is None:
            return
        if bbox_snr_db(spectrogram_data, box, img_shape, **snr_kw) < float(min_snr_db):
            return
        if all(_box_iou(box, kept) < 0.22 for kept in boxes):
            boxes.append(box)

    for box in detect_signal_frame_bboxes(
        spectrogram_data,
        img_shape,
        percentile=percentile,
        max_boxes=max_boxes,
        scroll_cols=scroll_cols,
        min_snr_db=min_snr_db,
        full_span=True,
        log_spec=log_spec,
        burst_mode=True,
    ):
        _try_add(box)
    if boxes:
        return boxes[:max_boxes]

    primary = detect_live_signal_bbox(
        spectrogram_data,
        img_shape,
        scroll_cols=scroll_cols,
        full_packet=True,
        percentile=percentile,
        log_spec=log_spec,
    )
    _try_add(primary)
    return boxes[:max_boxes]


def detect_official_tracked_bboxes(
    spectrogram_data,
    img_shape,
    scroll_cols=150,
    percentile=88,
    max_boxes=4,
    min_snr_db=5.0,
    full_span=False,
    hint_bbox=None,
    log_spec=None,
    burst_mode=False,
    tail_fraction=0.38,
    max_width_frac=0.40,
    max_area_frac=0.28,
    allow_full_span_fallback=True,
    prefer_right=True,
):
    """Energy proposals for Box track.

    Default is tight / trailing-energy (full_span=False). Full-history bands are
    only used as fallback so FHSS hops are not glued into a near-full-width strip.
    prefer_right=False centers width caps on the energy (offline export).
    """
    from graphic.RawDataProcessor import bbox_signal_db

    if log_spec is None:
        log_spec = np.log10(np.maximum(np.asarray(spectrogram_data).T, 1e-12))
    else:
        log_spec = np.asarray(log_spec)
    log_spec = _mask_spectrum_guard(log_spec)

    h, w = img_shape[:2]
    snr_kw = dict(log_spec=log_spec, log_spec_freq_time=True)
    if burst_mode:
        max_boxes = max(int(max_boxes), 16)

    boxes = []

    def _try_add(box):
        if box is None:
            return
        capped = _cap_bbox_geometry(
            box,
            w,
            h,
            max_width_frac=max_width_frac,
            max_area_frac=max_area_frac,
            prefer_right=prefer_right,
        )
        if capped is None:
            return
        capped = _clamp_box_out_of_guard(capped, h, int(log_spec.shape[0]))
        if capped is None:
            return
        if bbox_signal_db(spectrogram_data, capped, img_shape, **snr_kw) < min_snr_db:
            return
        iou_lim = 0.15 if burst_mode else 0.30
        # One signal must yield one box: a burst nested inside a wider band of the
        # same signal is merged into the enclosing union, not kept alongside it.
        for i, kept in enumerate(boxes):
            if _same_signal(capped, kept, iou_thr=iou_lim):
                merged = _cap_bbox_geometry(
                    _box_union(capped, kept),
                    w,
                    h,
                    max_width_frac=max_width_frac,
                    max_area_frac=max_area_frac,
                    prefer_right=prefer_right,
                )
                boxes[i] = merged if merged is not None else kept
                return
        boxes.append(capped)

    if burst_mode:
        # Prefer the frozen Jul-29 export detector (no geometry cap).
        return detect_rfuav_demo_export_bboxes(
            spectrogram_data,
            img_shape,
            scroll_cols=scroll_cols,
            percentile=percentile,
            max_boxes=max_boxes,
            min_snr_db=min_snr_db,
            log_spec=log_spec,
        )

    # Primary: tight / latest-energy proposals (right ROI).
    if not full_span:
        for box in detect_signal_frame_bboxes(
            spectrogram_data,
            img_shape,
            percentile=percentile,
            max_boxes=max_boxes,
            scroll_cols=scroll_cols,
            min_snr_db=min_snr_db,
            full_span=False,
            log_spec=log_spec,
            tail_fraction=tail_fraction,
        ):
            _try_add(box)
        # detect_live_signal_bbox returns one wide band that often spans several
        # bursts plus the quiet gaps between them. Only use it when the tight
        # per-burst pass found nothing, otherwise it duplicates those boxes with a
        # loose one on top and a single emitter ends up with two rectangles.
        if not boxes:
            primary = detect_live_signal_bbox(
                spectrogram_data,
                img_shape,
                scroll_cols=scroll_cols,
                full_packet=False,
                percentile=percentile,
                hint_bbox=hint_bbox,
                log_spec=log_spec,
                tail_fraction=tail_fraction if tail_fraction is not None else 0.38,
            )
            _try_add(primary)
        if boxes:
            return boxes[:max_boxes]

    # Explicit full_span request, or empty tight path → optional history fallback.
    if full_span or allow_full_span_fallback:
        for box in detect_signal_frame_bboxes(
            spectrogram_data,
            img_shape,
            percentile=percentile,
            max_boxes=max_boxes,
            scroll_cols=scroll_cols,
            min_snr_db=min_snr_db,
            full_span=True,
            log_spec=log_spec,
        ):
            _try_add(box)
            if len(boxes) >= max_boxes:
                break
        if not boxes:
            primary = detect_live_signal_bbox(
                spectrogram_data,
                img_shape,
                scroll_cols=scroll_cols,
                full_packet=True,
                percentile=percentile,
                hint_bbox=hint_bbox,
                log_spec=log_spec,
            )
            _try_add(primary)

    if boxes:
        return boxes[:max_boxes]

    one = detect_live_signal_bbox(
        spectrogram_data, img_shape, percentile=percentile, log_spec=log_spec, full_packet=False
    )
    _try_add(one)
    return boxes[:max_boxes]


class BboxTracker:
    """Scroll-aware tracker: predict shift each frame, then fuse with detection."""

    def __init__(self, scroll_cols=150, blend=0.18):
        self.scroll_cols = scroll_cols
        self.blend = blend
        self._bbox = None

    def update(self, raw_bbox, time_bins, img_w, img_h):
        shift = -self.scroll_cols / max(time_bins, 1) * img_w
        if self._bbox is not None:
            self._bbox[0] += shift
            self._bbox[2] += shift

        if raw_bbox is None:
            if self._bbox is None:
                return None
            return self._clamp(self._bbox, img_w, img_h)

        if self._bbox is None:
            self._bbox = [float(v) for v in raw_bbox]
        else:
            for i in range(4):
                self._bbox[i] = self.blend * self._bbox[i] + (1.0 - self.blend) * raw_bbox[i]
        return self._clamp(self._bbox, img_w, img_h)

    @staticmethod
    def _clamp(bbox, w, h):
        x1 = int(max(0, min(w - 2, round(bbox[0]))))
        y1 = int(max(0, min(h - 2, round(bbox[1]))))
        x2 = int(max(x1 + 2, min(w, round(bbox[2]))))
        y2 = int(max(y1 + 2, min(h, round(bbox[3]))))
        return x1, y1, x2, y2


class MultiBboxTracker:
    """Track multiple signal boxes with scroll + Y-velocity prediction and dual association.

    Association: IoU first; on failure, |Δf_center| + time-overlap secondary match
    keeps track_id stable across FHSS hops. X follows scroll/detection; Y uses EMA
    velocity prediction and snap/high-response blend on hit.
    """

    MATCH_IOU = 0.20
    CONFIRM_IOU = 0.28
    SNAP_IOU = 0.42
    SEPARATE_IOU = 0.15
    EDGE_MARGIN = 8
    FREQ_MATCH_MAX_DY = 0.22  # normalized |Δcy|; hop_mode allows larger
    TIME_OVERLAP_MIN = 0.08

    def __init__(
        self,
        scroll_cols=150,
        blend=0.05,
        blend_x=None,
        blend_y=None,
        max_tracks=6,
        max_miss=5,
        snapshot=False,
        hop_mode=True,
        vy_ema=0.40,
    ):
        self.scroll_cols = scroll_cols
        self.blend = float(blend)
        # Low blend → more weight on new detection (see update formula).
        self.blend_x = float(self.blend if blend_x is None else blend_x)
        self.blend_y = float(0.02 if blend_y is None else blend_y)
        self.snapshot = snapshot
        self.max_tracks = int(max_tracks)
        self.max_miss = int(max_miss)
        self.hop_mode = bool(hop_mode)
        self.vy_ema = float(vy_ema)
        self._tracks = []
        self._pending = []
        self._next_id = 1
        self._last_shift_px = 0.0
        self.last_stats = {
            "n_tracks": 0,
            "match": [],
            "n_new": 0,
            "n_miss": 0,
        }

    def _forward_limit(self, img_w):
        """How far right of a track a detection may sit and still be the same signal.

        The waterfall only scrolls left, so a trace never moves right. An ongoing
        burst pinned to the newest edge can appear up to one scroll step right of
        the shifted track, but anything beyond that is a different emitter and
        binding to it teleports the box off its signal.
        """
        step = float(getattr(self, "_last_shift_px", 0.0) or 0.0)
        if step <= 0.0:
            step = 0.10 * float(img_w)
        return 1.5 * step + 0.02 * float(img_w)

    def _forward_jump(self, track_box, det_box):
        det_cx = 0.5 * (float(det_box[0]) + float(det_box[2]))
        trk_cx = 0.5 * (float(track_box[0]) + float(track_box[2]))
        return det_cx - trk_cx

    def reset(self):
        self._tracks = []
        self._pending = []
        self._next_id = 1
        self._last_shift_px = 0.0
        self.last_stats = {
            "n_tracks": 0,
            "match": [],
            "n_new": 0,
            "n_miss": 0,
        }

    @staticmethod
    def _off_screen(bbox, img_w, img_h, edge=8):
        x1, _, x2, _ = bbox
        if x2 <= edge:
            return True
        if x1 >= img_w - edge:
            return True
        return False

    def _prune_off_screen(self, img_w, img_h):
        edge = self.EDGE_MARGIN
        self._tracks = [
            t for t in self._tracks
            if not self._off_screen(t["bbox"], img_w, img_h, edge)
        ]
        self._pending = [
            p for p in self._pending
            if not self._off_screen(p["bbox"], img_w, img_h, edge)
        ]

    def _same_emitter(self, a, b, img_w, img_h):
        """True when two boxes belong to one signal and must share a single box.

        Two cases: nested/overlapping boxes (IoU or containment), and sidebands —
        boxes covering the same time span in adjacent frequency bands, which a
        per-burst proposal pass reports separately.
        """
        if _same_signal(a, b, iou_thr=0.45, contain_thr=0.60):
            return True
        inter_x = min(a[2], b[2]) - max(a[0], b[0])
        min_w = max(1.0, min(a[2] - a[0], b[2] - b[0]))
        inter_y = min(a[3], b[3]) - max(a[1], b[1])
        min_h = max(1.0, min(a[3] - a[1], b[3] - b[1]))
        # Sidebands: same time span, adjacent frequency bands.
        if inter_x / min_w >= 0.5:
            gap_y = max(a[1], b[1]) - min(a[3], b[3])
            if gap_y <= 0.045 * float(img_h):
                return True
        # One continuous transmission: same band, touching in time. A long burst is
        # re-detected at the newest edge while the earlier part scrolls left, so
        # without this it ends up tiled by several boxes.
        if inter_y / min_h >= 0.5:
            gap_x = max(a[0], b[0]) - min(a[2], b[2])
            # 0.02*width (~19 px) was merging neighboring Live hops that only
            # sat close after scroll. Keep touching fragments of one burst,
            # but leave a visible gap between two hops unmerged.
            if gap_x <= 0.004 * float(img_w):
                return True
        return False

    def merge_overlapping(self, img_w, img_h):
        """Collapse tracks sitting on one signal into the oldest (lowest) id.

        Nested boxes score near-zero IoU, so association alone leaves a narrow
        burst and the wide band of the same emitter as two separate tracks.
        """
        if len(self._tracks) < 2:
            return 0
        order = sorted(range(len(self._tracks)), key=lambda i: self._tracks[i]["id"])
        dropped = set()
        for oi, i in enumerate(order):
            if i in dropped:
                continue
            keep = self._tracks[i]
            for j in order[oi + 1 :]:
                if j in dropped:
                    continue
                other = self._tracks[j]
                a = tuple(int(round(v)) for v in keep["bbox"])
                b = tuple(int(round(v)) for v in other["bbox"])
                if not self._same_emitter(a, b, img_w, img_h):
                    continue
                keep["bbox"] = [float(v) for v in _box_union(keep["bbox"], other["bbox"])]
                keep["miss"] = min(int(keep.get("miss", 0)), int(other.get("miss", 0)))
                keep["weak_snr"] = min(
                    int(keep.get("weak_snr", 0)), int(other.get("weak_snr", 0))
                )
                dropped.add(j)
        if not dropped:
            return 0
        self._tracks = [t for i, t in enumerate(self._tracks) if i not in dropped]
        return len(dropped)

    def predict_scroll(self, time_bins, img_w, img_h):
        """Advance track boxes for horizontal scroll without running the detector."""
        if not self.snapshot:
            self._shift(time_bins, img_w)
            # Every predict-only frame counts as a miss so ghosts die quickly
            # when energy proposals stop (signal scrolled away / gone).
            for track in self._tracks:
                track["miss"] += 1
                if track["bbox"][2] <= self.EDGE_MARGIN * 2:
                    track["miss"] += 1
            self._tracks = [t for t in self._tracks if t["miss"] <= self.max_miss]
            self._prune_off_screen(img_w, img_h)
        out = self._output(img_w, img_h)
        self.last_stats = {
            "n_tracks": len(out),
            "match": ["predict"] * len(out),
            "n_new": 0,
            "n_miss": sum(1 for t in self._tracks if t.get("miss", 0) > 0),
        }
        return out

    def prune_by_snr(self, log_spec, img_shape, min_snr_db, miss_penalty=1, weak_before_extra=2):
        """Coast-friendly SNR prune: one weak frame = +miss_penalty; sustained weak adds more.

        Does not one-shot kill (avoid miss_penalty > max_miss). Tracks with good SNR
        clear the weak streak so brief dips do not accumulate.
        """
        if log_spec is None or not self._tracks:
            return 0
        from graphic.RawDataProcessor import bbox_signal_db as bbox_snr_db

        snr_kw = dict(log_spec=log_spec, log_spec_freq_time=True)
        pen = max(1, int(miss_penalty))
        need = max(1, int(weak_before_extra))
        for track in self._tracks:
            bbox = tuple(int(round(v)) for v in track["bbox"])
            try:
                snr = float(bbox_snr_db(None, bbox, img_shape, **snr_kw))
            except Exception:
                snr = 0.0
            if snr < float(min_snr_db):
                weak = int(track.get("weak_snr", 0)) + 1
                track["weak_snr"] = weak
                track["miss"] = int(track.get("miss", 0)) + pen
                if weak >= need:
                    track["miss"] = int(track.get("miss", 0)) + 1
            else:
                track["weak_snr"] = 0
        before = len(self._tracks)
        self._tracks = [t for t in self._tracks if t["miss"] <= self.max_miss]
        return before - len(self._tracks)

    def drop_unmatched(self):
        """Immediately drop tracks that missed this frame (hard mode; prefer coast instead)."""
        before = len(self._tracks)
        self._tracks = [t for t in self._tracks if int(t.get("miss", 0)) <= 0]
        return before - len(self._tracks)

    def _shift(self, time_bins, img_w):
        shift = -self.scroll_cols / max(time_bins, 1) * img_w
        self._last_shift_px = abs(shift)
        for track in self._tracks:
            b = track["bbox"]
            b[0] += shift
            b[2] += shift
            vy = float(track.get("v_y", 0.0) or 0.0)
            if abs(vy) > 1e-3:
                b[1] += vy
                b[3] += vy
        for pending in self._pending:
            b = pending["bbox"]
            b[0] += shift
            b[2] += shift

    def _confirm_new(self, box, match_tag="new"):
        if len(self._tracks) >= self.max_tracks:
            return False
        self._tracks.append(
            {
                "id": self._next_id,
                "bbox": [float(v) for v in box],
                "miss": 0,
                "weak_snr": 0,
                "v_y": 0.0,
                "last_match": match_tag,
            }
        )
        self._next_id += 1
        return True

    def _queue_pending(self, box, used_pending):
        for pi, pending in enumerate(self._pending):
            if pi in used_pending:
                continue
            if _box_iou(tuple(map(int, pending["bbox"])), box) >= self.CONFIRM_IOU:
                used_pending.add(pi)
                self._confirm_new(box, match_tag="new")
                return True
        return False

    @staticmethod
    def _norm_cy(box, img_h):
        return 0.5 * (float(box[1]) + float(box[3])) / max(float(img_h), 1.0)

    @staticmethod
    def _time_overlap(a, b, img_w):
        ax1, ax2 = float(a[0]), float(a[2])
        bx1, bx2 = float(b[0]), float(b[2])
        inter = max(0.0, min(ax2, bx2) - max(ax1, bx1))
        if inter <= 0:
            # Soft: allow nearby in X when hopping (new burst further right)
            gap = max(0.0, max(ax1, bx1) - min(ax2, bx2))
            if gap <= 0.35 * max(float(img_w), 1.0):
                return 0.12
            return 0.0
        union = max(ax2 - ax1, 1.0) + max(bx2 - bx1, 1.0) - inter
        return inter / max(union, 1e-6)

    def _freq_time_score(self, track_box, det_box, img_w, img_h):
        dy = abs(self._norm_cy(track_box, img_h) - self._norm_cy(det_box, img_h))
        max_dy = self.FREQ_MATCH_MAX_DY * (2.2 if self.hop_mode else 1.0)
        if dy > max_dy:
            return None
        # A trace cannot move right: a detection well right of the track is a new
        # emitter. Without this the box teleported onto fresh bursts and abandoned
        # the signal it was following.
        if self._forward_jump(track_box, det_box) > self._forward_limit(img_w):
            return None
        tov = self._time_overlap(track_box, det_box, img_w)
        if tov < self.TIME_OVERLAP_MIN:
            if not self.hop_mode:
                return None
            # Right-ROI new burst vs scrolled-left track: X often has no overlap.
            # Still bind if detection is not clearly older (further left) than track.
            det_cx = 0.5 * (float(det_box[0]) + float(det_box[2]))
            trk_cx = 0.5 * (float(track_box[0]) + float(track_box[2]))
            if det_cx + 0.05 * float(img_w) < trk_cx:
                return None
            # Prefer smaller |Δf|; slight penalty vs true time-overlap matches.
            return dy + 0.08
        return dy - 0.15 * tov

    def _apply_detection(self, track, box, img_h, snap=False, match_kind="iou"):
        old = track["bbox"]
        old_cy = 0.5 * (old[1] + old[3])
        new_cy = 0.5 * (float(box[1]) + float(box[3]))
        dy = new_cy - old_cy
        prev_vy = float(track.get("v_y", 0.0) or 0.0)
        track["v_y"] = self.vy_ema * dy + (1.0 - self.vy_ema) * prev_vy

        bx = self.blend_x
        by = self.blend_y
        # Hop: snap Y immediately so box sticks to new frequency band within 1 frame.
        y_snap = snap or (self.hop_mode and abs(dy) > max(6.0, 0.04 * float(img_h)))
        nx0, ny0, nx2, ny3 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if snap or y_snap:
            track["bbox"][0] = nx0 if snap else (bx * old[0] + (1.0 - bx) * nx0)
            track["bbox"][2] = nx2 if snap else (bx * old[2] + (1.0 - bx) * nx2)
            track["bbox"][1] = ny0
            track["bbox"][3] = ny3
        else:
            track["bbox"][0] = bx * old[0] + (1.0 - bx) * nx0
            track["bbox"][2] = bx * old[2] + (1.0 - bx) * nx2
            track["bbox"][1] = by * old[1] + (1.0 - by) * ny0
            track["bbox"][3] = by * old[3] + (1.0 - by) * ny3
        # Enclose the proposal, but stay within a margin of it so the box can also
        # shrink. Plain min/max enclosure only ever grew: every frame added the EMA
        # residual, so boxes bloated until they covered noise and never recovered.
        pad_x = 0.12 * max(1.0, nx2 - nx0)
        pad_y = 0.12 * max(1.0, ny3 - ny0)
        track["bbox"][0] = min(max(track["bbox"][0], nx0 - pad_x), nx0)
        track["bbox"][1] = min(max(track["bbox"][1], ny0 - pad_y), ny0)
        track["bbox"][2] = max(min(track["bbox"][2], nx2 + pad_x), nx2)
        track["bbox"][3] = max(min(track["bbox"][3], ny3 + pad_y), ny3)
        track["miss"] = 0
        track["weak_snr"] = 0
        track["last_match"] = match_kind

    def update(self, raw_boxes, time_bins, img_w, img_h, snapshot=None):
        snapshot = self.snapshot if snapshot is None else snapshot
        if not snapshot:
            self._shift(time_bins, img_w)
        raw_boxes = list(raw_boxes or [])[: self.max_tracks]
        match_log = []
        n_new = 0

        if not self._tracks and raw_boxes:
            for box in raw_boxes:
                if self._confirm_new(box, match_tag="new"):
                    n_new += 1
                    match_log.append("new")
            self._pending = []
            out = self._output(img_w, img_h)
            self.last_stats = {
                "n_tracks": len(out),
                "match": match_log,
                "n_new": n_new,
                "n_miss": 0,
            }
            return out

        used_det = set()
        used_trk = set()
        pairs = []
        for ti, track in enumerate(self._tracks):
            tb = tuple(int(round(v)) for v in track["bbox"])
            for di, db in enumerate(raw_boxes):
                iou = _box_iou(tb, db)
                if iou >= self.MATCH_IOU:
                    pairs.append((iou, ti, di))
        pairs.sort(key=lambda x: -x[0])

        for iou, ti, di in pairs:
            if ti in used_trk or di in used_det:
                continue
            used_trk.add(ti)
            used_det.add(di)
            track = self._tracks[ti]
            box = raw_boxes[di]
            snap = (snapshot and iou >= 0.20) or (not snapshot and iou >= self.SNAP_IOU)
            self._apply_detection(track, box, img_h, snap=snap, match_kind="iou")
            match_log.append("iou")

        # Secondary: frequency-center + soft time overlap (FHSS hop re-associate).
        if self.hop_mode:
            freq_pairs = []
            for ti, track in enumerate(self._tracks):
                if ti in used_trk:
                    continue
                for di, db in enumerate(raw_boxes):
                    if di in used_det:
                        continue
                    score = self._freq_time_score(track["bbox"], db, img_w, img_h)
                    if score is not None:
                        freq_pairs.append((score, ti, di))
            freq_pairs.sort(key=lambda x: x[0])
            for _score, ti, di in freq_pairs:
                if ti in used_trk or di in used_det:
                    continue
                used_trk.add(ti)
                used_det.add(di)
                # Hop: always snap Y to new band.
                self._apply_detection(
                    self._tracks[ti], raw_boxes[di], img_h, snap=True, match_kind="freq"
                )
                match_log.append("freq")

        # Tertiary: leftover 1:1 by closest frequency (keep track_id across large hops).
        if self.hop_mode:
            left_t = [ti for ti in range(len(self._tracks)) if ti not in used_trk]
            left_d = [di for di in range(len(raw_boxes)) if di not in used_det]
            if left_t and left_d:
                pairs3 = []
                for ti in left_t:
                    tcy = self._norm_cy(self._tracks[ti]["bbox"], img_h)
                    for di in left_d:
                        dcy = self._norm_cy(raw_boxes[di], img_h)
                        pairs3.append((abs(tcy - dcy), ti, di))
                pairs3.sort(key=lambda x: x[0])
                fwd_limit = self._forward_limit(img_w)
                for dy, ti, di in pairs3:
                    if ti in used_trk or di in used_det:
                        continue
                    if dy > 0.55:
                        continue
                    det_cx = 0.5 * (float(raw_boxes[di][0]) + float(raw_boxes[di][2]))
                    trk_cx = 0.5 * (
                        float(self._tracks[ti]["bbox"][0]) + float(self._tracks[ti]["bbox"][2])
                    )
                    if det_cx + 0.08 * float(img_w) < trk_cx:
                        continue
                    if det_cx - trk_cx > fwd_limit:
                        continue
                    used_trk.add(ti)
                    used_det.add(di)
                    self._apply_detection(
                        self._tracks[ti], raw_boxes[di], img_h, snap=True, match_kind="freq"
                    )
                    match_log.append("freq")

        used_pending = set()
        for di, box in enumerate(raw_boxes):
            if di in used_det:
                continue
            if self._queue_pending(box, used_pending):
                n_new += 1
                match_log.append("new")
                continue
            if len(self._tracks) < self.max_tracks:
                separate = all(
                    _box_iou(tuple(map(int, t["bbox"])), box) < self.SEPARATE_IOU
                    for t in self._tracks
                )
                if separate:
                    if self._confirm_new(box, match_tag="new"):
                        n_new += 1
                        match_log.append("new")
                    continue
            self._pending.append({"bbox": [float(v) for v in box]})

        self._pending = [
            p for i, p in enumerate(self._pending) if i not in used_pending
        ][: self.max_tracks]

        n_miss = 0
        for ti, track in enumerate(self._tracks):
            if ti not in used_trk:
                track["miss"] += 1
                n_miss += 1
                # Decay unused Y velocity so boxes do not drift on blank noise.
                track["v_y"] = 0.85 * float(track.get("v_y", 0.0) or 0.0)

        self._tracks = [t for t in self._tracks if t["miss"] <= self.max_miss]
        self._prune_off_screen(img_w, img_h)
        self.merge_overlapping(img_w, img_h)

        if raw_boxes:
            matched = [t for t in self._tracks if t["miss"] == 0]
            extras = [t for t in self._tracks if t["miss"] > 0]
            self._tracks = matched + extras
        elif not self._tracks:
            self._pending = []

        out = self._output(img_w, img_h)
        self.last_stats = {
            "n_tracks": len(out),
            "match": match_log,
            "n_new": n_new,
            "n_miss": n_miss,
        }
        return out

    def _output(self, img_w, img_h):
        out = []
        edge = self.EDGE_MARGIN
        for track in self._tracks:
            if self._off_screen(track["bbox"], img_w, img_h, edge):
                continue
            box = BboxTracker._clamp(track["bbox"], img_w, img_h)
            if box[2] <= edge and box[0] <= 1:
                continue
            out.append((box, track["id"]))
        return out


def class_color_for_label(label, class_id=0):
    """Stable BGR color per drone class for overlay drawing."""
    palette = [
        (0, 220, 120),
        (0, 180, 255),
        (255, 140, 40),
        (220, 80, 255),
        (80, 200, 255),
        (100, 255, 180),
        (180, 120, 255),
        (255, 100, 100),
        (120, 255, 255),
        (255, 220, 80),
    ]
    if not label:
        return palette[class_id % len(palette)]
    idx = abs(hash(str(label))) % len(palette)
    return palette[idx]


def detect_signal_bbox(spectrogram_data, img_shape, percentile=95):
    """Locate the high-energy drone signal region in a spectrogram.

    Args:
        spectrogram_data: Array shaped (time_frames, freq_bins).
        img_shape: Rendered waterfall image shape (h, w, ...).
        percentile: Energy percentile used as detection threshold.

    Returns:
        (x1, y1, x2, y2) pixel bbox, or None if no compact signal is found.
    """

    log_spec = np.log10(np.maximum(np.asarray(spectrogram_data).T, 1e-12))
    freq_bins, time_bins = log_spec.shape
    h, w = img_shape[:2]

    row_max = log_spec.max(axis=1)
    row_thr = np.percentile(row_max, max(percentile - 5, 80))
    if row_max.max() <= row_thr:
        return None

    peak_freq = int(np.argmax(row_max))
    f_lo = f_hi = peak_freq
    while f_lo > 0 and row_max[f_lo - 1] > row_thr * 0.65:
        f_lo -= 1
    while f_hi < freq_bins - 1 and row_max[f_hi + 1] > row_thr * 0.65:
        f_hi += 1

    min_freq_bins = max(8, int(freq_bins * 0.04))
    if f_hi - f_lo + 1 < min_freq_bins:
        center = (f_lo + f_hi) // 2
        half = min_freq_bins // 2
        f_lo = max(0, center - half)
        f_hi = min(freq_bins - 1, f_lo + min_freq_bins - 1)

    band = log_spec[f_lo:f_hi + 1, :]
    col_max = band.max(axis=0)
    col_thr = np.percentile(col_max, 70)
    time_active = col_max > col_thr
    if time_active.sum() < max(8, int(time_bins * 0.04)):
        return None

    time_idx = np.where(time_active)[0]
    t_lo, t_hi = int(time_idx.min()), int(time_idx.max())
    freq_height = f_hi - f_lo + 1
    time_width = t_hi - t_lo + 1
    if time_width / max(freq_height, 1) < 1.2:
        return None
    if time_width * freq_height > freq_bins * time_bins * 0.35:
        return None

    x1 = int(t_lo / time_bins * w)
    x2 = int((t_hi + 1) / time_bins * w)
    y1 = h - int((f_hi + 1) / freq_bins * h)
    y2 = h - int(f_lo / freq_bins * h)

    pad_x = max(2, int((x2 - x1) * 0.02))
    pad_y = max(2, int((y2 - y1) * 0.2))
    x1 = max(0, x1 - pad_x)
    x2 = min(w, x2 + pad_x)
    y1 = max(0, y1 - pad_y)
    y2 = min(h, y2 + pad_y)

    box_w = x2 - x1
    box_h = y2 - y1
    if box_w <= 4 or box_h <= 4:
        return None
    if box_h < h * 0.02:
        return None
    if box_w / w > 0.92 and box_h / h < 0.08:
        return None
    if box_w / max(box_h, 1) < 1.2:
        return None

    return x1, y1, x2, y2


def short_display_label(label):
    """Compact on-screen names for demo overlays."""
    if not label:
        return ""
    key = str(label).strip()
    mapping = {
        "DJIAVATA2": "Avata2",
        "DJIFPVCOMBO": "FPV",
        "DJIMAVIC3PRO": "Mavic3",
        "DJIMINI3": "Mini3",
        "DJIMINI4PRO": "Mini4",
        "YunZhuo-H16": "YunZhuo",
        "YUNZHUO H16": "YunZhuo",
        "YUNZHUO-H16": "YunZhuo",
    }
    if key in mapping:
        return mapping[key]
    compact = key.replace("DJI", "").replace("_", " ").replace("-", " ").strip()
    return compact[:12] if compact else key[:12]


def annotate_signal_bbox(img,
                         bbox,
                         label,
                         class_id=1,
                         probability=None,
                         box_color=None,
                         text_color=None,
                         style="official",
                         label_slot=0,
                         tight_attach=False):
    """Draw RFUAV-style detection overlay with opaque label chip.

    tight_attach: glue chip to the box top edge (no stacked slot offset); used by
    offline export so labels do not float away from the signal frame.
    """

    x1, y1, x2, y2 = map(int, bbox)
    h, w = img.shape[:2]
    if style == "official":
        box_color = (0, 220, 255)  # amber box, readable on jet waterfall
        text_color = (255, 255, 255)
        chip_bg = (0, 0, 0)
    else:
        if box_color is None:
            box_color = class_color_for_label(label, class_id)
        if text_color is None:
            text_color = (255, 255, 255)
        chip_bg = (0, 0, 0)

    line_width = max(2, w // 480)
    cv2.rectangle(img, (x1, y1), (x2, y2), box_color, line_width, cv2.LINE_AA)

    short = short_display_label(label)
    if probability is not None:
        label_text = "%s %.0f%%" % (short, float(probability))
    else:
        label_text = short

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.50, min(0.75, w / 1500.0)) if tight_attach else max(0.55, min(0.85, w / 1400.0))
    thickness = max(1, int(round(font_scale * 1.6)))
    (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
    pad_x = max(5, text_h // 3)
    pad_y = max(3, text_h // 5)
    chip_h = text_h + baseline + 2 * pad_y
    chip_w = text_w + 2 * pad_x

    # Prefer flush above the box; fall back to inside top edge, then below.
    gap = 1 if tight_attach else 4
    slot = 0 if tight_attach else (int(label_slot) % 4)
    chip_x1 = max(0, min(x1, w - chip_w - 1))
    chip_y2 = y1 - gap - slot * (chip_h + 4)
    chip_y1 = chip_y2 - chip_h
    if chip_y1 < 0:
        # Sit just inside the top of the box so chip stays attached.
        chip_y1 = max(0, min(y1 + 1, h - chip_h - 1))
        chip_y2 = chip_y1 + chip_h
        if chip_y2 > y2 - 2 and (y2 - y1) < chip_h + 4:
            chip_y1 = min(h - chip_h - 1, y2 + gap + slot * (chip_h + 4))
            chip_y2 = chip_y1 + chip_h

    # Fully opaque label chip (no alpha blending through spectrogram).
    cv2.rectangle(img, (chip_x1, chip_y1), (chip_x1 + chip_w, chip_y2), chip_bg, -1)
    cv2.rectangle(img, (chip_x1, chip_y1), (chip_x1 + chip_w, chip_y2), box_color, 1, cv2.LINE_AA)
    text_org = (chip_x1 + pad_x, chip_y2 - pad_y - baseline)
    cv2.putText(
        img,
        label_text,
        text_org,
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )
    return img


def put_res_on_img(img,
                   text,
                   probability=0.0,
                   position=None,
                   font_scale=None,
                   color=(255, 255, 255),
                   thickness=None):

    """Adds text result on an image.

    Args:
        img: Image to add text to.
        text (str): Text to add.
        probability (float): Probability value to display alongside the text.
        position (tuple): Position of the text on the image. Auto-scaled if None.
        font_scale (float): Font scale of the text. Auto-scaled if None.
        color (tuple): Color of the text (BGR).
        thickness (int): Thickness of the text. Auto-scaled if None.

    Returns:
        Image with added text.
    """

    h, w = img.shape[:2]
    if font_scale is None:
        font_scale = max(h, w) / 400.0
    if thickness is None:
        thickness = max(2, int(font_scale * 1.2))
    if position is None:
        position = (int(w * 0.02), int(h * 0.06))

    label_text = f"{text} {probability:.2f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
    x, y = position
    pad = max(4, int(text_h * 0.25))

    cv2.rectangle(
        img,
        (x - pad, y - text_h - pad),
        (x + text_w + pad, y + baseline + pad),
        (0, 0, 0),
        -1,
    )

    outline = max(thickness + 1, int(font_scale * 0.5))
    for dx, dy in ((-2, -2), (-2, 2), (2, -2), (2, 2)):
        cv2.putText(
            img,
            label_text,
            (x + dx, y + dy),
            font,
            font_scale,
            (0, 0, 0),
            outline,
            cv2.LINE_AA,
        )
    cv2.putText(
        img,
        label_text,
        (x, y),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )

    return img


# for test ------------------------------------------------------------------------------------------------------------
def main():
    cfg_path = '../example/two_stage/sample.json'
    TwoStagesDetector(cfg=cfg_path)


if __name__ == '__main__':
    main()