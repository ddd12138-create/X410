"""Incremental waterfall spectrogram generator for real-time display."""

from __future__ import annotations

from threading import Lock
from typing import Iterator, Optional, Tuple, Union

import numpy as np

from graphic.RawDataProcessor import (
    _LRUFFTCache,
    _compute_fft_frame,
    _compute_fft_frames_batch,
    spectrogram_to_bgr,
)


class IQFileSource:
    """Memory-map IQ file for fast startup on large captures."""

    def __init__(self, path: str):
        self.path = path
        self._raw = np.memmap(path, dtype=np.float32, mode="r")
        self._n_complex = len(self._raw) // 2

    def segment(self, start: int, count: int) -> np.ndarray:
        i0 = start * 2
        chunk = self._raw[i0 : i0 + count * 2]
        return chunk[::2] + chunk[1::2] * 1j

    def contiguous_block(self, sample_start: int, sample_count: int) -> np.ndarray:
        i0 = sample_start * 2
        chunk = self._raw[i0 : i0 + sample_count * 2]
        if len(chunk) < sample_count * 2:
            return np.array([], dtype=np.complex64)
        return chunk[::2] + chunk[1::2] * 1j

    @property
    def num_samples(self) -> int:
        return self._n_complex


class RingBufferSource:
    """Append-only complex IQ ring buffer fed by UHD or other live sources."""

    def __init__(self, capacity_samples: int = 50_000_000):
        self.capacity = capacity_samples
        self._buf = np.zeros(capacity_samples, dtype=np.complex64)
        self._size = 0
        self._lock = Lock()

    def append(self, chunk: np.ndarray):
        chunk = np.asarray(chunk, dtype=np.complex64).ravel()
        if chunk.size == 0:
            return
        with self._lock:
            n = chunk.size
            if n >= self.capacity:
                self._buf[:] = chunk[-self.capacity :]
                self._size = self.capacity
                return
            if self._size + n > self.capacity:
                drop = self._size + n - self.capacity
                self._buf[: self._size - drop] = self._buf[drop : self._size]
                self._size -= drop
            self._buf[self._size : self._size + n] = chunk
            self._size += n

    def segment(self, start: int, count: int) -> np.ndarray:
        with self._lock:
            end = min(start + count, self._size)
            if start >= self._size:
                return np.array([], dtype=np.complex64)
            return self._buf[start:end].copy()

    def contiguous_block(self, sample_start: int, sample_count: int) -> np.ndarray:
        with self._lock:
            end = min(sample_start + sample_count, self._size)
            if sample_start >= self._size:
                return np.array([], dtype=np.complex64)
            return self._buf[sample_start:end].copy()

    @property
    def num_samples(self) -> int:
        with self._lock:
            return self._size


class StreamingWaterfall:
    """Waterfall generator aligned with RFUAV official IQ demo pipeline.

    display_mode:
      - snapshot: sliding window like waterfall_spectrogram_optimized (README demo)
      - rolling:  column-scroll live waterfall
    """

    def __init__(
        self,
        source: Union[str, np.ndarray, IQFileSource, RingBufferSource],
        fft_size: int = 256,
        fs: float = 100e6,
        time_scale: int = 384,
        frame_gap: int = 128,
        width: int = 1280,
        height: int = 720,
        display_mode: str = "snapshot",
        use_gpu: bool = False,
    ):
        self.fft_size = fft_size
        self.fs = fs
        self.history = max(64, time_scale)
        self.scroll = max(1, frame_gap)
        self.width = width
        self.height = height
        self.display_mode = display_mode if display_mode in ("snapshot", "rolling") else "snapshot"
        self.use_gpu = bool(use_gpu)
        self.window = np.hanning(fft_size).astype(np.float32)
        self._color_state: dict = {}
        self._spec = np.zeros((self.history, fft_size), dtype=np.float32)
        self._write_idx = 0
        self._filled = 0
        self._small_cursor = 0
        self._eof = False

        if isinstance(source, str):
            self._file_source = IQFileSource(source)
            self._live = False
        elif isinstance(source, RingBufferSource):
            self._file_source = None
            self._ring = source
            self._live = True
        elif isinstance(source, IQFileSource):
            self._file_source = source
            self._live = False
        elif isinstance(source, np.ndarray):
            self._file_source = _ArraySource(source)
            self._live = False
        else:
            raise ValueError("source must be path, ndarray, IQFileSource, or RingBufferSource")

        self._fft_cache = _LRUFFTCache(max_entries=max(4096, self.history * 8))
        self._cache_lock = Lock()
        self._init_cursor()

    def _num_samples(self) -> int:
        if self._live:
            return self._ring.num_samples
        return self._file_source.num_samples

    def _max_small_frames(self) -> int:
        return max(0, self._num_samples() // self.fft_size)

    def _get_segment(self, sample_idx: int) -> np.ndarray:
        if self._live:
            return self._ring.segment(sample_idx, self.fft_size)
        return self._file_source.segment(sample_idx, self.fft_size)

    def _get_contiguous_block(self, sample_start: int, sample_count: int) -> np.ndarray:
        if self._live:
            return self._ring.contiguous_block(sample_start, sample_count)
        return self._file_source.contiguous_block(sample_start, sample_count)

    def _fft_row(self, small_frame_idx: int) -> Optional[np.ndarray]:
        seg = self._get_segment(small_frame_idx * self.fft_size)
        if len(seg) < self.fft_size:
            return None
        _, magnitude = _compute_fft_frame(
            seg, self.fft_size, self.window, small_frame_idx, self._fft_cache, self._cache_lock
        )
        return magnitude

    def _fft_rows_batch(self, start_small_frame: int, count: int) -> list:
        if count <= 0:
            return []
        block = self._get_contiguous_block(start_small_frame * self.fft_size, count * self.fft_size)
        if len(block) < count * self.fft_size:
            rows = []
            for idx in range(start_small_frame, start_small_frame + count):
                row = self._fft_row(idx)
                if row is None:
                    break
                rows.append(row)
            return rows
        return _compute_fft_frames_batch(
            block, self.fft_size, self.window, start_small_frame, self._fft_cache, self._cache_lock
        )

    def _init_cursor(self):
        if self.display_mode == "snapshot":
            self._small_cursor = min(self.history, self._max_small_frames())
            if self._small_cursor < max(16, self.history // 4):
                self._eof = not self._live
                return
            rows = self._fft_rows_batch(0, self._small_cursor)
            for row in rows:
                self._append_row(row)
            return
        self._prefill()

    def _append_row(self, row: np.ndarray):
        self._spec[self._write_idx] = row
        self._write_idx = (self._write_idx + 1) % self.history
        self._filled = min(self._filled + 1, self.history)

    def _ordered_spec(self) -> np.ndarray:
        if self._filled < self.history:
            return self._spec[: self._filled]
        start = self._write_idx
        return np.vstack([self._spec[start:], self._spec[:start]])

    def _prefill(self):
        target = min(self.history, max(1, self._max_small_frames() - 1))
        rows = self._fft_rows_batch(self._small_cursor, target)
        for row in rows:
            self._append_row(row)
        self._small_cursor += len(rows)
        if len(rows) < target and not self._live:
            self._eof = True

    def reset(self):
        self._spec.fill(0)
        self._write_idx = 0
        self._filled = 0
        self._small_cursor = 0
        self._eof = False
        self._fft_cache.clear()
        self._color_state.clear()
        self._init_cursor()

    def _render(self, spec: np.ndarray, copy_spec: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        bgr = spectrogram_to_bgr(
            spec,
            width=self.width,
            height=self.height,
            color_state=self._color_state,
            style="official",
            use_gpu=self.use_gpu,
        )
        return bgr, (spec.copy() if copy_spec else spec)

    def _advance_rows(self, count: int) -> int:
        rows = self._fft_rows_batch(self._small_cursor, count)
        advanced = 0
        for row in rows:
            self._append_row(row)
            self._small_cursor += 1
            advanced += 1
        return advanced

    def _next_frame_snapshot(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self._eof and not self._live:
            return None

        min_rows = max(16, self.history // 4)
        if self._filled < min_rows:
            if self._live:
                return None
            self._eof = True
            return None

        result = self._render(self._ordered_spec())
        advanced = self._advance_rows(self.scroll)
        if advanced == 0 and self._live and self._filled < min_rows:
            return None
        if not self._live and self._small_cursor > self._max_small_frames():
            self._eof = True
        return result

    def _next_frame_rolling(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self._eof and not self._live:
            return None

        advanced = self._advance_rows(self.scroll)
        if advanced == 0:
            return None

        return self._render(self._ordered_spec())

    def next_frame(self, copy_spec: bool = True) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self.display_mode == "snapshot":
            frame = self._next_frame_snapshot()
        else:
            frame = self._next_frame_rolling()
        if frame is None:
            return None
        bgr, spec = frame
        if copy_spec:
            return bgr, spec.copy()
        return bgr, spec

    def iter_frames(self, loop: bool = False) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        while True:
            frame = self.next_frame()
            if frame is None:
                if loop and not self._live:
                    self.reset()
                    continue
                break
            yield frame

    def total_frames(self) -> int:
        usable = max(0, self._max_small_frames() - self.history)
        if usable <= 0:
            return 1
        return max(1, usable // self.scroll)


class _ArraySource:
    def __init__(self, data: np.ndarray):
        self._data = np.asarray(data)

    def segment(self, start: int, count: int) -> np.ndarray:
        return self._data[start : start + count]

    def contiguous_block(self, sample_start: int, sample_count: int) -> np.ndarray:
        return self._data[sample_start : sample_start + sample_count]

    @property
    def num_samples(self) -> int:
        return len(self._data)
