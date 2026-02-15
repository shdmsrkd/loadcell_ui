"""
LoadCell 데이터 필터링 모듈
다양한 필터 알고리즘 제공: EMA, Butterworth, Notch, Savitzky-Golay, LPF
"""

import numpy as np
from scipy import signal
from collections import deque
from typing import List, Deque


class FilterType:
    """필터 타입 정의"""
    NONE = 0
    EMA = 1           # 지수 평활법 (Exponential Moving Average)
    BUTTERWORTH = 2   # 버터워스 필터
    NOTCH = 3         # 노치 필터
    SAVGOL = 4        # 사비츠키-골레이 필터
    LPF = 5           # 저역 통과 필터 (Low Pass Filter)


class ExponentialMovingAverage:
    """지수 평활법 (EMA) 필터"""

    def __init__(self, alpha: float = 0.2):
        """
        Args:
            alpha: 평활 계수 (0~1), 작을수록 더 부드러움
        """
        self.alpha = alpha
        self.value = None

    def filter(self, new_value: float) -> float:
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.alpha * new_value + (1 - self.alpha) * self.value
        return self.value

    def reset(self):
        self.value = None


class ButterworthFilter:
    """버터워스 저역 통과 필터"""

    def __init__(self, order: int = 2, cutoff_freq: float = 2.0, sampling_rate: float = 100.0):
        """
        Args:
            order: 필터 차수
            cutoff_freq: 차단 주파수 (Hz)
            sampling_rate: 샘플링 주파수 (Hz)
        """
        self.order = order
        self.cutoff_freq = cutoff_freq
        self.sampling_rate = sampling_rate

        # 버터워스 필터 계수 계산
        nyquist = 0.5 * sampling_rate
        normal_cutoff = cutoff_freq / nyquist
        # normal_cutoff이 0과 1 사이인지 확인
        if normal_cutoff >= 1.0:
            normal_cutoff = 0.99
        elif normal_cutoff <= 0.0:
            normal_cutoff = 0.01
        self.b, self.a = signal.butter(order, normal_cutoff, btype='low', analog=False)

        # 초기 상태
        self.zi = signal.lfilter_zi(self.b, self.a)
        self.initialized = False

    def filter(self, new_value: float) -> float:
        if not self.initialized:
            self.zi = self.zi * new_value
            self.initialized = True

        filtered, self.zi = signal.lfilter(self.b, self.a, [new_value], zi=self.zi)
        return filtered[0]

    def reset(self):
        self.zi = signal.lfilter_zi(self.b, self.a)
        self.initialized = False


class NotchFilter:
    """노치 필터 (특정 주파수 제거)"""

    def __init__(self, notch_freq: float = 50.0, quality_factor: float = 30.0, sampling_rate: float = 100.0):
        """
        Args:
            notch_freq: 제거할 주파수 (Hz)
            quality_factor: Q 팩터 (높을수록 좁은 대역)
            sampling_rate: 샘플링 주파수 (Hz)
        """
        self.notch_freq = notch_freq
        self.quality_factor = quality_factor
        self.sampling_rate = sampling_rate

        # 노치 필터 계수 계산
        nyquist = 0.5 * sampling_rate
        w0 = notch_freq / nyquist
        self.b, self.a = signal.iirnotch(w0, quality_factor)

        # 초기 상태
        self.zi = signal.lfilter_zi(self.b, self.a)
        self.initialized = False

    def filter(self, new_value: float) -> float:
        if not self.initialized:
            self.zi = self.zi * new_value
            self.initialized = True

        filtered, self.zi = signal.lfilter(self.b, self.a, [new_value], zi=self.zi)
        return filtered[0]

    def reset(self):
        self.zi = signal.lfilter_zi(self.b, self.a)
        self.initialized = False


class SavitzkyGolayFilter:
    """사비츠키-골레이 필터 (다항식 평활화)"""

    def __init__(self, window_size: int = 11, poly_order: int = 3):
        """
        Args:
            window_size: 윈도우 크기 (홀수여야 함)
            poly_order: 다항식 차수
        """
        if window_size % 2 == 0:
            window_size += 1
        self.window_size = window_size
        self.poly_order = poly_order
        self.buffer: Deque[float] = deque(maxlen=window_size)

    def filter(self, new_value: float) -> float:
        self.buffer.append(new_value)

        if len(self.buffer) < self.window_size:
            return new_value

        # 사비츠키-골레이 필터 적용
        filtered = signal.savgol_filter(list(self.buffer), self.window_size, self.poly_order)
        return filtered[-1]

    def reset(self):
        self.buffer.clear()


class LowPassFilter:
    """1차 저역 통과 필터 (RC 필터)"""

    def __init__(self, cutoff_freq: float = 2.0, sampling_rate: float = 100.0):
        """
        Args:
            cutoff_freq: 차단 주파수 (Hz)
            sampling_rate: 샘플링 주파수 (Hz)
        """
        dt = 1.0 / sampling_rate
        rc = 1.0 / (2.0 * np.pi * cutoff_freq)
        self.alpha = dt / (rc + dt)
        self.value = None

    def filter(self, new_value: float) -> float:
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.value + self.alpha * (new_value - self.value)
        return self.value

    def reset(self):
        self.value = None


class MultiChannelFilter:
    """다중 채널 필터 관리 클래스"""

    def __init__(self, num_channels: int = 8):
        self.num_channels = num_channels

        # 각 필터 타입별로 채널당 필터 인스턴스 생성
        self.ema_filters = [ExponentialMovingAverage(alpha=0.2) for _ in range(num_channels)]
        self.butterworth_filters = [ButterworthFilter(order=2, cutoff_freq=2.0, sampling_rate=100.0)
                                    for _ in range(num_channels)]
        self.notch_filters = [NotchFilter(notch_freq=50.0, quality_factor=30.0, sampling_rate=100.0)
                             for _ in range(num_channels)]
        self.savgol_filters = [SavitzkyGolayFilter(window_size=11, poly_order=3)
                              for _ in range(num_channels)]
        self.lpf_filters = [LowPassFilter(cutoff_freq=2.0, sampling_rate=100.0)
                           for _ in range(num_channels)]

    def apply_filter(self, data: List[float], filter_type: int) -> List[float]:
        """
        지정된 필터를 모든 채널에 적용

        Args:
            data: 입력 데이터 (채널별)
            filter_type: 적용할 필터 타입

        Returns:
            필터링된 데이터
        """
        if len(data) != self.num_channels:
            return data

        filtered_data = []

        for i in range(self.num_channels):
            if filter_type == FilterType.NONE:
                filtered_data.append(data[i])
            elif filter_type == FilterType.EMA:
                filtered_data.append(self.ema_filters[i].filter(data[i]))
            elif filter_type == FilterType.BUTTERWORTH:
                filtered_data.append(self.butterworth_filters[i].filter(data[i]))
            elif filter_type == FilterType.NOTCH:
                filtered_data.append(self.notch_filters[i].filter(data[i]))
            elif filter_type == FilterType.SAVGOL:
                filtered_data.append(self.savgol_filters[i].filter(data[i]))
            elif filter_type == FilterType.LPF:
                filtered_data.append(self.lpf_filters[i].filter(data[i]))
            else:
                filtered_data.append(data[i])

        return filtered_data

    def reset_all(self):
        """모든 필터 초기화"""
        for i in range(self.num_channels):
            self.ema_filters[i].reset()
            self.butterworth_filters[i].reset()
            self.notch_filters[i].reset()
            self.savgol_filters[i].reset()
            self.lpf_filters[i].reset()

    def reset_filter(self, filter_type: int):
        """특정 타입의 필터만 초기화"""
        for i in range(self.num_channels):
            if filter_type == FilterType.EMA:
                self.ema_filters[i].reset()
            elif filter_type == FilterType.BUTTERWORTH:
                self.butterworth_filters[i].reset()
            elif filter_type == FilterType.NOTCH:
                self.notch_filters[i].reset()
            elif filter_type == FilterType.SAVGOL:
                self.savgol_filters[i].reset()
            elif filter_type == FilterType.LPF:
                self.lpf_filters[i].reset()

    def reset_all_filters(self):
        """모든 필터 초기화 (reset_all의 별칭)"""
        self.reset_all()
