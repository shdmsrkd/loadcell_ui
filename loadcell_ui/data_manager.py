import math
from typing import List
from collections import deque

class LoadCellAnalyzer:
    def __init__(self, num_channels: int = 8, filter_size: int = 30000):
        self.num_channels = num_channels

        # 영점 기준 값: 각 채널의 현재 Raw 값을 저장하여, Tare 시 사용됩니다.
        self.offsets: List[float] = [0.0] * num_channels

        # 캘리브레이션 계수: (Raw 변화량) / (실제 무게) = Scale Factor (N/Raw Unit)
        self.scale_factors: List[float] = [1.0] * num_channels

        # 이동 평균 필터용 히스토리 (빠른 반응을 위해 100개)
        self.raw_history = [deque(maxlen=filter_size) for _ in range(num_channels)]
        self.filtered_raw: List[float] = [0.0] * num_channels

        # 캘리브레이션용 안정화 버퍼 (최근 50개 샘플)
        self.calib_stable_size = 50
        self.calib_history = [deque(maxlen=self.calib_stable_size) for _ in range(num_channels)]

        # 변화율 계산용 이전 값 저장
        self.previous_processed_data: List[float] = [0.0] * num_channels

        # 힘 적분 계산용 (누적 합)
        self.force_integral: List[float] = [0.0] * num_channels

    def set_tare(self, raw_data: List[float]) -> bool:
        if len(raw_data) == self.num_channels:
            self.offsets = list(raw_data)
            return True
        else:
            print(f"[Tare Error]: Tare data length ({len(raw_data)}) is different from number of channels ({self.num_channels}).")
            return False

    def reset_tare(self) -> bool:
        """영점(Tare)을 초기 상태로 리셋합니다."""
        self.offsets = [0.0] * self.num_channels
        print("[Reset]: Tare offsets have been reset to zero.")
        return True

    def reset_force_integral(self) -> bool:
        """힘 적분 값을 초기화합니다."""
        self.force_integral = [0.0] * self.num_channels
        print("[Reset]: Force integral values have been reset to zero.")
        return True

    def calibrate_selected_channels(self, filtered_data: List[float], weight_g: float, selected_channels: List[int], label: str) -> bool:
        """
        선택된 채널만 캘리브레이션
        - selected_channels: 채널 인덱스 리스트 (0-7)
        - 안정화를 위해 최근 샘플들의 평균 사용
        """
        if len(filtered_data) != self.num_channels:
            print(f"[Calibration Error]: Data length mismatch")
            return False

        if not selected_channels:
            print("[Calibration Error]: No channels selected")
            return False

        success_count = 0
        for i in selected_channels:
            if i < 0 or i >= self.num_channels:
                print(f"[Ch {i+1}] Error: Invalid channel index")
                continue

            # 최소 30개 샘플 필요 (3초 정도)
            if len(self.calib_history[i]) < 30:
                print(f"[Ch {i+1}] Warning: Not enough samples (need 30+, have {len(self.calib_history[i])})")
                print(f"[Ch {i+1}] Tip: Wait 3 seconds after placing weight")
                continue

            # 데이터 안정성 검사 (표준편차)
            data_list = list(self.calib_history[i])
            mean_value = sum(data_list) / len(data_list)
            variance = sum((x - mean_value) ** 2 for x in data_list) / len(data_list)
            std_dev = math.sqrt(variance)

            # 표준편차가 평균의 10%보다 크면 불안정하다고 판단 (완화)
            if abs(mean_value) > 10 and std_dev > abs(mean_value) * 0.1:
                print(f"[Ch {i+1}] Warning: Data unstable (std={std_dev:.2f}, mean={mean_value:.2f})")
                print(f"[Ch {i+1}] Tip: Keep weight stable and wait longer")
                continue

            # 중앙값 사용 (이상치에 강함)
            sorted_data = sorted(data_list)
            median_value = sorted_data[len(sorted_data) // 2]

            # 중앙값 근처의 중간 50% 데이터만 사용 (극단값 제거)
            q1_idx = len(sorted_data) // 4
            q3_idx = (len(sorted_data) * 3) // 4
            trimmed_data = sorted_data[q1_idx:q3_idx]
            stable_value = sum(trimmed_data) / len(trimmed_data)

            # delta = raw_weight - offset
            delta = stable_value - self.offsets[i]

            # if abs(delta) < 2.0:  # 최소 변화량 체크
            #     print(f"[Ch {i+1}] Warning: Delta too small ({delta:.2f}), weight not detected")
            #     continue

            # scale = delta / weight_g
            self.scale_factors[i] = delta / weight_g

            print(f"[Ch {i+1}] Calibration SUCCESS:")
            print(f"  - Stable value: {stable_value:.2f} (std: {std_dev:.2f})")
            print(f"  - Delta: {delta:.2f}, Scale: {self.scale_factors[i]:.4f} ADC/g")
            success_count += 1

        if success_count > 0:
            print(f"[Calibration] Successfully calibrated {success_count}/{len(selected_channels)} selected channels for {label}")
            return True
        else:
            print("[Calibration Error] No selected channels were calibrated")
            return False

    def process_data(self, raw_data: List[float]) -> tuple:
        if len(raw_data) != self.num_channels:
            print(f"[Analyzer Error] The Process data length ({len(raw_data)}) is invalid.")
            # 오류 시 빈 리스트 반환
            return [0.0] * self.num_channels, [0.0] * self.num_channels

        Tared_data: List[float] = []
        processed_data: List[float] = []

        for i in range(self.num_channels):
            # 이동 평균 필터
            self.raw_history[i].append(raw_data[i])
            self.filtered_raw[i] = sum(self.raw_history[i]) / len(self.raw_history[i])

            # 캘리브레이션용 안정화 히스토리 업데이트
            self.calib_history[i].append(self.filtered_raw[i])

            # 영점 조절 (Tare)
            zeroed_value = self.filtered_raw[i] - self.offsets[i]
            Tared_data.append(zeroed_value)

            # 캘리브레이션 (Calibration)
            # weight (g) = zeroed_value / scale
            if self.scale_factors[i] != 0:
                weight_g = zeroed_value / self.scale_factors[i]
                final_value = weight_g
            else:
                final_value = 0.0

            processed_data.append(final_value)

            # 힘 적분 계산 (누적 합 - 단위: g*sample)
            self.force_integral[i] += final_value

        # 이전 값 업데이트 (변화율 계산용)
        self.previous_processed_data = processed_data.copy()

        return Tared_data, processed_data

    def calculate_rate_of_change(self, processed_data: List[float]) -> List[float]:
        """
        변화율 계산 (현재 값 - 이전 값)
        단위: g/sample
        """
        rate_of_change = []
        for i in range(self.num_channels):
            rate = processed_data[i] - self.previous_processed_data[i]
            rate_of_change.append(rate)
        return rate_of_change

    def get_force_integral(self) -> List[float]:
        """
        누적된 힘 적분 값 반환
        단위: g*sample (시간 정보가 있다면 g*s로 변환 가능)
        """
        return self.force_integral.copy()
