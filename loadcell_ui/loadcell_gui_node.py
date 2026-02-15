import sys
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from threading import Thread
from collections import deque

from std_msgs.msg import String
# PyQt5 모듈
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout
from PyQt5.QtCore import pyqtSignal, Qt

# Matplotlib 모듈
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from .data_manager import LoadCellAnalyzer
from .loadcell_monitor_form import Ui_MainWindow
from .filter import MultiChannelFilter, FilterType

"""
LoadCell Input Data Ex)
Right LC: 42218 -115259 81541 -71258 | Left LC: 0 0 0 0
"""

class LoadCellDataSubscriber(Node):
    """ROS2 Subscriber Node"""

    def __init__(self, signal_emitter):
        super().__init__('loadcell_subscriber')
        self.gui_signal = signal_emitter

        self.subscription = self.create_subscription(
            String,
            'SerialReciver2ui',
            self.listener_callback,
            50
        )

    def listener_callback(self, msg):
        """ROS2 메시지를 받아 8개의 Float 값으로 파싱하는 함수"""
        data_str = msg.data.strip()

        if data_str.startswith("Right LC: "):
            cleaned_str = data_str[len("Right LC: "):].strip()
        else:
            return

        if '| Left LC:' in cleaned_str:
            parts = cleaned_str.split('| Left LC:', 1)
            all_values_str = parts[0].strip() + ' ' + parts[1].strip()
        else:
            return

        string_values =  all_values_str.split()

        """
        LoadCell Output Data Ex)
        42218 -115259 81541 -71258 0 0 0 0
        """

        force_values = []
        try:
            for val in string_values:
                force_values.append(float(val))
        except ValueError:
            self.get_logger().error(f'Failed to convert one value to float: {all_values_str}')
            return

        if len(force_values) == 8:
            right_forces = force_values[0:4]
            left_forces = force_values[4:8]

            final_data = left_forces + right_forces

            # GUI로 신호 전송
            self.gui_signal.emit(final_data)

        else:
            self.get_logger().warn(f'Parsed array count is not 8: {len(force_values)}')


class LoadCellGUI(QMainWindow, Ui_MainWindow):
    """
    LoadCell 모니터링 GUI 메인 클래스

    주요 기능:
    - 8채널 로드셀 데이터 실시간 표시
    - Tare(영점) 설정 및 그래프 표시
    - 개별 채널 캘리브레이션 (100g, 200g, 500g, 1000g, 사용자 정의)
    """

    # ROS2 Subscriber에서 데이터를 받을 시그널
    update_signal = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.setupUi(self)

        # ========== 데이터 분석기 ==========
        self.analyzer = LoadCellAnalyzer()

        # ========== 필터 ==========
        self.multi_filter = MultiChannelFilter(num_channels=8)
        self.active_filters = set()  # 활성화된 필터 목록

        # ========== UI 위젯 리스트 ==========
        self.row_labels = []              # Raw 데이터 표시용
        self.zero_labels = []         # Tare 데이터 표시용
        self.offset_labels = []       # Offset 값 표시용
        self.processed_labels = []    # 최종 결과(g) 표시용

        # ========== 데이터 버퍼 ==========
        self.current_raw_data = []
        self.current_filtered_data = []
        self.tared_data_history = [deque(maxlen=1000) for _ in range(8)]
        self.calibrated_data_history = [deque(maxlen=1000) for _ in range(8)]  # 캘리브레이션 플롯용

        # ========== Tare 플롯 관련 ==========
        self.plot_enabled = False
        self.plot_update_counter = 0
        self.plot_update_interval = 10
        self.tared_plot_lines = []
        self.tared_figures = []
        self.tared_canvases = []
        self.tared_axes = []

        # ========== 캘리브레이션 플롯 관련 ==========
        self.calib_plot_enabled = False
        self.calib_plot_update_counter = 0
        self.calib_plot_lines = []
        self.calib_figures = []
        self.calib_canvases = []
        self.calib_axes = []

        # ========== 필터 플롯 관련 ==========
        self.filter_plot_enabled = False
        self.filter_plot_update_counter = 0
        self.filter_plot_interval = 10
        self.filter_data_history = [deque(maxlen=1000) for _ in range(8)]  # 필터링된 데이터 저장
        self.original_data_history = deque(maxlen=1000)  # 원본 데이터 (선택된 채널)
        self.filter_figure = None
        self.filter_canvas = None
        self.filter_ax1 = None  # 원본 데이터 그래프
        self.filter_ax2 = None  # 필터링된 데이터 그래프
        self.filter_line_original = None
        self.filter_line_filtered = None
        self.selected_lc_for_filter = 0  # 필터 플롯용 선택된 LC (0-7)
        self.filter_label = None  # 필터 이름 표시용 레이블
        self.use_raw_data_for_filter = False  # True: raw_data 사용, False: final_data 사용

        # ========== Analysis Graph 플롯 관련 ==========
        self.analysis_plot_enabled = False
        self.analysis_plot_update_counter = 0
        self.analysis_plot_interval = 10
        self.rate_of_change_history = [deque(maxlen=1000) for _ in range(8)]  # 변화율 히스토리
        self.force_integral_history = [deque(maxlen=1000) for _ in range(8)]  # 힘 적분 히스토리
        self.analysis_figure = None
        self.analysis_canvas = None
        self.analysis_ax1 = None  # 변화율 그래프
        self.analysis_ax2 = None  # 힘 적분 그래프
        self.analysis_line_rate = None
        self.analysis_line_integral = None
        self.selected_lc_for_analysis = 0  # Analysis 플롯용 선택된 LC (0-7)
        self.show_rate_of_change = False  # 변화율 표시 여부
        self.show_force_integral = False  # 힘 적분 표시 여부

        # ========== 캘리브레이션 상태 ==========
        self.calibration_active = False
        self.slider_weight_value = 100.0  # 기본 무게값 (g)
        self.selected_channel = None      # 선택된 채널 (0-7 또는 None)
        self.calibrated_channels = set()  # 캘리브레이션 완료 채널

        # ========== 초기화 ==========
        self._initialize_ui()
        self._initialize_ros2()

    def _initialize_ui(self):
        """UI 초기화 및 연결"""
        self.setup_widget_access()
        self.setup_tared_plot_widget()
        self.setup_calibration_plot_widget()  # 캘리브레이션 플롯 설정
        self.setup_filter_plot_widget()  # 필터 플롯 설정 추가
        self.setup_analysis_plot_widget()  # Analysis 플롯 설정 추가
        self.init_ui()
        self.update_signal.connect(self.update_loadcell_values)
        self.button_connect()

    def _initialize_ros2(self):
        """ROS2 노드 및 스레드 초기화"""
        self.ros_node = LoadCellDataSubscriber(self.update_signal)
        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.ros_node)
        self.executor_thread = Thread(
            target=rclpy.spin,
            args=(self.ros_node, self.executor),
            daemon=True
        )
        self.executor_thread.start()

    # ==================== UI 설정 ====================

    def init_ui(self):
        """기본 UI 설정"""
        self.setWindowTitle("ROS2 LoadCell Monitor (std_msgs)")

        # 탭 변경 이벤트 연결
        tab_widget = getattr(self, 'tabWidget', None) or getattr(self, 'TabWidget', None)
        if tab_widget:
            tab_widget.currentChanged.connect(self.on_tab_changed)
        else:
            print("경고: 탭 위젯을 찾을 수 없습니다.")

    def setup_widget_access(self):
        """UI 위젯 참조 설정"""
        self.row_labels = []
        self.zero_labels = []
        self.offset_labels = []
        self.processed_labels = []

        for i in range(1, 9):
            try:
                self.row_labels.append(getattr(self, f"labelLC{i}Value"))
                self.zero_labels.append(getattr(self, f"zeroValue_{i}"))
                self.offset_labels.append(getattr(self, f"zeroOffset_{i}"))
                self.processed_labels.append(getattr(self, f"processedValue_{i}"))
            except AttributeError as e:
                print(f"UI 위젯 로드 오류: {e}")

    def setup_tared_plot_widget(self):
        """zeroPlotLeft_1~4, zeroPlotRight_1~4 위젯에 matplotlib Figure 추가"""
        try:
            # 8개의 Figure와 Canvas 생성
            self.tared_figures = []
            self.tared_canvases = []
            self.tared_axes = []
            self.tared_plot_lines = []  # 플롯 라인 객체

            plot_configs = [
                ('zeroPlotLeft_1', 'Tared Data (LC 1)', 'Channel 1', 'blue'),
                ('zeroPlotLeft_2', 'Tared Data (LC 2)', 'Channel 2', 'red'),
                ('zeroPlotLeft_3', 'Tared Data (LC 3)', 'Channel 3', 'green'),
                ('zeroPlotLeft_4', 'Tared Data (LC 4)', 'Channel 4', 'orange'),
                ('zeroPlotRight_1', 'Tared Data (LC 5)', 'Channel 5', 'purple'),
                ('zeroPlotRight_2', 'Tared Data (LC 6)', 'Channel 6', 'brown'),
                ('zeroPlotRight_3', 'Tared Data (LC 7)', 'Channel 7', 'pink'),
                ('zeroPlotRight_4', 'Tared Data (LC 8)', 'Channel 8', 'gray')
            ]

            for i, (widget_name, title, label, color) in enumerate(plot_configs):
                if hasattr(self, widget_name):
                    try:
                        widget = getattr(self, widget_name)

                        # Figure와 Canvas 생성 (최소 크기 보장)
                        fig = Figure(figsize=(5, 3), dpi=100, tight_layout=True)
                        canvas = FigureCanvas(fig)

                        # 최소 크기 설정
                        canvas.setMinimumSize(200, 150)

                        ax = fig.add_subplot(111)

                        self.tared_figures.append(fig)
                        self.tared_canvases.append(canvas)
                        self.tared_axes.append(ax)

                        # 위젯에 레이아웃 설정
                        layout = QVBoxLayout(widget)
                        layout.setContentsMargins(0, 0, 0, 0)
                        layout.addWidget(canvas)

                        # 초기 플롯 설정
                        ax.set_xlabel('Sample')
                        ax.set_ylabel('LoadCell Value')
                        ax.set_title(title)
                        ax.grid(True)

                        # y축 0을 중심으로 고정 (초기 범위 설정)
                        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)  # 0 기준선
                        ax.set_ylim(-1000, 1000)  # 초기 범위

                        # 빈 라인 생성 (나중에 데이터만 업데이트)
                        line, = ax.plot([], [], label=label, color=color)
                        self.tared_plot_lines.append(line)
                        ax.legend()
                        canvas.draw_idle()
                    except Exception as plot_error:
                        print(f"경고: {widget_name} 플롯 생성 오류: {plot_error}")
                        self.tared_figures.append(None)
                        self.tared_canvases.append(None)
                        self.tared_axes.append(None)
                        self.tared_plot_lines.append(None)
                else:
                    print(f"경고: {widget_name} 위젯을 찾을 수 없습니다.")
                    self.tared_figures.append(None)
                    self.tared_canvases.append(None)
                    self.tared_axes.append(None)
                    self.tared_plot_lines.append(None)

        except Exception as e:
            print(f"플롯 위젯 설정 오류: {e}")

    def setup_calibration_plot_widget(self):
        """calibratePlotLeft_1~4, calibratePlotRight_5~8 위젯에 matplotlib Figure 추가"""
        try:
            # 8개의 Figure와 Canvas 생성
            self.calib_figures = []
            self.calib_canvases = []
            self.calib_axes = []
            self.calib_plot_lines = []

            plot_configs = [
                ('calibratePlotLeft_1', 'Calibrated Data (LC 1)', 'Channel 1', 'blue'),
                ('calibratePlotLeft_2', 'Calibrated Data (LC 2)', 'Channel 2', 'red'),
                ('calibratePlotLeft_3', 'Calibrated Data (LC 3)', 'Channel 3', 'green'),
                ('calibratePlotLeft_4', 'Calibrated Data (LC 4)', 'Channel 4', 'orange'),
                ('calibratePlotRight_5', 'Calibrated Data (LC 5)', 'Channel 5', 'purple'),
                ('calibratePlotRight_6', 'Calibrated Data (LC 6)', 'Channel 6', 'brown'),
                ('calibratePlotRight_7', 'Calibrated Data (LC 7)', 'Channel 7', 'pink'),
                ('calibratePlotRight_8', 'Calibrated Data (LC 8)', 'Channel 8', 'gray')
            ]

            for i, (widget_name, title, label, color) in enumerate(plot_configs):
                if hasattr(self, widget_name):
                    try:
                        widget = getattr(self, widget_name)

                        # Figure와 Canvas 생성 (최소 크기 보장)
                        fig = Figure(figsize=(5, 3), dpi=100, tight_layout=True)
                        canvas = FigureCanvas(fig)

                        # 최소 크기 설정
                        canvas.setMinimumSize(200, 150)

                        ax = fig.add_subplot(111)

                        self.calib_figures.append(fig)
                        self.calib_canvases.append(canvas)
                        self.calib_axes.append(ax)

                        # 위젯에 레이아웃 설정
                        layout = QVBoxLayout(widget)
                        layout.setContentsMargins(0, 0, 0, 0)
                        layout.addWidget(canvas)

                        # 초기 플롯 설정
                        ax.set_xlabel('Sample')
                        ax.set_ylabel('Weight (g)')
                        ax.set_title(title)
                        ax.grid(True)

                        # y축 범위 설정
                        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
                        ax.set_ylim(-200, 200)  # 초기 범위

                        # 빈 라인 생성
                        line, = ax.plot([], [], label=label, color=color)
                        self.calib_plot_lines.append(line)
                        ax.legend()
                        canvas.draw_idle()
                    except Exception as plot_error:
                        print(f"경고: {widget_name} 플롯 생성 오류: {plot_error}")
                        self.calib_figures.append(None)
                        self.calib_canvases.append(None)
                        self.calib_axes.append(None)
                        self.calib_plot_lines.append(None)
                else:
                    print(f"경고: {widget_name} 위젯을 찾을 수 없습니다.")
                    self.calib_figures.append(None)
                    self.calib_canvases.append(None)
                    self.calib_axes.append(None)
                    self.calib_plot_lines.append(None)

        except Exception as e:
            print(f"캘리브레이션 플롯 위젯 설정 오류: {e}")

    def setup_filter_plot_widget(self):
        """Plot 탭의 필터 플롯 위젯 설정 (Filtering_Plot에 2개 그래프: 원본 vs 필터링)"""
        try:
            if hasattr(self, 'Filtering_Plot'):
                # 2개 그래프를 위한 Figure 생성 (위아래 배치)
                self.filter_figure = Figure(figsize=(12, 10), dpi=80)
                self.filter_canvas = FigureCanvas(self.filter_figure)

                # Filtering_Plot에 레이아웃 설정
                layout = QVBoxLayout(self.Filtering_Plot)
                layout.setContentsMargins(0, 0, 0, 0)
                layout.addWidget(self.filter_canvas)

                # 2개 서브플롯 생성 (2행 1열 - 위아래)
                self.filter_ax1 = self.filter_figure.add_subplot(2, 1, 1)
                self.filter_ax1.set_xlabel('Sample', fontsize=10)
                self.filter_ax1.set_ylabel('Value', fontsize=10)
                self.filter_ax1.set_title('Original Data - LC1', fontsize=12, fontweight='bold')
                self.filter_ax1.grid(True, alpha=0.3)
                self.filter_ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8)

                self.filter_ax2 = self.filter_figure.add_subplot(2, 1, 2)
                self.filter_ax2.set_xlabel('Sample', fontsize=10)
                self.filter_ax2.set_ylabel('Value', fontsize=10)
                self.filter_ax2.set_title('Filtered Data - LC1 (No Filter)', fontsize=12, fontweight='bold')
                self.filter_ax2.grid(True, alpha=0.3)
                self.filter_ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)

                # 빈 라인 생성
                self.filter_line_original, = self.filter_ax1.plot([], [], color='blue', linewidth=2, label='Original')
                self.filter_line_filtered, = self.filter_ax2.plot([], [], color='red', linewidth=2, label='Filtered')

                self.filter_ax1.legend(loc='upper right')
                self.filter_ax2.legend(loc='upper right')

                self.filter_figure.tight_layout()
                self.filter_canvas.draw_idle()
                print("필터 플롯 위젯 설정 완료")
            else:
                print("경고: Filtering_Plot를 찾을 수 없습니다.")
        except Exception as e:
            print(f"필터 플롯 위젯 설정 오류: {e}")

    def setup_analysis_plot_widget(self):
        """Analysis Graph 탭의 플롯 위젯 설정 (Filtering_Plot_2에 하나의 그래프)"""
        try:
            if hasattr(self, 'Filtering_Plot_2'):
                # 하나의 그래프를 위한 Figure 생성
                self.analysis_figure = Figure(figsize=(12, 8), dpi=80)
                self.analysis_canvas = FigureCanvas(self.analysis_figure)

                # Filtering_Plot_2에 레이아웃 설정
                layout = QVBoxLayout(self.Filtering_Plot_2)
                layout.setContentsMargins(0, 0, 0, 0)
                layout.addWidget(self.analysis_canvas)

                # 하나의 서브플롯 생성
                self.analysis_ax1 = self.analysis_figure.add_subplot(1, 1, 1)
                self.analysis_ax1.set_xlabel('Sample', fontsize=10)
                self.analysis_ax1.set_ylabel('Value', fontsize=10)
                self.analysis_ax1.set_title('Analysis - LC1', fontsize=12, fontweight='bold')
                self.analysis_ax1.grid(True, alpha=0.3)
                self.analysis_ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8)

                # 빈 라인 생성 (변화율과 힘 적분을 동일 그래프에 표시)
                self.analysis_line_rate, = self.analysis_ax1.plot([], [], color='blue', linewidth=2, label='Rate of Change', linestyle='-')
                self.analysis_line_integral, = self.analysis_ax1.plot([], [], color='red', linewidth=2, label='Force Integral', linestyle='--')

                self.analysis_ax1.legend(loc='upper right')

                self.analysis_figure.tight_layout()
                self.analysis_canvas.draw_idle()
                print("Analysis 플롯 위젯 설정 완료")
            else:
                print("경고: Filtering_Plot_2를 찾을 수 없습니다.")
        except Exception as e:
            print(f"필터 플롯 위젯 설정 오류: {e}")

    def button_connect(self):
        """모든 버튼 이벤트 연결"""
        try:
            # Tare 버튼
            self.TareApplyButton.clicked.connect(self.on_tare_apply_clicked)
            self.TareResetButton.clicked.connect(self.on_tare_reset_clicked)

            # 고정 무게 캘리브레이션 버튼
            weight_buttons = {
                'Calibrate_100g_button': self.on_100g_calibrate_clicked,
                'Calibrate_200g_button': self.on_200g_calibrate_clicked,
                'Calibrate_500g_button': self.on_500g_calibrate_clicked,
                'Calibrate_1000g_button': self.on_1000g_calibrate_clicked
            }
            for btn_name, handler in weight_buttons.items():
                if hasattr(self, btn_name):
                    getattr(self, btn_name).clicked.connect(handler)

            # 캘리브레이션 Apply/Reset 버튼
            if hasattr(self, 'CailbrateResetButton'):
                self.CailbrateResetButton.clicked.connect(self.on_calibrate_reset_clicked)
            if hasattr(self, 'CailbrateApplyButton'):
                self.CailbrateApplyButton.clicked.connect(self.on_calibrate_apply_clicked)

            # 사용자 정의 무게 슬라이더
            if hasattr(self, 'Calibrate_User_Setting_Slider'):
                slider = self.Calibrate_User_Setting_Slider
                slider.valueChanged.connect(self.on_calibrate_slider_changed)
                slider.setMinimum(0)
                slider.setMaximum(3000)
                slider.setValue(100)

            # 무게 표시 레이블 초기화
            if hasattr(self, 'Calibrate_User_Setting_Label'):
                self.Calibrate_User_Setting_Label.setText(f"{self.slider_weight_value:.1f} g")

            # LC 채널 선택 버튼 (LC1~LC8)
            for i in range(1, 9):
                button_name = f'Cailbrate_LC{i}_Button'
                if hasattr(self, button_name):
                    button = getattr(self, button_name)
                    button.clicked.connect(lambda checked, ch=i-1: self.on_lc_button_clicked(ch))
                    button.setCheckable(True)

            # 초기 상태: 무게 버튼 비활성화 (LC 선택 필요)
            self._disable_weight_buttons()

            # 필터 체크박스 연결 (Plot 탭)
            filter_checkboxes = {
                'filter_1': FilterType.EMA,           # 지수 평활법
                'filter_2': FilterType.BUTTERWORTH, # 버터워스
                'filter_3': FilterType.NOTCH,       # 노치
                'filter_4': FilterType.SAVGOL,      # 사비츠키-골레이
                'filter_5': FilterType.LPF          # LPF
            }

            for checkbox_name, filter_type in filter_checkboxes.items():
                if hasattr(self, checkbox_name):
                    checkbox = getattr(self, checkbox_name)
                    checkbox.stateChanged.connect(
                        lambda state, ft=filter_type: self.on_filter_checkbox_changed(ft, state)
                    )

            # LC 버튼 연결 (Plot 탭에서 필터 플롯용 채널 선택)
            for i in range(1, 9):
                lc_button_name = f'LC{i}'
                if hasattr(self, lc_button_name):
                    button = getattr(self, lc_button_name)
                    button.clicked.connect(lambda checked, ch=i-1: self.on_lc_filter_button_clicked(ch))

            # Row Data 체크박스 연결 (Plot 탭)
            if hasattr(self, 'checkBox'):
                self.checkBox.stateChanged.connect(self.on_raw_data_checkbox_changed)

            # LC 버튼 연결 (Analysis Graph 탭에서 채널 선택)
            for i in range(1, 9):
                lc_button_name = f'LC{i}_2'
                if hasattr(self, lc_button_name):
                    button = getattr(self, lc_button_name)
                    button.clicked.connect(lambda checked, ch=i-1: self.on_lc_analysis_button_clicked(ch))

            # Analysis Graph 체크박스 연결 (변화율 / 힘 적분)
            if hasattr(self, 'filter_7'):  # Rate of Change
                self.filter_7.stateChanged.connect(self.on_rate_of_change_checkbox_changed)
            if hasattr(self, 'filter_6'):  # Force Integral
                self.filter_6.stateChanged.connect(self.on_force_integral_checkbox_changed)

        except AttributeError as e:
            print(f"버튼 연결 오류: {e}")

    # ==================== 이벤트 핸들러 ====================

    def on_tab_changed(self, index):
        """탭 변경 시 플롯 활성화/비활성화 관리"""
        tab_widget = getattr(self, 'tabWidget', None) or getattr(self, 'TabWidget', None)
        if not tab_widget:
            return

        current_tab_text = tab_widget.tabText(index)

        # Tare 탭이 아니면 Tare 플롯 비활성화
        if 'Tare' not in current_tab_text and 'tare' not in current_tab_text:
            if self.plot_enabled:
                print(f"탭 변경: {current_tab_text} - Tare 플롯 비활성화")
                self.plot_enabled = False
                self.plot_update_counter = 0
                self._clear_all_plots()

        # Calibrate 탭이 아니면 캘리브레이션 플롯 비활성화
        if 'Calibrate' not in current_tab_text and 'calibrate' not in current_tab_text:
            if self.calib_plot_enabled:
                print(f"탭 변경: {current_tab_text} - 캘리브레이션 플롯 비활성화")
                self.calib_plot_enabled = False
                self.calib_plot_update_counter = 0
                self._clear_all_calib_plots()
        else:
            # Calibrate 탭으로 전환 시 캘리브레이션된 채널 플롯 활성화
            if 'Calibrate' in current_tab_text or 'calibrate' in current_tab_text:
                if not self.calib_plot_enabled and len(self.calibrated_channels) > 0:
                    print(f"탭 변경: {current_tab_text} - 캘리브레이션 플롯 활성화")
                    self.calib_plot_enabled = True
                    self.calib_plot_update_counter = 0

        # Plot 탭이면 필터 플롯 활성화
        if 'Plot' in current_tab_text or 'plot' in current_tab_text:
            # 단, Analysis Graph 제외
            if 'Analysis' not in current_tab_text and 'analysis' not in current_tab_text:
                if not self.filter_plot_enabled:
                    print(f"탭 변경: {current_tab_text} - 필터 플롯 활성화")
                    self.filter_plot_enabled = True
                    self.filter_plot_update_counter = 0
        else:
            if self.filter_plot_enabled:
                print(f"탭 변경: {current_tab_text} - 필터 플롯 비활성화")
                self.filter_plot_enabled = False
                self.filter_plot_update_counter = 0

        # Analysis Graph 탭이면 analysis 플롯 활성화
        if 'Analysis' in current_tab_text or 'analysis' in current_tab_text:
            if not self.analysis_plot_enabled:
                print(f"탭 변경: {current_tab_text} - Analysis 플롯 활성화")
                self.analysis_plot_enabled = True
                self.analysis_plot_update_counter = 0
        else:
            if self.analysis_plot_enabled:
                print(f"탭 변경: {current_tab_text} - Analysis 플롯 비활성화")
                self.analysis_plot_enabled = False
                self.analysis_plot_update_counter = 0

    def on_filter_checkbox_changed(self, filter_type: int, state: int):
        """필터 체크박스 상태 변경 핸들러"""
        filter_names_dict = {
            FilterType.EMA: "EMA",
            FilterType.BUTTERWORTH: "Butterworth",
            FilterType.NOTCH: "Notch",
            FilterType.SAVGOL: "Savitzky-Golay",
            FilterType.LPF: "LPF"
        }

        if state == 2:  # Checked
            self.active_filters.add(filter_type)
            print(f"필터 활성화: {filter_names_dict.get(filter_type, '알 수 없음')}")
        else:  # Unchecked
            self.active_filters.discard(filter_type)
            print(f"필터 비활성화: {filter_names_dict.get(filter_type, '알 수 없음')}")
            # 필터 비활성화 시 해당 필터만 리셋 (그래프 튀김 방지)
            self.multi_filter.reset_filter(filter_type)

        # PlotYScaleBarLable에 활성화된 필터 이름 표시
        if hasattr(self, 'PlotYScaleBarLable'):
            if len(self.active_filters) == 0:
                self.PlotYScaleBarLable.setText("Active Filters: None")
            else:
                active_names = [filter_names_dict[ft] for ft in sorted(self.active_filters)]
                self.PlotYScaleBarLable.setText(f"Filters: {', '.join(active_names)}")

        # 필터 ax2 타이틀 업데이트
        if self.filter_ax2 is not None:
            selected_ch = self.selected_lc_for_filter
            filter_label = "No Filter" if len(self.active_filters) == 0 else f"{len(self.active_filters)} filters"
            self.filter_ax2.set_title(f'Filtered Data - LC{selected_ch+1} ({filter_label})', fontsize=12, fontweight='bold')

    def on_lc_filter_button_clicked(self, channel_index):
        """Plot 탭의 LC 버튼 클릭 - 필터 플롯에 표시할 채널 선택"""
        self.selected_lc_for_filter = channel_index
        # 데이터 히스토리 초기화
        self.original_data_history.clear()
        print(f"필터 플롯 LC 선택: LC{channel_index+1}")

        # 그래프 타이틀 업데이트
        if self.filter_ax1 is not None:
            self.filter_ax1.set_title(f'Original Data - LC{channel_index+1}', fontsize=12, fontweight='bold')
        if self.filter_ax2 is not None:
            filter_label = "No Filter" if len(self.active_filters) == 0 else f"{len(self.active_filters)} filters"
            self.filter_ax2.set_title(f'Filtered Data - LC{channel_index+1} ({filter_label})', fontsize=12, fontweight='bold')

    def on_lc_filter_select_changed(self, value):
        """horizontalSlider로 필터 플롯에 표시할 LC 채널 선택 (0-7 → LC1-LC8)"""
        self.selected_lc_for_filter = value
        # 데이터 히스토리 초기화
        self.original_data_history.clear()
        print(f"필터 플롯 LC 선택: LC{value+1}")

        # 그래프 타이틀 업데이트
        if self.filter_ax1 is not None:
            self.filter_ax1.set_title(f'Original Data - LC{value+1}', fontsize=12, fontweight='bold')
        if self.filter_ax2 is not None:
            filter_label = "No Filter" if len(self.active_filters) == 0 else f"Filtered ({len(self.active_filters)} filters)"
            self.filter_ax2.set_title(f'Filtered Data - LC{value+1} ({filter_label})', fontsize=12, fontweight='bold')

    def on_raw_data_checkbox_changed(self, state):
        """Row Data 체크박스 상태 변경 핸들러"""
        self.use_raw_data_for_filter = (state == 2)  # 2 = Checked
        # 필터 상태와 히스토리 모두 유지 (그래프 튀김 방지)

        data_type = "Raw Data" if self.use_raw_data_for_filter else "Processed Data (Tare + Calib)"
        print(f"필터 플롯 데이터 타입 변경: {data_type}")

        # 그래프 타이틀 업데이트
        if self.filter_ax1 is not None:
            selected_ch = self.selected_lc_for_filter
            data_label = "Raw" if self.use_raw_data_for_filter else "Processed"
            self.filter_ax1.set_title(f'Original Data ({data_label}) - LC{selected_ch+1}', fontsize=12, fontweight='bold')

    def on_lc_analysis_button_clicked(self, channel_index):
        """Analysis Graph 탭의 LC 버튼 클릭 - 표시할 채널 선택"""
        self.selected_lc_for_analysis = channel_index
        # 데이터 히스토리 초기화
        self.rate_of_change_history[channel_index].clear()
        self.force_integral_history[channel_index].clear()
        print(f"Analysis 플롯 LC 선택: LC{channel_index+1}")

        # 그래프 타이틀 업데이트
        if self.analysis_ax1 is not None:
            self.analysis_ax1.set_title(f'Analysis - LC{channel_index+1}', fontsize=12, fontweight='bold')

    def on_rate_of_change_checkbox_changed(self, state):
        """변화율 체크박스 상태 변경 핸들러"""
        self.show_rate_of_change = (state == 2)  # 2 = Checked
        print(f"변화율 표시: {'ON' if self.show_rate_of_change else 'OFF'}")

        # 라인 가시성 업데이트
        if self.analysis_line_rate is not None:
            self.analysis_line_rate.set_visible(self.show_rate_of_change)
            if self.analysis_canvas:
                self.analysis_canvas.draw_idle()

    def on_force_integral_checkbox_changed(self, state):
        """힘 적분 체크박스 상태 변경 핸들러"""
        self.show_force_integral = (state == 2)  # 2 = Checked
        print(f"힘 적분 표시: {'ON' if self.show_force_integral else 'OFF'}")

        # 라인 가시성 업데이트
        if self.analysis_line_integral is not None:
            self.analysis_line_integral.set_visible(self.show_force_integral)
            if self.analysis_canvas:
                self.analysis_canvas.draw_idle()

    def on_lc_button_clicked(self, channel_index):
        """개별 LC 버튼 클릭 (단일 선택 모드)"""
        button_name = f'Cailbrate_LC{channel_index+1}_Button'
        if hasattr(self, button_name):
            button = getattr(self, button_name)

            # 이미 캘리브레이션된 채널은 클릭 불가
            if channel_index in self.calibrated_channels:
                button.setChecked(True)  # 항상 체크 상태 유지
                print(f"LC{channel_index+1}는 이미 캘리브레이션 완료되었습니다.")
                return

            if button.isChecked():
                # 다른 모든 LC 버튼 해제 (단일 선택 모드)
                for i in range(8):
                    if i != channel_index and i not in self.calibrated_channels:
                        other_button_name = f'Cailbrate_LC{i+1}_Button'
                        if hasattr(self, other_button_name):
                            other_button = getattr(self, other_button_name)
                            other_button.setChecked(False)

                self.selected_channel = channel_index
                print(f"LC{channel_index+1} 선택됨")

                # 무게 버튼들 활성화
                self._enable_weight_buttons()
            else:
                # 선택 해제
                self.selected_channel = None
                print(f"LC{channel_index+1} 선택 해제")

                # 무게 버튼들 비활성화
                self._disable_weight_buttons()



    # ==================== 데이터 업데이트 ====================

    def update_loadcell_values(self, raw_data: list):
        # Analyzer에서 계산
        tared_data, final_data = self.analyzer.process_data(raw_data)
        self.current_raw_data = raw_data
        # 이동평균 필터가 적용된 데이터 저장 (analyzer의 filtered_raw 사용)
        self.current_filtered_data = list(self.analyzer.filtered_raw)

        # Tare 플롯이 활성화된 경우 tared_data 저장
        if self.plot_enabled and len(tared_data) >= 8:
            for i in range(8):
                self.tared_data_history[i].append(tared_data[i])

            # 일정 간격마다만 플롯 업데이트 (성능 최적화)
            self.plot_update_counter += 1
            if self.plot_update_counter >= self.plot_update_interval:
                self.update_plots()
                self.plot_update_counter = 0

        # 캘리브레이션 플롯이 활성화된 경우 캘리브레이션된 채널의 final_data 저장
        if self.calib_plot_enabled and len(final_data) >= 8:
            for i in range(8):
                # 캘리브레이션 완료된 채널만 데이터 저장
                if i in self.calibrated_channels:
                    self.calibrated_data_history[i].append(final_data[i])

            # 일정 간격마다만 플롯 업데이트
            self.calib_plot_update_counter += 1
            if self.calib_plot_update_counter >= self.plot_update_interval:
                self.update_calibration_plots()
                self.calib_plot_update_counter = 0

        # 필터 플롯이 활성화된 경우 필터링된 데이터 저장 및 업데이트
        if self.filter_plot_enabled and len(raw_data) >= 8 and len(final_data) >= 8:
            selected_ch = self.selected_lc_for_filter

            # Row Data 체크박스에 따라 원본 데이터 선택
            if self.use_raw_data_for_filter:
                # Raw Data 사용
                self.original_data_history.append(raw_data[selected_ch])
                filter_input_data = list(raw_data)
            else:
                # Final Data (Tare + Calibration 적용) 사용
                self.original_data_history.append(final_data[selected_ch])
                filter_input_data = list(final_data)

            # 활성화된 필터들을 순차적으로 적용
            filtered_data = filter_input_data
            for filter_type in self.active_filters:
                filtered_data = self.multi_filter.apply_filter(filtered_data, filter_type)

            # 선택된 채널의 필터링된 데이터 저장
            self.filter_data_history[selected_ch].append(filtered_data[selected_ch])

            # 일정 간격마다만 플롯 업데이트
            self.filter_plot_update_counter += 1
            if self.filter_plot_update_counter >= self.filter_plot_interval:
                self.update_filter_plots()
                self.filter_plot_update_counter = 0

        # Analysis 플롯이 활성화된 경우 변화율과 힘 적분 계산 및 저장
        if self.analysis_plot_enabled and len(final_data) >= 8:
            selected_ch = self.selected_lc_for_analysis

            # 변화율 계산
            rate_of_change = self.analyzer.calculate_rate_of_change(final_data)
            force_integral = self.analyzer.get_force_integral()

            # 선택된 채널의 데이터만 저장
            self.rate_of_change_history[selected_ch].append(rate_of_change[selected_ch])
            self.force_integral_history[selected_ch].append(force_integral[selected_ch])

            # 일정 간격마다만 플롯 업데이트
            self.analysis_plot_update_counter += 1
            if self.analysis_plot_update_counter >= self.analysis_plot_interval:
                self.update_analysis_plots()
                self.analysis_plot_update_counter = 0

        # UI 업데이트
        limit = min(len(raw_data), 8)

        for i in range(limit):

            # ============================ Raw =============================
            # Raw Data 표시
            if i < len(self.row_labels):
                self.row_labels[i].setText(f"{raw_data[i]:.0f}")


            # ============================ Tare ============================
            # Tare Data(Applied) 표시
            if i < len(self.zero_labels):
                self.zero_labels[i].setText(f"{tared_data[i]:.0f}")

            # Offset Data 표시
            if i < len(self.offset_labels):
                self.offset_labels[i].setText(f"{self.analyzer.offsets[i]:.0f}")

               # ========================== Cailbrate ==========================
            # Final Processed Data 표시 (g 단위)
            if i < len(self.processed_labels):
                self.processed_labels[i].setText(f"{final_data[i]:.2f} g")

    def update_plots(self):
        try:
            for plot_idx in range(8):
                if self.tared_axes[plot_idx] is None or self.tared_plot_lines[plot_idx] is None:
                    continue

                if len(self.tared_data_history[plot_idx]) > 0:
                    data = list(self.tared_data_history[plot_idx])
                    self.tared_plot_lines[plot_idx].set_data(range(len(data)), data)

                    # y축: 0 중심 대칭 범위
                    max_abs_value = max(abs(min(data)), abs(max(data)))
                    y_limit = max(max_abs_value * 1.2, 100)
                    self.tared_axes[plot_idx].set_ylim(-y_limit, y_limit)

                    # x축 범위
                    self.tared_axes[plot_idx].set_xlim(0, len(data))

                    # Canvas 업데이트
                    self.tared_canvases[plot_idx].draw_idle()
        except Exception as e:
            print(f"플롯 업데이트 오류: {e}")

    def update_calibration_plots(self):
        """캘리브레이션 완료된 채널의 플롯 업데이트"""
        try:
            for plot_idx in range(8):
                if self.calib_axes[plot_idx] is None or self.calib_plot_lines[plot_idx] is None:
                    continue

                # 캘리브레이션 완료된 채널만 업데이트
                if plot_idx in self.calibrated_channels:
                    if len(self.calibrated_data_history[plot_idx]) > 0:
                        data = list(self.calibrated_data_history[plot_idx])
                        self.calib_plot_lines[plot_idx].set_data(range(len(data)), data)

                        # y축: 데이터 범위에 맞춰 조정
                        if len(data) > 0:
                            min_val = min(data)
                            max_val = max(data)
                            margin = max(abs(max_val - min_val) * 0.2, 10)
                            self.calib_axes[plot_idx].set_ylim(min_val - margin, max_val + margin)

                        # x축 범위
                        self.calib_axes[plot_idx].set_xlim(0, len(data))

                        # Canvas 업데이트
                        self.calib_canvases[plot_idx].draw_idle()
        except Exception as e:
            print(f"캘리브레이션 플롯 업데이트 오류: {e}")

    def update_filter_plots(self):
        """필터 플롯 업데이트 (2개 그래프: 원본 vs 필터링)"""
        try:
            selected_ch = self.selected_lc_for_filter

            # 원본 데이터 그래프 업데이트
            if self.filter_line_original is not None and len(self.original_data_history) > 0:
                data_original = list(self.original_data_history)
                self.filter_line_original.set_data(range(len(data_original)), data_original)

                if self.filter_ax1 is not None:
                    # y축 자동 조정
                    min_val = min(data_original)
                    max_val = max(data_original)
                    margin = max(abs(max_val - min_val) * 0.2, 100)
                    self.filter_ax1.set_ylim(min_val - margin, max_val + margin)
                    # x축 범위
                    self.filter_ax1.set_xlim(0, len(data_original))

            # 필터링된 데이터 그래프 업데이트
            if self.filter_line_filtered is not None and len(self.filter_data_history[selected_ch]) > 0:
                data_filtered = list(self.filter_data_history[selected_ch])
                self.filter_line_filtered.set_data(range(len(data_filtered)), data_filtered)

                if self.filter_ax2 is not None:
                    # y축 자동 조정
                    min_val = min(data_filtered)
                    max_val = max(data_filtered)
                    margin = max(abs(max_val - min_val) * 0.2, 100)
                    self.filter_ax2.set_ylim(min_val - margin, max_val + margin)
                    # x축 범위
                    self.filter_ax2.set_xlim(0, len(data_filtered))

            # 전체 Canvas 업데이트
            if self.filter_canvas is not None:
                self.filter_canvas.draw_idle()
        except Exception as e:
            print(f"필터 플롯 업데이트 오류: {e}")

    def update_analysis_plots(self):
        """Analysis 플롯 업데이트 (변화율과 힘 적분)"""
        try:
            selected_ch = self.selected_lc_for_analysis

            # 변화율 데이터 그래프 업데이트
            if self.analysis_line_rate is not None and len(self.rate_of_change_history[selected_ch]) > 0:
                data_rate = list(self.rate_of_change_history[selected_ch])
                self.analysis_line_rate.set_data(range(len(data_rate)), data_rate)

            # 힘 적분 데이터 그래프 업데이트
            if self.analysis_line_integral is not None and len(self.force_integral_history[selected_ch]) > 0:
                data_integral = list(self.force_integral_history[selected_ch])
                self.analysis_line_integral.set_data(range(len(data_integral)), data_integral)

            # y축 자동 조정 (두 데이터를 모두 고려)
            if self.analysis_ax1 is not None:
                all_values = []

                if self.show_rate_of_change and len(self.rate_of_change_history[selected_ch]) > 0:
                    all_values.extend(list(self.rate_of_change_history[selected_ch]))

                if self.show_force_integral and len(self.force_integral_history[selected_ch]) > 0:
                    all_values.extend(list(self.force_integral_history[selected_ch]))

                if all_values:
                    min_val = min(all_values)
                    max_val = max(all_values)
                    margin = max(abs(max_val - min_val) * 0.2, 100)
                    self.analysis_ax1.set_ylim(min_val - margin, max_val + margin)

                    # x축 범위
                    max_len = max(len(self.rate_of_change_history[selected_ch]),
                                len(self.force_integral_history[selected_ch]))
                    self.analysis_ax1.set_xlim(0, max_len)

            # 전체 Canvas 업데이트
            if self.analysis_canvas is not None:
                self.analysis_canvas.draw_idle()
        except Exception as e:
            print(f"Analysis 플롯 업데이트 오류: {e}")

    # ==================== Tare 기능 ====================

    def on_tare_apply_clicked(self):
        print("영점 버튼이 눌렸습니다!")
        if hasattr(self, 'current_filtered_data') and self.current_filtered_data:
            # 이동평균 필터가 적용된 데이터로 영점 설정
            success = self.analyzer.set_tare(self.current_filtered_data)
            if success:
                print("성공: 영점이 설정되었습니다. (필터링된 데이터 기준)")
                # Apply 버튼 비활성화
                self.TareApplyButton.setEnabled(False)
                # 플롯 활성화 및 데이터 초기화
                self.plot_enabled = True
                self.plot_update_counter = 0
                for history in self.tared_data_history:
                    history.clear()
                print("플롯 시작: 8개 채널의 Tared Data를 8개 플롯에 표시합니다.")
        else:
            print("실패: 아직 데이터가 들어오지 않았습니다.")

    def on_tare_reset_clicked(self):
        """Tare 리셋 - 영점 초기화 및 플롯 중지"""
        print("Tare 리셋 버튼이 눌렸습니다!")
        success = self.analyzer.reset_tare()
        if success:
            print("성공: 영점이 초기화되었습니다")
            self.TareApplyButton.setEnabled(True)
            self.plot_enabled = False
            self.plot_update_counter = 0

            for history in self.tared_data_history:
                history.clear()

            self._clear_all_plots()
            print("플롯 중지: 모든 데이터가 초기화되었습니다.")

    # ==================== 캘리브레이션 기능 ====================

    def on_100g_calibrate_clicked(self):
        """100g 분동 캘리브레이션"""
        self._calibrate_with_weight(100.0, "100g")

    def on_200g_calibrate_clicked(self):
        """200g 분동 캘리브레이션"""
        self._calibrate_with_weight(200.0, "200g")

    def on_500g_calibrate_clicked(self):
        """500g 분동 캘리브레이션"""
        self._calibrate_with_weight(500.0, "500g")

    def on_1000g_calibrate_clicked(self):
        """1000g 분동 캘리브레이션"""
        self._calibrate_with_weight(1000.0, "1000g")

    def _calibrate_with_weight(self, weight_g: float, label: str):
        """
        공통 캘리브레이션 로직

        Args:
            weight_g: 분동 무게 (그램)
            label: 표시할 라벨
        """
        print(f"{label} 캘리브레이션 시작")

        # 유효성 검사
        if not self._validate_calibration():
            return

        # 선택된 채널 캘리브레이션 수행
        success = self.analyzer.calibrate_selected_channels(
            self.current_filtered_data,
            weight_g,
            [self.selected_channel],
            label
        )

        if success:
            print(f"✓ LC{self.selected_channel+1} 캘리브레이션 완료 ({label})")
            self.calibration_active = True
            self._mark_channel_calibrated(self.selected_channel)

            # 첫 번째 캘리브레이션 시 플롯 활성화
            if not self.calib_plot_enabled:
                self.calib_plot_enabled = True
                self.calib_plot_update_counter = 0
                print("캘리브레이션 플롯 활성화")

            self._clear_lc_selection()
            self._disable_weight_buttons()
        else:
            print("캘리브레이션 실패")

    def _validate_calibration(self):
        """캘리브레이션 전 유효성 검사"""
        if not hasattr(self, 'current_filtered_data') or not self.current_filtered_data:
            print("데이터 없음")
            return False

        if all(offset == 0.0 for offset in self.analyzer.offsets):
            print("먼저 Tare Apply로 영점을 설정하세요")
            return False

        if self.selected_channel is None:
            print("먼저 LC 버튼을 선택하세요")
            return False

        return True

    def on_calibrate_slider_changed(self, value):
        """캘리브레이션 슬라이더 값 변경 시 호출"""
        self.slider_weight_value = float(value)
        # 레이블 업데이트
        if hasattr(self, 'Calibrate_User_Setting_Label'):
            self.Calibrate_User_Setting_Label.setText(f"{self.slider_weight_value:.1f} g")
        print(f"슬라이더 값 변경: {self.slider_weight_value:.1f} g")

    def on_calibrate_apply_clicked(self):
        """사용자 정의 무게로 캘리브레이션"""
        print(f"사용자 정의 캘리브레이션 시작: {self.slider_weight_value:.1f}g")

        if not self._validate_calibration():
            return

        if self.slider_weight_value <= 0:
            print("무게 값이 0보다 커야 합니다")
            return

        success = self.analyzer.calibrate_selected_channels(
            self.current_filtered_data,
            self.slider_weight_value,
            [self.selected_channel],
            f"{self.slider_weight_value:.1f}g"
        )

        if success:
            print(f"✓ LC{self.selected_channel+1} 캘리브레이션 완료 ({self.slider_weight_value:.1f}g)")
            self.calibration_active = True
            self._mark_channel_calibrated(self.selected_channel)

            # 첫 번째 캘리브레이션 시 플롯 활성화
            if not self.calib_plot_enabled:
                self.calib_plot_enabled = True
                self.calib_plot_update_counter = 0
                print("캘리브레이션 플롯 활성화")

            self._clear_lc_selection()
            self._disable_weight_buttons()
        else:
            print("캘리브레이션 실패")

    def on_calibrate_reset_clicked(self):
        """캘리브레이션 전체 리셋"""
        print("캘리브레이션 리셋")

        # 데이터 초기화
        self.analyzer.scale_factors = [1.0] * self.analyzer.num_channels
        self.calibration_active = False

        # 모든 LC 버튼 색상 및 상태 복원
        for channel_index in list(self.calibrated_channels):
            button_name = f'Cailbrate_LC{channel_index+1}_Button'
            if hasattr(self, button_name):
                button = getattr(self, button_name)
                button.setStyleSheet("")
                button.setChecked(False)
        self.calibrated_channels.clear()

        # 캘리브레이션 플롯 비활성화 및 데이터 초기화
        self.calib_plot_enabled = False
        self.calib_plot_update_counter = 0
        for history in self.calibrated_data_history:
            history.clear()
        self._clear_all_calib_plots()

        # UI 상태 복원
        self._enable_weight_buttons()
        self._clear_lc_selection()
        self._disable_weight_buttons()

        print("✓ 캘리브레이션 초기화 완료\n  → LC 버튼을 선택한 후 무게 버튼을 눌러주세요")

    # ==================== UI 상태 관리 헬퍼 메서드 ====================

    def _clear_lc_selection(self):
        """LC 선택 초기화 (캘리브레이션된 채널 제외)"""
        for i in range(8):
            if i not in self.calibrated_channels:
                button_name = f'Cailbrate_LC{i+1}_Button'
                if hasattr(self, button_name):
                    getattr(self, button_name).setChecked(False)
        self.selected_channel = None

    def _enable_weight_buttons(self):
        """무게 선택 버튼 활성화"""
        weight_buttons = [
            'Calibrate_100g_button', 'Calibrate_200g_button',
            'Calibrate_500g_button', 'Calibrate_1000g_button',
            'CailbrateApplyButton'
        ]
        for btn_name in weight_buttons:
            if hasattr(self, btn_name):
                getattr(self, btn_name).setEnabled(True)

    def _disable_weight_buttons(self):
        """무게 선택 버튼 비활성화"""
        weight_buttons = [
            'Calibrate_100g_button', 'Calibrate_200g_button',
            'Calibrate_500g_button', 'Calibrate_1000g_button',
            'CailbrateApplyButton'
        ]
        for btn_name in weight_buttons:
            if hasattr(self, btn_name):
                getattr(self, btn_name).setEnabled(False)

    def _mark_channel_calibrated(self, channel_index):
        """채널을 캘리브레이션 완료 상태로 표시 (초록색 + 잠금)"""
        button_name = f'Cailbrate_LC{channel_index+1}_Button'
        if hasattr(self, button_name):
            button = getattr(self, button_name)
            button.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
            button.setChecked(True)
            self.calibrated_channels.add(channel_index)
            print(f"  → LC{channel_index+1} 완료 표시 (초록색)")

    def _clear_all_plots(self):
        """모든 Tare 플롯 라인 초기화"""
        try:
            for i, line in enumerate(self.tared_plot_lines):
                if line is not None:
                    line.set_data([], [])
                    self.tared_canvases[i].draw_idle()
        except Exception as e:
            print(f"플롯 초기화 오류: {e}")

    def _clear_all_calib_plots(self):
        """모든 캘리브레이션 플롯 라인 초기화"""
        try:
            for i, line in enumerate(self.calib_plot_lines):
                if line is not None:
                    line.set_data([], [])
                    self.calib_canvases[i].draw_idle()
        except Exception as e:
            print(f"캘리브레이션 플롯 초기화 오류: {e}")

    # ==================== 정리 ====================

    def closeEvent(self, event):
        """애플리케이션 종료 시 리소스 정리"""
        self.ros_node.destroy_node()
        rclpy.shutdown()
        event.accept()

def main(args=None):
    rclpy.init(args=args)

    app = QApplication(sys.argv)
    gui = LoadCellGUI()
    gui.show()

    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
