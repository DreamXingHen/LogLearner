"""主窗口框架 — 组装 5 个步骤面板。"""

import os

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QTabBar,
    QStackedWidget, QStatusBar, QMessageBox, QSplitter,
)
from PyQt5.QtCore import QTimer

from core.data_manager import DataManager
from core.safety import cleanup_tmp_files
from ui.step1_input import Step1Input
from ui.step2_drain import Step2Drain
from ui.step3_train import Step3Train
from ui.step4_detect import Step4Detect
from ui.step5_evaluate import Step5Evaluate


class MainWindow(QMainWindow):
    """程序主窗口。"""

    STEP_NAMES = ['① 日志输入', '② Drain 解析', '③ 模型训练', '④ 异常检测', '⑤ 结果验证']

    def __init__(self):
        super().__init__()
        self.setWindowTitle('LogLearner')
        self.setMinimumSize(1100, 750)

        self.dm = DataManager()

        # 启动时清理临时文件
        base_dir = os.path.dirname(os.path.dirname(__file__))
        for subdir in ['model', 'output']:
            cleanup_tmp_files(os.path.join(base_dir, subdir))

        self._build_ui()
        self._start_status_timer()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(5, 5, 5, 5)

        # 标签栏
        self.tab_bar = QTabBar()
        for name in self.STEP_NAMES:
            self.tab_bar.addTab(name)
        self.tab_bar.currentChanged.connect(self._on_tab_changed)
        layout.addWidget(self.tab_bar)

        # 堆叠面板
        self.stack = QStackedWidget()
        self.step1 = Step1Input()
        self.step2 = Step2Drain()
        self.step3 = Step3Train()
        self.step4 = Step4Detect()
        self.step5 = Step5Evaluate()

        self.stack.addWidget(self.step1)
        self.stack.addWidget(self.step2)
        self.stack.addWidget(self.step3)
        self.stack.addWidget(self.step4)
        self.stack.addWidget(self.step5)

        layout.addWidget(self.stack)

        # 状态栏
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

    def _on_tab_changed(self, index):
        """切换标签时检查前置条件。"""
        widgets = [self.step1, self.step2, self.step3, self.step4, self.step5]
        target = widgets[index]

        # 切换到步骤4时先刷新模型列表
        if index == 3 and hasattr(target, '_refresh_models'):
            target._refresh_models()

        if not target.check_prerequisites():
            # 回退到上一个有效标签
            self.tab_bar.blockSignals(True)
            prev_index = self.stack.currentIndex()
            if prev_index >= 0 and prev_index < self.tab_bar.count():
                self.tab_bar.setCurrentIndex(prev_index)
            self.tab_bar.blockSignals(False)
            return
        self.stack.setCurrentIndex(index)

    def _start_status_timer(self):
        """定时刷新状态栏。"""
        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._update_status)
        self._status_timer.start(3000)
        self._update_status()

    def _update_status(self):
        dm = self.dm
        parts = []
        if dm.raw_logs is not None:
            parts.append(f'原始: {len(dm.raw_logs)} 行')
        if dm.parsed_logs is not None:
            parts.append(f'已解析: {len(dm.parsed_logs)} 行')
        if dm.is_ml_trained:
            parts.append('模型: ✓')
        if dm.is_detected:
            n_anom = dm.detection_results['Prediction'].sum() if dm.detection_results is not None else 0
            parts.append(f'异常: {n_anom}')

        status = ' | '.join(parts) if parts else '就绪'
        self.status_bar.showMessage(status)

    def closeEvent(self, event):
        """关闭时确认。"""
        if self.dm.is_ml_trained or self.dm.is_detected:
            reply = QMessageBox.question(
                self, '确认退出',
                '当前有训练或检测结果，确定退出？',
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                event.ignore()
                return
        event.accept()
