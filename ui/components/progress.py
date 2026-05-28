"""进度交互组件 — 无多线程环境下的进度展示。"""

from PyQt5.QtWidgets import QDialog, QVBoxLayout, QLabel, QProgressBar, QPushButton
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication


class ProgressDialog(QDialog):
    """模态进度弹窗。"""

    def __init__(self, title: str, maximum: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowModality(Qt.WindowModal)
        self.setMinimumWidth(400)
        self.should_cancel = False

        layout = QVBoxLayout(self)

        self.label = QLabel(title)
        layout.addWidget(self.label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximum(maximum)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.cancel_btn = QPushButton('取消')
        self.cancel_btn.clicked.connect(self._on_cancel)
        layout.addWidget(self.cancel_btn)

    def _on_cancel(self):
        self.should_cancel = True
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setText('正在取消...')

    def callback(self, current: int, total: int):
        """供 core 层调用的进度回调。"""
        self.progress_bar.setValue(current)
        QApplication.processEvents()

    def set_text(self, text: str):
        """动态修改顶部文本（用于显示 Epoch/Loss）。"""
        self.label.setText(text)
        QApplication.processEvents()

    def setMaximum(self, maximum: int):
        """动态修改进度条最大值。"""
        self.progress_bar.setMaximum(maximum)
        QApplication.processEvents()

    def closeEvent(self, event):
        self.should_cancel = True
        super().closeEvent(event)
