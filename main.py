import os
import sys
import logging
from PyQt5.QtWidgets import QApplication
from ui.main_window import MainWindow


def setup_logging():
    from datetime import datetime
    log_dir = os.path.join(os.path.dirname(__file__), 'logs')
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'run_{timestamp}.log')

    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    ))

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(logging.Formatter(
        '%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%H:%M:%S',
    ))

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(file_handler)
    root.addHandler(console_handler)

    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)


def main():
    setup_logging()

    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    app.setStyleSheet("""
        QMainWindow, QWidget { font-family: "Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "Segoe UI", sans-serif; }
        QTabBar::tab { padding: 8px 20px; min-width: 120px; }
        QGroupBox { font-weight: bold; border: 1px solid #ccc; border-radius: 5px; margin-top: 10px; padding-top: 10px; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
        QPushButton { padding: 6px 16px; border-radius: 4px; border: 1px solid #aaa; background: #f0f0f0; }
        QPushButton:hover { background: #e0e0e0; }
        QPushButton:pressed { background: #d0d0d0; }
        QPushButton:disabled { background: #e8e8e8; color: #999; }
        QProgressBar { border: 1px solid #aaa; border-radius: 4px; text-align: center; height: 22px; }
        QProgressBar::chunk { background-color: #4a90d9; border-radius: 3px; }
        QSlider::groove:horizontal { height: 6px; background: #ddd; border-radius: 3px; }
        QSlider::handle:horizontal { background: #4a90d9; width: 16px; margin: -5px 0; border-radius: 8px; }
        QTableWidget { gridline-color: #e0e0e0; }
        QTableWidget::item:selected { background: #d0e4f7; }
    """)

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
