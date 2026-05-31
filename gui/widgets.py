"""
Reusable styled widgets and the application stylesheet.
"""

from PyQt5.QtWidgets import (
    QGroupBox, QLabel, QPushButton, QProgressBar, QTextEdit,
    QVBoxLayout, QHBoxLayout, QWidget, QFileDialog,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont


# ------------------------------------------------------------------
# Global stylesheet
# ------------------------------------------------------------------
STYLESHEET = """
QMainWindow {
    background-color: #1e1e2e;
}
QTabWidget::pane {
    border: 1px solid #45475a;
    background: #1e1e2e;
    border-radius: 6px;
}
QTabBar::tab {
    background: #313244;
    color: #cdd6f4;
    padding: 10px 24px;
    margin-right: 2px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-size: 13px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #45475a;
    color: #f5c2e7;
}
QTabBar::tab:hover {
    background: #585b70;
}
QGroupBox {
    font-size: 14px;
    font-weight: 700;
    color: #cba6f7;
    border: 1px solid #45475a;
    border-radius: 8px;
    margin-top: 14px;
    padding-top: 20px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 6px;
}
QLabel {
    color: #cdd6f4;
    font-size: 13px;
}
QPushButton {
    background-color: #89b4fa;
    color: #1e1e2e;
    border: none;
    padding: 9px 22px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 700;
    min-width: 110px;
}
QPushButton:hover {
    background-color: #b4d0fb;
}
QPushButton:pressed {
    background-color: #74c7ec;
}
QPushButton:disabled {
    background-color: #585b70;
    color: #7f849c;
}
QPushButton#danger {
    background-color: #f38ba8;
}
QPushButton#danger:hover {
    background-color: #f5a0ba;
}
QPushButton#success {
    background-color: #a6e3a1;
}
QPushButton#success:hover {
    background-color: #bbf0b7;
}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 5px;
    padding: 7px 10px;
    font-size: 13px;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #89b4fa;
}
QTextEdit {
    background-color: #181825;
    color: #a6adc8;
    border: 1px solid #45475a;
    border-radius: 6px;
    font-family: "Cascadia Code", "Fira Code", "Consolas", monospace;
    font-size: 12px;
    padding: 8px;
}
QProgressBar {
    background-color: #313244;
    border: none;
    border-radius: 5px;
    text-align: center;
    color: #cdd6f4;
    font-weight: 600;
    height: 22px;
}
QProgressBar::chunk {
    background-color: #89b4fa;
    border-radius: 5px;
}
QTableWidget {
    background-color: #1e1e2e;
    color: #cdd6f4;
    gridline-color: #45475a;
    border: 1px solid #45475a;
    border-radius: 6px;
    font-size: 12px;
}
QTableWidget::item {
    padding: 4px 8px;
}
QHeaderView::section {
    background-color: #313244;
    color: #cba6f7;
    border: 1px solid #45475a;
    padding: 6px;
    font-weight: 700;
}
QScrollBar:vertical {
    background: #1e1e2e;
    width: 10px;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background: #585b70;
    border-radius: 5px;
    min-height: 30px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""


# ------------------------------------------------------------------
# Helper constructors
# ------------------------------------------------------------------
def make_section_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #f5c2e7;")
    return lbl


def make_log_widget() -> QTextEdit:
    log = QTextEdit()
    log.setReadOnly(True)
    log.setMaximumHeight(220)
    return log


def make_path_row(label_text: str, browse_caption: str, file_filter: str = ""):
    """Returns (layout, line_edit, browse_button)."""
    from PyQt5.QtWidgets import QLineEdit

    layout = QHBoxLayout()
    lbl = QLabel(label_text)
    lbl.setFixedWidth(140)
    line = QLineEdit()
    line.setPlaceholderText("Select path …")
    btn = QPushButton("Browse")
    btn.setFixedWidth(90)

    def _browse():
        if file_filter:
            path, _ = QFileDialog.getOpenFileName(None, browse_caption, "", file_filter)
        else:
            path = QFileDialog.getExistingDirectory(None, browse_caption)
        if path:
            line.setText(path)

    btn.clicked.connect(_browse)
    layout.addWidget(lbl)
    layout.addWidget(line, stretch=1)
    layout.addWidget(btn)
    return layout, line, btn
