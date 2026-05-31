#!/usr/bin/env python3
"""
MEP Multi-Task CNN Analyzer — Application Entry Point
======================================================
Launch the PyQt5 GUI for data loading, model training, and prediction.

Usage:
    python run.py
"""

import sys
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont
from mep_analyzer.gui import MainWindow


def main():
    app = QApplication(sys.argv)

    # Global font
    font = QFont("Segoe UI", 10)
    font.setStyleStrategy(QFont.PreferAntialias)
    app.setFont(font)

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
