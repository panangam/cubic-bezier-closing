import sys
import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout,
    QVBoxLayout, QPushButton, QSpinBox, QLabel
)


class PolylineApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Interactive Polyline Editor")
        self.resize(900, 600)

        # Main Layout: Horizontal splitter split into Sidebar and Plot
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        # ------------------ SIDEBAR CONTROLS ------------------
        sidebar = QWidget()
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar.setFixedWidth(220)

        # Number Box (QSpinBox)
        sidebar_layout.addWidget(QLabel("Evaluation Parameter:"))
        self.num_box = QSpinBox()
        self.num_box.setRange(1, 1000)
        self.num_box.setValue(42)
        sidebar_layout.addWidget(self.num_box)

        # Open/Close Toggle Button
        self.toggle_closed_btn = QPushButton("Close Polyline")
        self.toggle_closed_btn.clicked.connect(self.toggle_closed)
        sidebar_layout.addWidget(self.toggle_closed_btn)

        # Spacer to push evaluation button lower
        sidebar_layout.addStretch()

        # Reevaluation Button
        self.eval_button = QPushButton("Reevaluate")
        self.eval_button.setStyleSheet("background-color: #2ca02c; color: white; font-weight: bold;")
        self.eval_button.clicked.connect(self.on_reevaluate)
        sidebar_layout.addWidget(self.eval_button)

        main_layout.addWidget(sidebar)

        # ------------------ GRAPHICS CANVAS ------------------
        self.graph_widget = pg.GraphicsLayoutWidget()
        main_layout.addWidget(self.graph_widget)

        # Setup 2D Plot view box
        self.plot = self.graph_widget.addPlot(title="Drag handles | Right-click handle to delete | Hover & click line to add")
        self.plot.setXRange(0, 10)
        self.plot.setYRange(0, 10)
        self.plot.showGrid(x=True, y=True)

        # ------------------ INTERACTIVE POLYLINE ------------------
        initial_points = np.array([[2, 2], [2, 8], [8, 8]])
        self.is_closed = False

        # PolyLineROI handles node manipulation natively
        self.polyline = pg.PolyLineROI(
            positions=initial_points,
            closed=self.is_closed,
            movable=False,
            resizable=False,
            rotatable=False,
            removable=False,
        )
        self.plot.addItem(self.polyline)

    def polyline_points(self):
        """Return the vertices in plot coordinates."""
        return np.array([
            [point.x(), point.y()]
            for _, point in self.polyline.getLocalHandlePositions()
        ])

    def toggle_closed(self):
        """Changes whether the first and last point connect dynamically."""
        self.is_closed = not self.is_closed
        self.polyline.setPoints(self.polyline_points(), closed=self.is_closed)
        self.toggle_closed_btn.setText(
            "Open Polyline" if self.is_closed else "Close Polyline"
        )

    def on_reevaluate(self):
        """Triggered when the user clicks 'Reevaluate'."""
        np_points = self.polyline_points()
        param_value = self.num_box.value()

        print("\n--- Running Evaluation ---")
        print(f"Number Box Parameter: {param_value}")
        print(f"Polyline Status: {'Closed Loop' if self.is_closed else 'Open Polyline'}")
        print(f"Total Nodes: {len(np_points)}")
        print("Coordinates Matrix (NumPy):\n", np_points)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PolylineApp()
    window.show()
    sys.exit(app.exec())
