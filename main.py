import sys
import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout,
    QVBoxLayout, QPushButton, QDoubleSpinBox, QLabel, QCheckBox
)

from core import evaluate_polyline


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

        # Number Box
        sidebar_layout.addWidget(QLabel("Evaluation Parameter:"))
        self.num_box = QDoubleSpinBox()
        self.num_box.setRange(0.0, 1000.0)
        self.num_box.setDecimals(3)
        self.num_box.setSingleStep(0.1)
        self.num_box.setValue(1)
        sidebar_layout.addWidget(self.num_box)

        # Open/Close Toggle Button
        self.toggle_closed_btn = QPushButton("Close Polyline")
        self.toggle_closed_btn.clicked.connect(self.toggle_closed)
        sidebar_layout.addWidget(self.toggle_closed_btn)

        self.reverse_points_btn = QPushButton("Reverse Point Order")
        self.reverse_points_btn.clicked.connect(self.reverse_points)
        sidebar_layout.addWidget(self.reverse_points_btn)

        self.show_offsets = QCheckBox("Show offset segments")
        self.show_offsets.setChecked(True)
        self.show_offsets.toggled.connect(self.update_result_visibility)
        sidebar_layout.addWidget(self.show_offsets)

        self.show_intersection_circles = QCheckBox("Show intersection circles")
        self.show_intersection_circles.setChecked(True)
        self.show_intersection_circles.toggled.connect(self.update_result_visibility)
        sidebar_layout.addWidget(self.show_intersection_circles)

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
        self.plot.setAspectLocked(lock=True, ratio=1)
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

        self.offset_lines = pg.PlotDataItem(pen=pg.mkPen("y", width=2))
        self.intersection_circles = pg.PlotDataItem(pen=pg.mkPen("c", width=2))
        self.plot.addItem(self.offset_lines)
        self.plot.addItem(self.intersection_circles)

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

    def reverse_points(self):
        """Reverse the directed order of the polyline vertices."""
        self.polyline.setPoints(self.polyline_points()[::-1], closed=self.is_closed)

    def on_reevaluate(self):
        """Triggered when the user clicks 'Reevaluate'."""
        np_points = self.polyline_points()
        param_value = self.num_box.value()

        result = evaluate_polyline(np_points, self.is_closed, param_value)
        segment_data = np.concatenate(
            (result.offset_segments, np.full((len(result.offset_segments), 1, 2), np.nan)),
            axis=1,
        ).reshape(-1, 2)
        self.offset_lines.setData(segment_data[:, 0], segment_data[:, 1])

        angles = np.linspace(0, 2 * np.pi, 129)
        unit_circle = np.column_stack((np.cos(angles), np.sin(angles)))
        circles = result.intersection_points[:, None, :] + abs(result.offset) * unit_circle
        circle_data = np.concatenate(
            (circles, np.full((len(circles), 1, 2), np.nan)), axis=1
        ).reshape(-1, 2)
        self.intersection_circles.setData(circle_data[:, 0], circle_data[:, 1])
        self.update_result_visibility()

        print("\n--- Running Evaluation ---")
        print(f"Number Box Parameter: {param_value}")
        print(f"Polyline Status: {'Closed Loop' if self.is_closed else 'Open Polyline'}")
        print(f"Total Nodes: {len(np_points)}")
        print("Coordinates Matrix (NumPy):\n", np_points)
        print(f"Offset Segments: {len(result.offset_segments)}")
        print(f"Intersections: {len(result.intersection_points)}")

    def update_result_visibility(self):
        self.offset_lines.setVisible(self.show_offsets.isChecked())
        self.intersection_circles.setVisible(
            self.show_intersection_circles.isChecked()
        )

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PolylineApp()
    window.show()
    sys.exit(app.exec())
