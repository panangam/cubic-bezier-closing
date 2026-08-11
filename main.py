import json
import sys
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout,
    QVBoxLayout, QPushButton, QDoubleSpinBox, QLabel, QCheckBox,
    QComboBox, QLineEdit,
)

from curve_geometry.polyline import (
    curve_coordinates_to_points,
    curve_segments_to_polylines,
    evaluate_polyline,
    find_valid_arcs,
)

CURVES_FILE = Path(__file__).with_name("curves.json")
DEFAULT_CURVES = {
    "simple": {
        "coordinates": [[2.0, 2.0], [2.0, 8.0], [8.0, 8.0]],
        "closed": False,
    }
}


class PolylineApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Interactive Polyline Editor")
        self.resize(900, 600)
        self.curves = self.load_curve_file()
        initial_curve_name = next(iter(self.curves))
        initial_curve = self.curves[initial_curve_name]

        # Main Layout: Horizontal splitter split into Sidebar and Plot
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        # ------------------ SIDEBAR CONTROLS ------------------
        sidebar = QWidget()
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar.setFixedWidth(220)

        sidebar_layout.addWidget(QLabel("Saved Curve:"))
        self.curve_selector = QComboBox()
        self.curve_selector.addItems(self.curves)
        sidebar_layout.addWidget(self.curve_selector)

        self.curve_name_input = QLineEdit()
        self.curve_name_input.setPlaceholderText("New curve name")
        sidebar_layout.addWidget(self.curve_name_input)

        self.save_new_curve_btn = QPushButton("Save New Curve")
        self.save_new_curve_btn.clicked.connect(self.save_new_curve)
        sidebar_layout.addWidget(self.save_new_curve_btn)

        self.save_current_curve_btn = QPushButton("Save Current")
        self.save_current_curve_btn.clicked.connect(self.save_current_curve)
        sidebar_layout.addWidget(self.save_current_curve_btn)

        # Number Box
        sidebar_layout.addWidget(QLabel("Evaluation Parameter:"))
        self.num_box = QDoubleSpinBox()
        self.num_box.setRange(0.0, 1000.0)
        self.num_box.setDecimals(3)
        self.num_box.setSingleStep(0.1)
        self.num_box.setValue(1)
        sidebar_layout.addWidget(self.num_box)

        # Open/Close Toggle Button
        self.toggle_closed_btn = QPushButton("Toggle open/close")
        self.toggle_closed_btn.clicked.connect(self.toggle_closed)
        sidebar_layout.addWidget(self.toggle_closed_btn)

        self.reverse_points_btn = QPushButton("Reverse Point Order")
        self.reverse_points_btn.clicked.connect(self.reverse_points)
        sidebar_layout.addWidget(self.reverse_points_btn)

        self.show_offsets = QCheckBox("Show offset segments")
        self.show_offsets.setChecked(True)
        self.show_offsets.toggled.connect(self.update_result_visibility)
        sidebar_layout.addWidget(self.show_offsets)

        self.show_offset_arcs = QCheckBox("Show offset arcs")
        self.show_offset_arcs.setChecked(True)
        self.show_offset_arcs.toggled.connect(self.update_result_visibility)
        sidebar_layout.addWidget(self.show_offset_arcs)

        self.show_intersection_circles = QCheckBox("Show intersection circles")
        self.show_intersection_circles.setChecked(True)
        self.show_intersection_circles.toggled.connect(self.update_result_visibility)
        sidebar_layout.addWidget(self.show_intersection_circles)

        self.show_tangent_points = QCheckBox("Show tangent points")
        self.show_tangent_points.setChecked(True)
        self.show_tangent_points.toggled.connect(self.update_result_visibility)
        sidebar_layout.addWidget(self.show_tangent_points)

        self.show_convex_corners = QCheckBox("Show convex corners")
        self.show_convex_corners.setChecked(False)
        self.show_convex_corners.toggled.connect(self.update_result_visibility)
        sidebar_layout.addWidget(self.show_convex_corners)

        self.show_non_arc_segments = QCheckBox("Show non-arc segments")
        self.show_non_arc_segments.setChecked(True)
        self.show_non_arc_segments.toggled.connect(self.update_result_visibility)
        sidebar_layout.addWidget(self.show_non_arc_segments)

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
        initial_points = np.array(initial_curve["coordinates"])
        self.is_closed = initial_curve["closed"]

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
        self.offset_arcs = pg.PlotDataItem(pen=pg.mkPen("y", width=2))
        self.intersection_circles = pg.PlotDataItem(pen=pg.mkPen("c", width=2))
        self.arc_line_intersection_circles = pg.PlotDataItem(
            pen=pg.mkPen("m", width=2)
        )
        self.arc_arc_intersection_circles = pg.PlotDataItem(
            pen=pg.mkPen(255, 140, 0, width=2)
        )
        self.line_line_tangent_points = pg.ScatterPlotItem(
            size=10, pen=pg.mkPen("c", width=2), brush=pg.mkBrush(0, 255, 255, 120)
        )
        self.arc_line_tangent_points = pg.ScatterPlotItem(
            size=10, pen=pg.mkPen("m", width=2), brush=pg.mkBrush(255, 0, 255, 120)
        )
        self.arc_arc_tangent_points = pg.ScatterPlotItem(
            size=10,
            pen=pg.mkPen(255, 140, 0, width=2),
            brush=pg.mkBrush(255, 140, 0, 120),
        )
        self.convex_corners = pg.ScatterPlotItem(
            size=14,
            pen=pg.mkPen("g", width=2),
            brush=pg.mkBrush(0, 200, 0, 120),
        )
        self.convex_corners.setZValue(5)
        self.non_arc_lines = pg.PlotDataItem(pen=pg.mkPen(50, 220, 50, width=4))
        self.non_arc_lines.setZValue(4)
        self.plot.addItem(self.offset_lines)
        self.plot.addItem(self.offset_arcs)
        self.plot.addItem(self.intersection_circles)
        self.plot.addItem(self.arc_line_intersection_circles)
        self.plot.addItem(self.arc_arc_intersection_circles)
        self.plot.addItem(self.line_line_tangent_points)
        self.plot.addItem(self.arc_line_tangent_points)
        self.plot.addItem(self.arc_arc_tangent_points)
        self.plot.addItem(self.convex_corners)
        self.plot.addItem(self.non_arc_lines)
        self.curve_selector.currentTextChanged.connect(self.load_selected_curve)
        self.polyline.sigRegionChangeFinished.connect(self.on_reevaluate)
        self.num_box.valueChanged.connect(self.on_reevaluate)
        self.on_reevaluate()

    def load_curve_file(self):
        if not CURVES_FILE.exists():
            with CURVES_FILE.open("w") as file:
                json.dump(DEFAULT_CURVES, file, indent=2)
        with CURVES_FILE.open() as file:
            return json.load(file)

    def write_curve_file(self):
        with CURVES_FILE.open("w") as file:
            json.dump(self.curves, file, indent=2)

    def current_curve_data(self):
        return {
            "coordinates": self.polyline_points().tolist(),
            "closed": self.is_closed,
        }

    def load_selected_curve(self, name):
        curve = self.curves[name]
        self.is_closed = curve["closed"]
        self.replace_polyline_points(curve["coordinates"])

    def save_current_curve(self):
        name = self.curve_selector.currentText()
        self.curves[name] = self.current_curve_data()
        self.write_curve_file()

    def save_new_curve(self):
        name = self.curve_name_input.text().strip()
        if not name:
            return
        self.curves[name] = self.current_curve_data()
        self.write_curve_file()
        if self.curve_selector.findText(name) == -1:
            self.curve_selector.addItem(name)
        self.curve_selector.setCurrentText(name)
        self.curve_name_input.clear()

    def polyline_points(self):
        """Return the vertices in plot coordinates."""
        return np.array([
            [point.x(), point.y()]
            for _, point in self.polyline.getLocalHandlePositions()
        ])

    def replace_polyline_points(self, points):
        """Rebuild the ROI and reevaluate once after all handles are in place."""
        with QSignalBlocker(self.polyline):
            self.polyline.setPoints(points, closed=self.is_closed)
        self.on_reevaluate()

    def toggle_closed(self):
        """Changes whether the first and last point connect dynamically."""
        self.is_closed = not self.is_closed
        self.replace_polyline_points(self.polyline_points())

    def reverse_points(self):
        """Reverse the directed order of the polyline vertices."""
        self.replace_polyline_points(self.polyline_points()[::-1])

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
        self.draw_offset_arcs(result)

        self.draw_intersection_circles(
            self.intersection_circles, result.intersection_points, result.offset
        )
        self.draw_intersection_circles(
            self.arc_line_intersection_circles,
            result.arc_line_intersection_points,
            result.offset,
        )
        self.draw_intersection_circles(
            self.arc_arc_intersection_circles,
            result.arc_arc_intersection_points,
            result.offset,
        )
        self.draw_tangent_points(
            self.line_line_tangent_points,
            np_points,
            result.intersection_curve_coordinates,
        )
        self.draw_tangent_points(
            self.arc_line_tangent_points,
            np_points,
            result.arc_line_intersection_curve_coordinates,
        )
        self.draw_tangent_points(
            self.arc_arc_tangent_points,
            np_points,
            result.arc_arc_intersection_curve_coordinates,
        )
        self.draw_non_arc_segments(np_points, result.non_arc_segments)

        convex_corner_mask = find_valid_arcs(np_points, self.is_closed)
        convex_corners = np_points[convex_corner_mask]
        self.convex_corners.setData(pos=convex_corners)
        self.update_result_visibility()

        print("\n--- Running Evaluation ---")
        print(f"Number Box Parameter: {param_value}")
        print(f"Polyline Status: {'Closed Loop' if self.is_closed else 'Open Polyline'}")
        print(f"Total Nodes: {len(np_points)}")
        print("Coordinates Matrix (NumPy):\n", np_points)
        print(f"Offset Segments: {len(result.offset_segments)}")
        print(f"Intersections: {len(result.intersection_points)}")
        print(f"Arc-Line Intersections: {len(result.arc_line_intersection_points)}")
        print(f"Arc-Arc Intersections: {len(result.arc_arc_intersection_points)}")
        print(f"Arc Segments: {len(result.arc_segments)}")
        print(f"Non-Arc Segments: {len(result.non_arc_segments)}")
        print(f"Convex Corners: {len(convex_corners)}")

    def draw_intersection_circles(self, item, centers, radius):
        angles = np.linspace(0, 2 * np.pi, 129)
        unit_circle = np.column_stack((np.cos(angles), np.sin(angles)))
        circles = centers[:, None, :] + abs(radius) * unit_circle
        circle_data = np.concatenate(
            (circles, np.full((len(circles), 1, 2), np.nan)), axis=1
        ).reshape(-1, 2)
        item.setData(circle_data[:, 0], circle_data[:, 1])

    def draw_offset_arcs(self, result):
        start_angles = np.arctan2(
            result.arc_start_directions[:, 1],
            result.arc_start_directions[:, 0],
        )
        end_angles = np.arctan2(
            result.arc_end_directions[:, 1],
            result.arc_end_directions[:, 0],
        )
        sweeps = (end_angles - start_angles) % (2 * np.pi)
        arcs = []
        for center, start, sweep in zip(result.arc_centers, start_angles, sweeps):
            angles = start + np.linspace(0, sweep, 65)
            arc = center + abs(result.offset) * np.column_stack((
                np.cos(angles), np.sin(angles)
            ))
            arcs.append(np.vstack((arc, [np.nan, np.nan])))
        arc_data = np.concatenate(arcs) if arcs else np.empty((0, 2))
        self.offset_arcs.setData(arc_data[:, 0], arc_data[:, 1])

    def draw_tangent_points(self, item, points, curve_coordinates):
        tangent_points = curve_coordinates_to_points(
            points, self.is_closed, curve_coordinates
        ).reshape(-1, 2)
        item.setData(pos=tangent_points)

    def draw_non_arc_segments(self, points, curve_segments):
        polylines = curve_segments_to_polylines(
            points, self.is_closed, curve_segments
        )
        if polylines:
            plot_data = np.concatenate([
                np.vstack((polyline, [np.nan, np.nan]))
                for polyline in polylines
            ])
        else:
            plot_data = np.empty((0, 2))
        self.non_arc_lines.setData(plot_data[:, 0], plot_data[:, 1])

    def update_result_visibility(self):
        self.offset_lines.setVisible(self.show_offsets.isChecked())
        self.offset_arcs.setVisible(self.show_offset_arcs.isChecked())
        self.intersection_circles.setVisible(
            self.show_intersection_circles.isChecked()
        )
        self.arc_line_intersection_circles.setVisible(
            self.show_intersection_circles.isChecked()
        )
        self.arc_arc_intersection_circles.setVisible(
            self.show_intersection_circles.isChecked()
        )
        self.line_line_tangent_points.setVisible(
            self.show_tangent_points.isChecked()
        )
        self.arc_line_tangent_points.setVisible(
            self.show_tangent_points.isChecked()
        )
        self.arc_arc_tangent_points.setVisible(
            self.show_tangent_points.isChecked()
        )
        self.convex_corners.setVisible(self.show_convex_corners.isChecked())
        self.non_arc_lines.setVisible(self.show_non_arc_segments.isChecked())

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PolylineApp()
    window.show()
    sys.exit(app.exec())
