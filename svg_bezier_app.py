import argparse
import sys
from pathlib import Path
from xml.etree import ElementTree

import colorcet as cc
import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from svg.path import Close, CubicBezier, Move, parse_path

from curve_geometry.bezier import (
    analyze_cubic_bezier,
    curvature_comb,
    sample_cubic_bezier,
    subdivide_cubic_beziers,
)


def load_first_cubic_path(filename):
    """Load the first SVG path whose geometric segments are all cubic Béziers."""
    root = ElementTree.parse(filename).getroot()
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "path" or "d" not in element.attrib:
            continue
        parsed = parse_path(element.attrib["d"])
        cubic_segments = [segment for segment in parsed if isinstance(segment, CubicBezier)]
        if cubic_segments and all(
            isinstance(segment, (Move, CubicBezier))
            or (
                isinstance(segment, Close)
                and np.isclose(abs(segment.end - segment.start), 0.0)
            )
            for segment in parsed
        ):
            return np.array([
                [
                    [segment.start.real, segment.start.imag],
                    [segment.control1.real, segment.control1.imag],
                    [segment.control2.real, segment.control2.imag],
                    [segment.end.real, segment.end.imag],
                ]
                for segment in cubic_segments
            ])
    raise ValueError("the SVG contains no path composed entirely of cubic Béziers")


def separated_plot_data(parts):
    return np.concatenate([
        np.vstack((part, [np.nan, np.nan]))
        for part in parts
    ])


def rectangle_plot_data(minimum, maximum):
    return np.array([
        [minimum[0], minimum[1]],
        [maximum[0], minimum[1]],
        [maximum[0], maximum[1]],
        [minimum[0], maximum[1]],
        [minimum[0], minimum[1]],
    ])


class SvgBezierApp(QMainWindow):
    def __init__(self, filename, cubic_segments):
        super().__init__()
        self.cubic_segments = cubic_segments
        self.setWindowTitle(f"SVG Cubic Bézier Viewer — {Path(filename).name}")
        self.resize(1000, 700)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        sidebar = QWidget()
        sidebar.setFixedWidth(220)
        sidebar_layout = QVBoxLayout(sidebar)

        self.show_control_points = self.add_checkbox(
            sidebar_layout, "Show control points"
        )
        self.show_control_segments = self.add_checkbox(
            sidebar_layout, "Show control segments"
        )
        self.show_bezier_curve = self.add_checkbox(
            sidebar_layout, "Show Bézier curve"
        )
        self.show_split_pieces = self.add_checkbox(
            sidebar_layout, "Show monotone pieces and boxes"
        )
        self.show_original_box = self.add_checkbox(
            sidebar_layout, "Show original bounding boxes"
        )

        self.subdivide_button = QPushButton("Subdivide all in half")
        self.subdivide_button.clicked.connect(self.subdivide_all)
        sidebar_layout.addWidget(self.subdivide_button)
        sidebar_layout.addStretch()
        main_layout.addWidget(sidebar)

        graph_widget = pg.GraphicsLayoutWidget()
        main_layout.addWidget(graph_widget)
        self.plot = graph_widget.addPlot(title="First all-cubic path in the SVG")
        self.plot.setAspectLocked(lock=True, ratio=1)
        self.plot.invertY(True)
        self.plot.showGrid(x=True, y=True)

        self.control_segments = pg.PlotDataItem(
            pen=pg.mkPen(140, 140, 140, width=2)
        )
        self.bezier_curve = pg.PlotDataItem(
            pen=pg.mkPen(255, 200, 0, width=3)
        )
        self.curvature_comb = pg.PlotDataItem(
            pen=pg.mkPen(0, 200, 140, width=2)
        )
        self.original_boxes = pg.PlotDataItem(
            pen=pg.mkPen(220, 220, 220, width=2)
        )
        self.split_piece_items = []
        for item in (
            self.control_segments,
            self.bezier_curve,
            self.curvature_comb,
            self.original_boxes,
        ):
            self.plot.addItem(item)

        self.control_points = []
        self.control_point_bindings = None
        self.create_control_points()
        self.draw()
        self.update_visibility()
        self.plot.autoRange()

    def add_checkbox(self, layout, text):
        checkbox = QCheckBox(text)
        checkbox.setChecked(True)
        checkbox.toggled.connect(self.update_visibility)
        layout.addWidget(checkbox)
        return checkbox

    def subdivide_all(self):
        self.cubic_segments = subdivide_cubic_beziers(self.cubic_segments)
        self.create_control_points()
        self.draw()
        self.update_visibility()

    def create_control_points(self):
        for target in self.control_points:
            self.plot.removeItem(target)
        self.control_points.clear()

        shared_endpoints = {}
        bindings = []
        for segment in self.cubic_segments:
            segment_bindings = []
            for point_index, point in enumerate(segment):
                key = (
                    tuple(np.round(point, decimals=12))
                    if point_index in (0, 3)
                    else None
                )
                target_index = shared_endpoints.get(key) if key is not None else None
                if target_index is None:
                    target = pg.TargetItem(
                        pos=point,
                        size=12,
                        symbol="o",
                        pen=pg.mkPen(50, 150, 255, width=2),
                        brush=pg.mkBrush(50, 150, 255, 140),
                        movable=True,
                    )
                    target.sigPositionChanged.connect(self.control_points_moved)
                    target_index = len(self.control_points)
                    self.control_points.append(target)
                    self.plot.addItem(target)
                    if key is not None:
                        shared_endpoints[key] = target_index
                segment_bindings.append(target_index)
            bindings.append(segment_bindings)
        self.control_point_bindings = np.array(bindings)

    def control_points_moved(self, *_):
        positions = np.array([
            [target.pos().x(), target.pos().y()]
            for target in self.control_points
        ])
        self.cubic_segments = positions[self.control_point_bindings]
        self.draw()

    def draw(self):
        cubic_segments = self.cubic_segments

        control_data = separated_plot_data(cubic_segments)
        self.control_segments.setData(control_data[:, 0], control_data[:, 1])

        curve_data = separated_plot_data([
            sample_cubic_bezier(control_points)
            for control_points in cubic_segments
        ])
        self.bezier_curve.setData(curve_data[:, 0], curve_data[:, 1])

        comb_lines = []
        original_boxes = []
        piece_index = 0
        parameters = np.linspace(0.0, 1.0, 101)

        for item in self.split_piece_items:
            self.plot.removeItem(item)
        self.split_piece_items.clear()

        for control_points in cubic_segments:
            comb_roots, comb_tips = curvature_comb(control_points)
            comb_lines.extend(
                np.array([root, tip])
                for root, tip in zip(comb_roots, comb_tips)
            )

            analysis = analyze_cubic_bezier(control_points)
            original_boxes.append(rectangle_plot_data(*analysis.bounding_box))
            for piece in analysis.pieces:
                piece_points = piece.evaluate_multi(parameters).T
                endpoints = piece.nodes[:, [0, -1]].T
                box = rectangle_plot_data(
                    endpoints.min(axis=0), endpoints.max(axis=0)
                )
                plot_data = np.vstack((piece_points, [np.nan, np.nan], box))
                item = pg.PlotDataItem(
                    pen=pg.mkPen(cc.glasbey[piece_index % len(cc.glasbey)], width=3)
                )
                item.setData(plot_data[:, 0], plot_data[:, 1])
                self.split_piece_items.append(item)
                self.plot.addItem(item)
                piece_index += 1

        comb_data = separated_plot_data(comb_lines)
        self.curvature_comb.setData(comb_data[:, 0], comb_data[:, 1])
        box_data = separated_plot_data(original_boxes)
        self.original_boxes.setData(box_data[:, 0], box_data[:, 1])

    def update_visibility(self):
        if not hasattr(self, "control_points"):
            return
        for target in self.control_points:
            target.setVisible(self.show_control_points.isChecked())
        self.control_segments.setVisible(self.show_control_segments.isChecked())
        self.bezier_curve.setVisible(self.show_bezier_curve.isChecked())
        for item in self.split_piece_items:
            item.setVisible(self.show_split_pieces.isChecked())
        self.original_boxes.setVisible(self.show_original_box.isChecked())


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Visualize the first all-cubic path in an SVG file."
    )
    parser.add_argument("svg_file", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    try:
        segments = load_first_cubic_path(arguments.svg_file)
    except (OSError, ElementTree.ParseError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error

    app = QApplication(sys.argv)
    window = SvgBezierApp(arguments.svg_file, segments)
    window.show()
    sys.exit(app.exec())
