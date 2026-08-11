import sys

import bezier
import colorcet as cc
import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QMainWindow,
    QVBoxLayout,
    QWidget,
)
from scipy.interpolate import BPoly


def sample_cubic_bezier(control_points, sample_count=201):
    """Sample one cubic Bézier segment represented by four control points."""
    curve = BPoly(control_points[:, None, :], [0.0, 1.0])
    parameters = np.linspace(0.0, 1.0, sample_count)
    return curve(parameters)


def coordinate_extrema(control_points):
    """Return the parameters of all interior x and y extrema."""
    cubic = -control_points[0] + 3 * control_points[1] - 3 * control_points[2] + control_points[3]
    quadratic = 3 * control_points[0] - 6 * control_points[1] + 3 * control_points[2]
    linear = -3 * control_points[0] + 3 * control_points[1]

    roots = []
    for dimension in range(2):
        a = 3 * cubic[dimension]
        b = 2 * quadratic[dimension]
        c = linear[dimension]
        if np.isclose(a, 0.0):
            if not np.isclose(b, 0.0):
                root = -c / b
                if 0.0 < root < 1.0:
                    roots.append(root)
            continue

        discriminant = b * b - 4 * a * c
        if discriminant >= 0.0:
            sqrt_discriminant = np.sqrt(discriminant)
            for root in ((-b - sqrt_discriminant) / (2 * a),
                         (-b + sqrt_discriminant) / (2 * a)):
                if 0.0 < root < 1.0:
                    roots.append(root)

    return np.unique(np.round(roots, decimals=14))


def rectangle_plot_data(minimum, maximum):
    return np.array([
        [minimum[0], minimum[1]],
        [maximum[0], minimum[1]],
        [maximum[0], maximum[1]],
        [minimum[0], maximum[1]],
        [minimum[0], minimum[1]],
    ])

def curvature_comb(control_points, sample_count=10):
    curve = BPoly(control_points[:, None, :], [0.0, 1.0])
    curve_p = curve.derivative()
    curve_pp = curve_p.derivative()
    xs = np.linspace(0.0, 1.0, sample_count)

    B = curve(xs)
    Bp = curve_p(xs)
    Bpp = curve_pp(xs)

    Bp_norm2 = (Bp*Bp).sum(axis=-1, keepdims=True)

    normals = (Bpp - (Bp*Bpp).sum(axis=-1, keepdims=True) * Bp / Bp_norm2) / Bp_norm2
    return B, B + normals


class BezierApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cubic Bézier Editor")
        self.resize(900, 600)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        sidebar = QWidget()
        sidebar.setFixedWidth(190)
        sidebar_layout = QVBoxLayout(sidebar)

        self.show_control_points = QCheckBox("Show control points")
        self.show_control_points.setChecked(True)
        self.show_control_points.toggled.connect(self.update_visibility)
        sidebar_layout.addWidget(self.show_control_points)

        self.show_control_segments = QCheckBox("Show control segments")
        self.show_control_segments.setChecked(True)
        self.show_control_segments.toggled.connect(self.update_visibility)
        sidebar_layout.addWidget(self.show_control_segments)

        self.show_bezier_curve = QCheckBox("Show Bézier curve")
        self.show_bezier_curve.setChecked(True)
        self.show_bezier_curve.toggled.connect(self.update_visibility)
        sidebar_layout.addWidget(self.show_bezier_curve)

        self.show_split_pieces = QCheckBox("Show monotone pieces and boxes")
        self.show_split_pieces.setChecked(True)
        self.show_split_pieces.toggled.connect(self.update_visibility)
        sidebar_layout.addWidget(self.show_split_pieces)

        self.show_original_box = QCheckBox("Show original bounding box")
        self.show_original_box.setChecked(True)
        self.show_original_box.toggled.connect(self.update_visibility)
        sidebar_layout.addWidget(self.show_original_box)
        sidebar_layout.addStretch()
        main_layout.addWidget(sidebar)

        self.graph_widget = pg.GraphicsLayoutWidget()
        main_layout.addWidget(self.graph_widget)
        self.plot = self.graph_widget.addPlot(title="Drag the four control points")
        self.plot.setAspectLocked(lock=True, ratio=1)
        self.plot.setXRange(0, 10)
        self.plot.setYRange(0, 10)
        self.plot.showGrid(x=True, y=True)

        self.control_segments = pg.PlotDataItem(pen=pg.mkPen(140, 140, 140, width=2))
        self.bezier_curve = pg.PlotDataItem(pen=pg.mkPen(255, 200, 0, width=3))
        self.curvature_comb = pg.PlotDataItem(pen=pg.mkPen(0, 200, 140, width=3))
        self.original_box = pg.PlotDataItem(pen=pg.mkPen(220, 220, 220, width=2))
        self.split_piece_items = []
        self.plot.addItem(self.control_segments)
        self.plot.addItem(self.bezier_curve)
        self.plot.addItem(self.curvature_comb)
        self.plot.addItem(self.original_box)

        initial_points = np.array([
            [1.5, 2.0],
            [2.5, 8.0],
            [7.5, 8.0],
            [8.5, 2.0],
        ])
        self.control_points = []
        for index, point in enumerate(initial_points):
            target = pg.TargetItem(
                pos=point,
                size=16,
                symbol="o",
                pen=pg.mkPen(50, 150, 255, width=2),
                brush=pg.mkBrush(50, 150, 255, 140),
                movable=True,
                label=f"P{index}",
                labelOpts={"offset": (12, -12)},
            )
            target.sigPositionChanged.connect(self.recalculate)
            self.control_points.append(target)
            self.plot.addItem(target)

        self.recalculate()

    def control_point_positions(self):
        return np.array([
            [target.pos().x(), target.pos().y()]
            for target in self.control_points
        ])

    def recalculate(self, *_):
        control_points = self.control_point_positions()
        self.control_segments.setData(control_points[:, 0], control_points[:, 1])
        curve_points = sample_cubic_bezier(control_points)
        self.bezier_curve.setData(curve_points[:, 0], curve_points[:, 1])
        comb_roots, comb_tips = curvature_comb(control_points)
        self.curvature_comb.setData(np.stack((
            comb_roots, comb_tips, np.full((comb_roots.shape[0], 2), np.nan)
        ), axis=1).reshape(-1, 2))

        extrema = coordinate_extrema(control_points)
        split_parameters = np.concatenate(([0.0], extrema, [1.0]))
        curve = bezier.Curve(np.asfortranarray(control_points.T), degree=3)

        for item in self.split_piece_items:
            self.plot.removeItem(item)
        self.split_piece_items.clear()

        palette = cc.glasbey
        local_parameters = np.linspace(0.0, 1.0, 101)
        for index, (start, end) in enumerate(zip(split_parameters[:-1], split_parameters[1:])):
            piece = curve.specialize(start, end)
            piece_points = piece.evaluate_multi(local_parameters).T
            endpoints = piece.nodes[:, [0, -1]].T
            box = rectangle_plot_data(endpoints.min(axis=0), endpoints.max(axis=0))
            plot_data = np.vstack((piece_points, [np.nan, np.nan], box))
            item = pg.PlotDataItem(pen=pg.mkPen(palette[index], width=3))
            item.setData(plot_data[:, 0], plot_data[:, 1])
            item.setVisible(self.show_split_pieces.isChecked())
            self.split_piece_items.append(item)
            self.plot.addItem(item)

        extrema_points = curve.evaluate_multi(split_parameters).T
        original_box = rectangle_plot_data(
            extrema_points.min(axis=0), extrema_points.max(axis=0)
        )
        self.original_box.setData(original_box[:, 0], original_box[:, 1])

    def update_visibility(self):
        for target in self.control_points:
            target.setVisible(self.show_control_points.isChecked())
        self.control_segments.setVisible(self.show_control_segments.isChecked())
        self.bezier_curve.setVisible(self.show_bezier_curve.isChecked())
        for item in self.split_piece_items:
            item.setVisible(self.show_split_pieces.isChecked())
        self.original_box.setVisible(self.show_original_box.isChecked())


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = BezierApp()
    window.show()
    sys.exit(app.exec())
