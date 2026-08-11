import sys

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
        self.plot.addItem(self.control_segments)
        self.plot.addItem(self.bezier_curve)
        self.plot.addItem(self.curvature_comb)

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

    def update_visibility(self):
        for target in self.control_points:
            target.setVisible(self.show_control_points.isChecked())
        self.control_segments.setVisible(self.show_control_segments.isChecked())
        self.bezier_curve.setVisible(self.show_bezier_curve.isChecked())


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = BezierApp()
    window.show()
    sys.exit(app.exec())
