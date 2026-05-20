"""Live pyqtgraph visualization for VO trajectories and components."""

from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np

try:
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
except ImportError:  # pragma: no cover - depends on runtime environment
    pg = None
    QtCore = None
    QtGui = None
    QtWidgets = None


@dataclass
class LivePlotConfig:
    enable: bool = True
    max_points: int = 2000
    history_sec: float = 0.0
    redraw_hz: float = 10.0
    antialias: bool = False
    curve_downsampling: bool = False
    figure_title: str = "Live VO: Estimate vs Ground Truth"


@dataclass
class LiveTrajectoryPlotter:
    """Plots XY trajectory and x/y/z position traces (estimate vs ground truth)."""

    cfg: LivePlotConfig = field(default_factory=LivePlotConfig)

    t_data: list[float] = field(default_factory=list)
    est_xyz: list[np.ndarray] = field(default_factory=list)
    gt_xyz: list[np.ndarray] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.app = None
        self.window = None
        self.curves = {}
        self.component_plots = []
        self._last_redraw_wall = 0.0
        redraw_hz = float(self.cfg.redraw_hz)
        self._redraw_interval_sec = 0.0 if redraw_hz <= 0.0 else (1.0 / redraw_hz)

        if not self.cfg.enable:
            return

        if pg is None or QtWidgets is None or QtCore is None or QtGui is None:
            raise RuntimeError(
                "Live plotting requires 'pyqtgraph' and a Qt binding (PyQt5/PyQt6/PySide6)."
            )

        self.app = QtWidgets.QApplication.instance()
        if self.app is None:
            self.app = QtWidgets.QApplication([])

        pg.setConfigOptions(
            antialias=bool(self.cfg.antialias),
            background="w",
            foreground="k",
        )

        self.window = pg.GraphicsLayoutWidget(show=False, title=self.cfg.figure_title)
        self.window.resize(1200, 900)
        self.window.setWindowTitle(self.cfg.figure_title)

        tick_font = QtGui.QFont()
        tick_font.setPointSize(11)
        axis_style = {"font-size": "12pt"}

        est_pen = pg.mkPen(color=(220, 60, 60), width=2)
        gt_pen = pg.mkPen(color=(50, 130, 60), width=2, style=QtCore.Qt.PenStyle.DashLine)

        traj_plot = self.window.addPlot(row=0, col=0, colspan=1)
        traj_plot.showGrid(x=True, y=True, alpha=0.25)
        traj_plot.addLegend(labelTextSize="11pt")
        traj_plot.setLabel("left", "y [m]", **axis_style)
        traj_plot.setLabel("bottom", "x [m]", **axis_style)
        traj_plot.getAxis("left").setTickFont(tick_font)
        traj_plot.getAxis("bottom").setTickFont(tick_font)
        traj_plot.setAspectLocked(lock=True, ratio=1.0)
        self.curves["traj_est"] = traj_plot.plot(name="Est XY", pen=est_pen)
        self.curves["traj_gt"] = traj_plot.plot(name="GT XY", pen=gt_pen)
        self.curves["traj_est_now"] = traj_plot.plot(
            name="Est now",
            pen=None,
            symbol="o",
            symbolSize=8,
            symbolBrush=(220, 60, 60),
        )
        self.curves["traj_gt_now"] = traj_plot.plot(
            name="GT now",
            pen=None,
            symbol="o",
            symbolSize=8,
            symbolBrush=(50, 130, 60),
        )

        for row, axis_name in enumerate(("x", "y", "z"), start=1):
            plot = self.window.addPlot(row=row, col=0)
            plot.showGrid(x=True, y=True, alpha=0.25)
            plot.addLegend(labelTextSize="11pt")
            plot.setLabel("left", f"{axis_name} [m]", **axis_style)
            if axis_name == "z":
                plot.setLabel("bottom", "time [s]", **axis_style)
            plot.getAxis("left").setTickFont(tick_font)
            plot.getAxis("bottom").setTickFont(tick_font)
            self.curves[f"{axis_name}_est"] = plot.plot(name=f"Est {axis_name}", pen=est_pen)
            self.curves[f"{axis_name}_gt"] = plot.plot(name=f"GT {axis_name}", pen=gt_pen)
            self.component_plots.append(plot)

        if bool(self.cfg.curve_downsampling):
            for curve in self.curves.values():
                self._optimize_curve(curve)

    @staticmethod
    def _optimize_curve(curve) -> None:
        """Apply pyqtgraph fast-path settings where supported."""
        try:
            curve.setClipToView(True)
        except Exception:
            pass
        try:
            curve.setDownsampling(auto=True, method="peak")
        except Exception:
            pass

    def _trim(self) -> None:
        if len(self.t_data) == 0:
            return

        start_idx = 0

        n = int(self.cfg.max_points)
        if n > 0 and len(self.t_data) > n:
            start_idx = max(start_idx, len(self.t_data) - n)

        history_sec = float(self.cfg.history_sec)
        if history_sec > 0.0 and len(self.t_data) > 1:
            cutoff_t = float(self.t_data[-1]) - history_sec
            t_arr = np.asarray(self.t_data, dtype=float)
            horizon_idx = int(np.searchsorted(t_arr, cutoff_t, side="left"))
            start_idx = max(start_idx, horizon_idx)

        if start_idx > 0:
            self.t_data = self.t_data[start_idx:]
            self.est_xyz = self.est_xyz[start_idx:]
            self.gt_xyz = self.gt_xyz[start_idx:]

    def update(self, t: float, p_est: np.ndarray, p_gt: np.ndarray) -> None:
        if not self.cfg.enable:
            return
        self.t_data.append(float(t))
        self.est_xyz.append(np.asarray(p_est, dtype=float).reshape(3))
        self.gt_xyz.append(np.asarray(p_gt, dtype=float).reshape(3))
        self._trim()
        if self._redraw_interval_sec <= 0.0 or len(self.t_data) <= 2:
            self.redraw()
            return
        now = time.perf_counter()
        if (now - self._last_redraw_wall) >= self._redraw_interval_sec:
            self.redraw()

    def redraw(self) -> None:
        if not self.cfg.enable or len(self.t_data) == 0:
            return

        t = np.asarray(self.t_data, dtype=float)
        est = np.asarray(self.est_xyz, dtype=float)
        gt = np.asarray(self.gt_xyz, dtype=float)

        self.curves["traj_est"].setData(est[:, 0], est[:, 1])
        self.curves["traj_gt"].setData(gt[:, 0], gt[:, 1])
        self.curves["traj_est_now"].setData([est[-1, 0]], [est[-1, 1]])
        self.curves["traj_gt_now"].setData([gt[-1, 0]], [gt[-1, 1]])

        self.curves["x_est"].setData(t, est[:, 0])
        self.curves["x_gt"].setData(t, gt[:, 0])
        self.curves["y_est"].setData(t, est[:, 1])
        self.curves["y_gt"].setData(t, gt[:, 1])
        self.curves["z_est"].setData(t, est[:, 2])
        self.curves["z_gt"].setData(t, gt[:, 2])

        history_sec = float(self.cfg.history_sec)
        if history_sec > 0.0:
            t1 = float(t[-1])
            t0 = max(float(t[0]), t1 - history_sec)
            for plot in self.component_plots:
                plot.setXRange(t0, t1, padding=0.0)

        self.app.processEvents()
        self._last_redraw_wall = time.perf_counter()

    def show(self, block: bool = False) -> None:
        if not self.cfg.enable or self.window is None:
            return
        self.window.show()
        self.app.processEvents()
        if block:
            exec_fn = getattr(self.app, "exec", None)
            if exec_fn is None:
                exec_fn = self.app.exec_
            exec_fn()

    def is_visible(self) -> bool:
        if self.window is None:
            return False
        return bool(self.window.isVisible())

    def save_png(self, path: str) -> None:
        if self.window is None:
            return
        import pyqtgraph.exporters

        exporter = pyqtgraph.exporters.ImageExporter(self.window.scene())
        params = exporter.parameters()
        if "width" in params:
            params["width"] = 2200
        exporter.export(str(path))

    def close(self) -> None:
        if self.window is not None:
            self.window.close()
        if self.app is not None:
            self.app.processEvents()
