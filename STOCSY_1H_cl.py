import os
import sys
import subprocess
import pandas as pd
import numpy as np
from scipy.signal import find_peaks
import matplotlib
from matplotlib.collections import LineCollection
from matplotlib.widgets import SpanSelector
import matplotlib.pyplot as plt
from PyQt6.QtGui import QPainter, QIcon, QImage, QRegion, QPdfWriter, QPageSize, QDesktopServices

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QFileDialog, QMessageBox,
    QLineEdit, QCheckBox, QFrame, QComboBox,
    QGroupBox, QToolButton, QDialog, QFormLayout, QDoubleSpinBox,
    QDialogButtonBox,
)
from PyQt6.QtCore import Qt, QPoint, QSizeF, QMarginsF, QUrl
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.figure import Figure

# Improve: "Clicking on the sum plot is not working."
# -------- STOCSY: covariance and correlation --------

def cov_corr_matrix(data, index_peaks, f2=None):
    """data: points x samples. index_peaks: indices of the driver peaks.
    Returns cov and corr (points x peaks)."""
    X = data.T                                   # samples x points
    n = X.shape[0]
    Xc = X - X.mean(axis=0)                      # mean centered
    Yc = Xc[:, index_peaks]                      # drivers, mean centered
    cov_matrix = Xc.T @ Yc / (n - 1)
    std_x = X.std(axis=0, ddof=1)
    std_y = std_x[index_peaks]
    denom = np.outer(std_x, std_y)
    corr_matrix = np.divide(cov_matrix, denom,
                            out=np.zeros_like(cov_matrix), where=denom != 0)
    return cov_matrix, corr_matrix

# -------- Settings --------
DEFAULT_PEAK_THRESHOLD = 10    # % of the maximum of the sum spectrum, used if the box is empty
STOCSY_CMAP = "jet"
STOCSY_LINEWIDTH = 2
DEFAULT_TRACE_COV = 5          # peak picking of the STOCSY trace: % of the trace maximum
DEFAULT_TRACE_CORR = 0.5       # peak picking of the STOCSY trace: minimum correlation
TRACE_PEAK_COLOR = (0, 0.63, 0)   # green circles

# Public databases: the picked peaks are copied (ppm, one per line) and the search page opens
PUBLIC_DATABASES = {
    "HMDB": "https://hmdb.ca/spectra/nmr_one_d_search/new",
    "GISSMO": "https://gissmo.bmrb.io/peak_search",
    "COLMAR": "https://spin.ccic.osu.edu/index.php/query1d",
    "BMRB": "https://bmrb.io/search/multiple_peak_search.php",
}

# -------- View settings --------
ZOOM_STEP = 0.7            # zoom-in factor for the +/- buttons (zoom out uses 1/ZOOM_STEP)
WHEEL_STEP = 0.8           # zoom-in factor per mouse-wheel step
MPL_ICONS = os.path.join(matplotlib.get_data_path(), "images")   # toolbar icons

# Other apps opened from the buttons. They are looked for in this folder and in the
# sibling folders of the GitHub folder (Documents/GitHub/NMRMultiDB, ...)
NMRMULTIDB_FILE = ("NMRMultiDB_Cl.py", ["NMRMultiDB"])
COSY_FILE = ("COSY_Graph.py", ["COSY", "COSY-Graph"])


# -------- Matplotlib Canvas --------
class MplCanvas(FigureCanvasQTAgg):
    def __init__(self):
        self.fig = Figure(tight_layout=True)
        super().__init__(self.fig)
        self.ax = None   # 👈 No crear eje al inicio


# -------- View panel: zoom / pan / save (same as NMRMultiDB) --------
def tool_button(text="", tooltip="", icon=None, checkable=False):
    button = QToolButton()
    if icon:
        button.setIcon(QIcon(os.path.join(MPL_ICONS, icon)))
    else:
        button.setText(text)
    button.setToolTip(tooltip)
    button.setCheckable(checkable)
    button.setMinimumSize(30, 28)
    return button


class PlotViewPanel(QGroupBox):
    """
    Replaces the matplotlib toolbar. The toolbar is kept hidden and driven by these buttons.
    Wheel: zoom ppm at the cursor. Ctrl + wheel: zoom intensity.
    get_axes: function that returns the data axes (not the colorbar).
    Call reset_home() every time the plot is rebuilt.
    """

    def __init__(self, canvas, get_axes, parent):
        super().__init__("View", parent)
        self.setStyleSheet("QGroupBox {font-weight: bold; font-size: 11pt}")
        self.canvas = canvas
        self.get_axes = get_axes
        self.toolbar = NavigationToolbar2QT(canvas, parent)
        self.toolbar.hide()
        self.mode = None                 # None, "pan", "zoom", "zoom_x", "zoom_y"
        self.span_selectors = []
        self.home_limits = {}            # full view per axes: {ax: (xlim, ylim)}
        canvas.mpl_connect("scroll_event", self._on_scroll)

        layout = QVBoxLayout(self)
        row1, row2 = QHBoxLayout(), QHBoxLayout()
        layout.addLayout(row1)
        layout.addLayout(row2)

        b_home = tool_button(tooltip="Reset view (full spectrum)", icon="home.png")
        b_back = tool_button(tooltip="Previous view", icon="back.png")
        b_forward = tool_button(tooltip="Next view", icon="forward.png")
        b_save = tool_button(tooltip="Save figure", icon="filesave.png")
        b_home.clicked.connect(self.view_reset)
        b_back.clicked.connect(self.toolbar.back)
        b_forward.clicked.connect(self.toolbar.forward)
        b_save.clicked.connect(self.view_save)

        self.mode_buttons = {
            "pan": tool_button(tooltip="Pan: drag to move", icon="move.png", checkable=True),
            "zoom": tool_button(tooltip="Zoom box: drag a rectangle", icon="zoom_to_rect.png",
                                checkable=True),
            "zoom_x": tool_button("↔", "Horizontal zoom: drag over a ppm region",
                                  checkable=True),
            "zoom_y": tool_button("↕", "Vertical zoom: drag over an intensity range",
                                  checkable=True),
        }
        for mode, button in self.mode_buttons.items():
            button.clicked.connect(lambda checked, m=mode: self.set_mode(m if checked else None))

        for button in (b_home, b_back, b_forward, self.mode_buttons["pan"],
                       self.mode_buttons["zoom"], b_save):
            row1.addWidget(button)

        row2.addWidget(self.mode_buttons["zoom_x"])
        row2.addWidget(self.mode_buttons["zoom_y"])
        for text, tip, axis, factor in [
                ("X+", "Zoom in (ppm)", "x", ZOOM_STEP),
                ("X−", "Zoom out (ppm)", "x", 1 / ZOOM_STEP),
                ("Y+", "Zoom in (intensity)", "y", ZOOM_STEP),
                ("Y−", "Zoom out (intensity)", "y", 1 / ZOOM_STEP)]:
            button = tool_button(text, tip)
            button.clicked.connect(lambda _, a=axis, f=factor: self.zoom_step(a, f))
            row2.addWidget(button)

    # ---- after each full redraw ----
    def reset_home(self, restore_xlim=None):
        """Store the current limits as the full view. restore_xlim keeps a previous ppm zoom."""
        self.home_limits = {ax: (tuple(sorted(ax.get_xlim())), tuple(sorted(ax.get_ylim())))
                            for ax in self.get_axes()}
        if restore_xlim is not None:
            for ax in self.get_axes():
                self._set_limits(ax, "x", *sorted(restore_xlim))
        self.toolbar.update()            # clear back/forward history
        self.toolbar.push_current()
        self._attach_span_selectors()
        self.canvas.draw_idle()

    # ---- modes ----
    def set_mode(self, mode):
        """Only one interaction mode at a time: None, pan, zoom, zoom_x, zoom_y."""
        current = self.toolbar.mode.name        # "NONE", "PAN" or "ZOOM"
        if current == "PAN" and mode != "pan":
            self.toolbar.pan()                  # pan()/zoom() toggle
        if current == "ZOOM" and mode != "zoom":
            self.toolbar.zoom()
        if mode == "pan" and current != "PAN":
            self.toolbar.pan()
        if mode == "zoom" and current != "ZOOM":
            self.toolbar.zoom()

        self.mode = mode
        for name, button in self.mode_buttons.items():
            button.blockSignals(True)
            button.setChecked(name == mode)
            button.blockSignals(False)
        self._attach_span_selectors()

    def _attach_span_selectors(self):
        for selector in self.span_selectors:
            selector.set_active(False)
            selector.disconnect_events()
        self.span_selectors = []

        if self.mode not in ("zoom_x", "zoom_y"):
            return
        direction = "horizontal" if self.mode == "zoom_x" else "vertical"
        for ax in self.get_axes():
            self.span_selectors.append(SpanSelector(
                ax, lambda vmin, vmax, ax=ax: self._on_span(ax, vmin, vmax), direction,
                useblit=True, props=dict(facecolor="tab:blue", alpha=0.2)))

    def _on_span(self, ax, vmin, vmax):
        if vmax - vmin <= 0:
            return
        self._set_limits(ax, "x" if self.mode == "zoom_x" else "y", vmin, vmax)
        self.toolbar.push_current()
        self.canvas.draw_idle()

    # ---- zoom ----
    def _set_limits(self, ax, axis, low, high):
        """Set limits inside the full view, keeping the axis direction (ppm is inverted)."""
        home = self.home_limits.get(ax)
        if home is not None:
            home_low, home_high = home[0] if axis == "x" else home[1]
            span = min(high - low, home_high - home_low)
            if low < home_low:
                low, high = home_low, home_low + span
            if high > home_high:
                low, high = home_high - span, home_high
        if axis == "x":
            ax.set_xlim((high, low) if ax.xaxis_inverted() else (low, high))
        else:
            ax.set_ylim((high, low) if ax.yaxis_inverted() else (low, high))

    def _zoom_axis(self, ax, axis, factor, center=None):
        """factor < 1 zooms in, > 1 zooms out. Y zoom keeps zero (or the bottom) fixed."""
        low, high = sorted(ax.get_xlim() if axis == "x" else ax.get_ylim())
        if axis == "y":
            center = 0.0 if low < 0 < high else low     # covariance can be negative
        elif center is None:
            center = (low + high) / 2
        self._set_limits(ax, axis, center - (center - low) * factor,
                         center + (high - center) * factor)

    def zoom_step(self, axis, factor):
        axes = self.get_axes()
        if not axes:
            return
        for ax in axes:
            self._zoom_axis(ax, axis, factor)
        self.toolbar.push_current()
        self.canvas.draw_idle()

    def _on_scroll(self, event):
        ax = event.inaxes
        if ax not in self.get_axes():
            return
        factor = WHEEL_STEP if event.button == "up" else 1 / WHEEL_STEP
        if event.key == "control":
            self._zoom_axis(ax, "y", factor)
        else:
            self._zoom_axis(ax, "x", factor, center=event.xdata)
        self.toolbar.push_current()
        self.canvas.draw_idle()

    def view_reset(self):
        for ax, (xlim, ylim) in self.home_limits.items():
            self._set_limits(ax, "x", *xlim)
            self._set_limits(ax, "y", *ylim)
        if self.home_limits:
            self.toolbar.push_current()
            self.canvas.draw_idle()

    def view_save(self):
        if not self.get_axes():
            QMessageBox.warning(self, "Warning", "Nothing to save yet")
            return
        self.toolbar.save_figure()


# -------- Save figure dialog (same as COCOA-POD) --------
class SaveFigureDialog(QDialog):
    """Options for Save fig.: what to save, width and resolution (dpi).
    The height follows the proportions on the screen: resize the window first to change them."""

    TARGETS = ["Plot", "Whole window"]

    def __init__(self, parent, size_of):
        super().__init__(parent)
        self.setWindowTitle("Save figure")
        self.size_of = size_of            # function: target name -> (width, height) on screen
        form = QFormLayout(self)

        self.target = QComboBox()
        self.target.addItems(self.TARGETS)
        form.addRow("Save:", self.target)

        self.width_cm = QDoubleSpinBox()
        self.width_cm.setRange(2, 100)
        self.width_cm.setDecimals(1)
        self.width_cm.setSingleStep(0.5)
        self.width_cm.setValue(17.0)
        self.width_cm.setSuffix(" cm")
        self.width_cm.setToolTip("17 cm = full page width (double column)\n8.5 cm = one column")
        form.addRow("Width:", self.width_cm)

        self.dpi = QComboBox()
        self.dpi.setEditable(True)
        self.dpi.addItems(["150", "300", "600", "1200"])
        self.dpi.setCurrentText("300")
        form.addRow("Resolution (dpi):", self.dpi)

        self.info = QLabel()
        self.info.setStyleSheet("color: gray;")
        form.addRow("", self.info)
        note = QLabel("Height keeps the proportions on the screen.\n"
                      "Format from the file name: .png, .tif, .jpg, .pdf or .svg (vector).")
        note.setStyleSheet("color: gray; font-size: 9pt;")
        form.addRow(note)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

        for signal in (self.target.currentIndexChanged, self.width_cm.valueChanged,
                       self.dpi.currentTextChanged):
            signal.connect(self.update_info)
        self.update_info()

    def get_dpi(self):
        try:
            return max(50, min(2400, int(float(self.dpi.currentText()))))
        except ValueError:
            return 300

    def update_info(self, *args):
        w, h = self.size_of(self.target.currentText())
        width_cm = self.width_cm.value()
        height_cm = width_cm * h / w if w else 0
        dpi = self.get_dpi()
        px_w, px_h = round(width_cm / 2.54 * dpi), round(height_cm / 2.54 * dpi)
        self.info.setText(f"{width_cm:.1f} x {height_cm:.1f} cm  ->  {px_w} x {px_h} pixels at {dpi} dpi")


# -------- Main Window --------
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("STOCSY 1D")
        self.resize(1024, 600)

        # ---- State (one place, so a new file or a new peak picking resets everything) ----
        self.f2 = self.data = None
        self.reset_analysis()

        # Central widget
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout()
        central.setLayout(main_layout)

        # -------- TITLE --------
        title = QLabel("Statistical Total Correlation Spectroscopy (STOCSY)")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size:18px; font-weight:bold;")
        main_layout.addWidget(title)

        # -------- PLOT AREA --------
        self.canvas = MplCanvas()
        main_layout.addWidget(self.canvas, stretch=1)

        # View panel (zoom / pan / save) replaces the matplotlib toolbar
        self.view = PlotViewPanel(
            self.canvas, lambda: [self.canvas.ax] if self.canvas.ax is not None else [], self)

        # -------- CONTROL AREA --------
        control_layout = QHBoxLayout()
        main_layout.addLayout(control_layout)

        # Frame 1
        frame1 = QFrame()
        frame1.setFrameShape(QFrame.Shape.Box)
        layout1 = QVBoxLayout()
        frame1.setLayout(layout1)

        row1 = QHBoxLayout()
        row2 = QHBoxLayout()

        layout1.addLayout(row1)
        layout1.addLayout(row2)

        # Frame 2
        frame2 = QFrame()
        frame2.setFrameShape(QFrame.Shape.Box)
        layout2 = QVBoxLayout()
        frame2.setLayout(layout2)

        row1_l2 = QHBoxLayout()
        row2_l2 = QHBoxLayout()

        layout2.addLayout(row1_l2)
        layout2.addLayout(row2_l2)

        # Frame 3
        frame3 = QFrame()
        frame3.setFrameShape(QFrame.Shape.Box)
        layout3 = QVBoxLayout()
        frame3.setLayout(layout3)

        row3_0 = QHBoxLayout()
        row3_1 = QHBoxLayout()
        row3_2 = QHBoxLayout()
        layout3.addLayout(row3_0)
        layout3.addLayout(row3_1)
        layout3.addLayout(row3_2)

        # Frame 4
        frame4 = QFrame()
        frame4.setFrameShape(QFrame.Shape.Box)
        layout4 = QVBoxLayout()
        frame4.setLayout(layout4)

        row4_1 = QHBoxLayout()
        row4_2 = QHBoxLayout()

        layout4.addLayout(row4_1)
        layout4.addLayout(row4_2)

        # Control layout
        control_layout.addWidget(frame1, 1)
        control_layout.addWidget(self.view, 0)
        control_layout.addWidget(frame2, 1)
        control_layout.addWidget(frame3, 1)
        control_layout.addWidget(frame4, 1)

        # -------- Buttons --------
        self.load_button = QPushButton("Load 1H")
        self.load_button.clicked.connect(self.load_spectra)
        row1.addWidget(self.load_button)

        self.sum_button = QPushButton("Sum 1H")
        self.sum_button.clicked.connect(self.sum_1H)
        row1.addWidget(self.sum_button)

        # Peak picking threshold: % of the maximum of the sum spectrum (1-100)
        row2.addWidget(QLabel("Select peaks (%)"))
        self.entry_noise = QLineEdit(str(DEFAULT_PEAK_THRESHOLD))
        self.entry_noise.setPlaceholderText("1-100")
        self.entry_noise.setMaximumWidth(60)
        self.entry_noise.setToolTip("Peaks higher than this % of the maximum of the sum spectrum (1-100).\n"
                                    f"Press Enter to pick the peaks. Empty = {DEFAULT_PEAK_THRESHOLD} %.")
        self.entry_noise.returnPressed.connect(self.peak_picking1H)
        row2.addWidget(self.entry_noise)

        self.stocsy_button = QPushButton("STOCSY")
        self.stocsy_button.setToolTip("Covariance and correlation of every picked peak with the spectrum.\n"
                                      "If the peaks were not picked yet, it picks them with the % in the box.")
        self.stocsy_button.clicked.connect(self.STOCSY_app)
        row2.addWidget(self.stocsy_button)

        # Peak picking of the STOCSY trace (as the 1D STOCSY of COCOA-POD)
        self.trace_cov = QLineEdit()
        self.trace_cov.setPlaceholderText("Cov. thr (%)")
        self.trace_cov.setMinimumWidth(70)
        self.trace_cov.setToolTip("Peak picking of the STOCSY trace: height above this % of the\n"
                                  f"trace maximum (0-100). Empty = {DEFAULT_TRACE_COV} %. Enter = peak picking.")
        self.trace_cov.returnPressed.connect(self.peak_picking_trace)
        row3_0.addWidget(self.trace_cov)
        self.trace_corr = QLineEdit()
        self.trace_corr.setPlaceholderText("Corr. thr (0-1)")
        self.trace_corr.setMinimumWidth(80)
        self.trace_corr.setToolTip("Peak picking of the STOCSY trace: correlation above this value.\n"
                                   f"Empty = {DEFAULT_TRACE_CORR}. Enter = peak picking.")
        self.trace_corr.returnPressed.connect(self.peak_picking_trace)
        row3_0.addWidget(self.trace_corr)
        self.trace_pick_button = QPushButton("Peak picking")
        self.trace_pick_button.setToolTip("Peaks of the STOCSY trace (green circles),\n"
                                          "to search them in a Public database")
        self.trace_pick_button.clicked.connect(self.peak_picking_trace)
        row3_0.addWidget(self.trace_pick_button)

        self.cosy = QPushButton("COSY")
        self.cosy.clicked.connect(self.cosy_nmr)
        row3_1.addWidget(self.cosy)

        self.database = QPushButton("NMRMultiDB")
        self.database.setToolTip("Open NMRMultiDB (Save data first, then load the trace there)")
        self.database.clicked.connect(self.database_nmr)
        row3_1.addWidget(self.database)

        self.db_c = QComboBox()
        self.db_c.setPlaceholderText("Public database")
        self.db_c.addItems(list(PUBLIC_DATABASES))
        self.db_c.setToolTip("Copies the picked STOCSY peaks (ppm, one per line) and\n"
                             "opens the peak search page: just paste them (Ctrl+V).")
        self.db_c.activated.connect(self.open_public_database)
        row3_2.addWidget(self.db_c)

        # -------- Checkboxes --------
        self.check_sum = QCheckBox("Sum 1H")
        self.check_sum.setChecked(True)
        self.check_sum.stateChanged.connect(self.toggle_line)
        row4_1.addWidget(self.check_sum)

        self.check_peaks = QCheckBox("Peaks")
        self.check_peaks.setChecked(True)
        self.check_peaks.stateChanged.connect(self.toggle_peaks)
        row4_1.addWidget(self.check_peaks)

        self.check_stocsy = QCheckBox("STOCSY")
        self.check_stocsy.setChecked(True)
        self.check_stocsy.stateChanged.connect(self.toggle_stocsy)
        row4_2.addWidget(self.check_stocsy)

        self.check_driver = QCheckBox("Driver")
        self.check_driver.setChecked(True)
        self.check_driver.stateChanged.connect(self.toggle_driver)
        row4_2.addWidget(self.check_driver)

        # --------- Combobox -----------
        self.combo = QComboBox()
        self.combo.addItem("Driver peak")  # Title item
        self.combo.currentIndexChanged.connect(self.driver_selected)
        row1_l2.addWidget(self.combo)

        self.save_button = QPushButton("Save data")
        self.save_button.clicked.connect(self.save_1H_STOCSY)
        row2_l2.addWidget(self.save_button)

        # Save figure
        self.save_figure_button = QPushButton("Save fig")
        self.save_figure_button.setToolTip("Save the plot or the whole window,\n"
                                           "choosing the width (cm) and the resolution (dpi)")
        self.save_figure_button.clicked.connect(self.save_figure)
        row2_l2.addWidget(self.save_figure_button)

        self.statusBar().showMessage("Load 1H  ->  Sum 1H  ->  Select peaks (%) + Enter  ->  STOCSY  ->  Driver peak")

    # ---------------- STATE ----------------
    def reset_analysis(self):
        """Forget the sum, the peaks and the STOCSY (new file loaded)."""
        self.sum_spectrum = None
        self.reset_peaks()

    def reset_peaks(self):
        """Forget the peaks and the STOCSY (new peak picking: the drivers change)."""
        self.index_peaks = None
        self.cov_matrix = self.corr_matrix = None
        self.corr_r = self.cov_r = self.driver_peak = None
        self.sum_line = self.lc = None
        self.stocsy_y = None
        self.reset_trace_peaks()
        self.peak_markers = []
        self.peaks_driver = []
        if hasattr(self, "combo"):
            self.combo.blockSignals(True)
            self.combo.clear()
            self.combo.addItem("Driver peak")
            self.combo.blockSignals(False)

    def new_axes(self, ylabel):
        """Clear the figure (colour bar included) and create a new plot."""
        self.view.set_mode(None)
        self.canvas.fig.clear()
        self.canvas.ax = self.canvas.fig.add_subplot(111)
        self.canvas.ax.invert_xaxis()
        self.canvas.ax.set_xlabel("Chemical shift (ppm)")
        self.canvas.ax.set_ylabel(ylabel)
        self.canvas.ax.set_yticks([])
        return self.canvas.ax

    def set_check(self, box, checked):
        """Change a check box from the code without calling its toggle function."""
        box.blockSignals(True)
        box.setChecked(checked)
        box.blockSignals(False)

    # ---------------- LOAD ----------------
    def load_spectra(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select 1H spectra",
            "",
            "CSV Files (*.csv)"
        )

        if not path:
            return

        try:
            df = pd.read_csv(path, delimiter="\t")
            # A tab at the end of each line creates an empty column: drop empty columns
            df = df.dropna(axis=1, how="all")
            f2 = df.iloc[:, 0].to_numpy(dtype=float)
            data = np.nan_to_num(df.iloc[:, 1:].to_numpy(dtype=float))
        except Exception as error:
            QMessageBox.critical(self, "Error", f"Could not read the file:\n{error}")
            return
        if data.shape[1] < 3:
            QMessageBox.warning(self, "Warning",
                                f"The file has {data.shape[1]} spectra: STOCSY needs at least 3")
            return

        # New data: forget the old sum, peaks and STOCSY
        self.f2, self.data = f2, data
        self.reset_analysis()

        ax = self.new_axes("Intensity")
        self.original_lines = ax.plot(self.f2, self.data)

        self.view.reset_home()
        self.canvas.draw()
        self.statusBar().showMessage(
            f"Loaded {data.shape[1]} spectra, {data.shape[0]} points  |  next: Sum 1H")

    # ---------------- SUM ----------------
    def sum_1H(self):

        if self.data is None:
            QMessageBox.warning(self, "Warning", "Load the 1H spectra first")
            return

        sum_spectrum = np.nansum(self.data, axis=1)

        max_val = np.max(np.abs(sum_spectrum))
        if max_val != 0:
            sum_spectrum = (sum_spectrum / max_val) * 100     # 0-100: thresholds are in %

        self.sum_spectrum = sum_spectrum
        self.reset_peaks()
        self.draw_sum_view()
        self.statusBar().showMessage("Sum done  |  next: Select peaks (%) + Enter, or press STOCSY")

    def draw_sum_view(self):
        """Sum spectrum (0-100 %) with the picked peaks."""
        ax = self.new_axes("Intensity (% of max)")
        self.sum_line, = ax.plot(self.f2, self.sum_spectrum, color="black", linewidth=2)
        self.sum_line.set_visible(self.check_sum.isChecked())

        self.peak_markers = []
        if self.index_peaks is not None and len(self.index_peaks):
            self.peak_markers = ax.plot(
                self.f2[self.index_peaks], self.sum_spectrum[self.index_peaks], "o",
                markersize=8, markerfacecolor="none", markeredgecolor="red", markeredgewidth=2)
            self.set_check(self.check_peaks, True)          # new peaks: show them

        ax.relim()
        ax.autoscale()
        ax.set_xlim(self.f2.max(), self.f2.min())          # ppm axis inverted
        self.view.reset_home()
        self.canvas.draw()

    # ---------------- PEAK PICKING ----------------
    def read_peak_threshold(self):
        """Value of 'Select peaks (%)': 1-100. Empty -> default (written in the box)."""
        text = self.entry_noise.text().strip().replace(",", ".")
        if not text:
            self.entry_noise.setText(str(DEFAULT_PEAK_THRESHOLD))
            return float(DEFAULT_PEAK_THRESHOLD)
        try:
            value = float(text)
        except ValueError:
            QMessageBox.critical(self, "Error", "Select peaks (%) must be a number between 1 and 100")
            return None
        if not 1 <= value <= 100:
            QMessageBox.warning(self, "Warning", "Select peaks (%) must be between 1 and 100")
            return None
        return value

    def peak_picking1H(self):

        if self.sum_spectrum is None:
            QMessageBox.warning(self, "Warning", "Run Sum 1H first")
            return False

        threshold = self.read_peak_threshold()
        if threshold is None:
            return False

        index_peaks, _ = find_peaks(self.sum_spectrum, height=threshold)
        self.reset_peaks()                   # new peaks: the old STOCSY is not valid anymore
        self.index_peaks = index_peaks
        self.peaks_shift = self.f2[index_peaks]
        self.peaks_intensities = self.sum_spectrum[index_peaks]

        self.draw_sum_view()
        if len(index_peaks) == 0:
            QMessageBox.information(self, "Peak picking",
                                    f"No peaks above {threshold:g} %: try a lower value")
            return False
        self.statusBar().showMessage(
            f"{len(index_peaks)} peaks above {threshold:g} % of the maximum  |  next: STOCSY")
        return True

    # ---------------- TOGGLE PEAKS ----------------
    def toggle_peaks(self):
        for marker in self.peak_markers:
            marker.set_visible(self.check_peaks.isChecked())
        self.canvas.draw()

    # ---------------- STOCSY ----------------
    def STOCSY_app(self):
        if self.sum_spectrum is None:
            QMessageBox.warning(self, "Warning", "Run Sum 1H first")
            return

        # Peaks not picked yet: pick them with the value in the box (or the default)
        if self.index_peaks is None or len(self.index_peaks) == 0:
            if not self.peak_picking1H():
                return

        # Fill the driver list (block signals: changing the combo would call driver_selected)
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem("Driver peak")
        self.combo.model().item(0).setEnabled(False)
        peaks_shift = self.f2[self.index_peaks]
        for idx, shift in zip(self.index_peaks, peaks_shift):
            self.combo.addItem(f"{shift:.4f} ppm", userData=int(idx))
        self.combo.setCurrentIndex(0)
        self.combo.blockSignals(False)

        # Calculate cov and corr
        cov_matrix, corr_matrix = cov_corr_matrix(self.data, self.index_peaks, self.f2)
        self.cov_matrix = cov_matrix
        self.corr_matrix = corr_matrix
        self.statusBar().showMessage(
            f"STOCSY computed for {len(self.index_peaks)} peaks  |  next: choose a Driver peak")

    def driver_selected(self):

        driver_index = self.combo.currentData()
        # Nothing to plot: title item selected, or STOCSY not calculated yet
        if driver_index is None or self.corr_matrix is None:
            return

        # Keep the current ppm zoom when changing the driver
        previous_xlim = self.canvas.ax.get_xlim()
        position = self.combo.currentIndex() - 1

        # Normalized sum spectrum (1 at the driver)
        intensity_position = self.sum_spectrum[driver_index]
        self.driver_peak = self.f2[driver_index]
        self.norm_sum_spectrum = self.sum_spectrum / intensity_position

        # Select cov and corr of this driver
        self.corr_r = np.asarray(self.corr_matrix[:, position]).ravel()
        self.cov_r = np.asarray(self.cov_matrix[:, position]).ravel()

        x = np.asarray(self.f2).ravel()
        c = self.corr_r
        y = self.cov_r / self.cov_r[driver_index]           # normalized cov (1 at the driver)
        self.stocsy_y = y
        self.reset_trace_peaks()                            # new driver: pick the trace again

        # Segments between points, coloured by correlation
        points = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        # Whole plot redrawn: nothing from the previous driver is left behind
        ax = self.new_axes("Intensity / Covariance")
        self.sum_line, = ax.plot(self.f2, self.norm_sum_spectrum, color="black", linewidth=2)

        self.lc = LineCollection(segments, cmap=plt.get_cmap(STOCSY_CMAP), norm=plt.Normalize(0, 1))
        self.lc.set_array(c)
        self.lc.set_linewidth(STOCSY_LINEWIDTH)
        ax.add_collection(self.lc)
        ax.set_xlim(x.max(), x.min())          # ppm axis inverted
        ax.set_ylim(y.min(), y.max() + 0.2)

        divider = make_axes_locatable(ax)      # colour bar without shrinking the plot
        cax = divider.append_axes("right", size="2%", pad=0.05)
        self.cbar = self.canvas.fig.colorbar(self.lc, cax=cax)
        self.cbar.set_label("Correlation coefficient")

        # Picked peaks on the normalized scale: hidden, tick 'Peaks' to see them
        self.peak_markers = ax.plot(
            self.f2[self.index_peaks], self.sum_spectrum[self.index_peaks] / intensity_position, "o",
            markersize=8, markerfacecolor="none", markeredgecolor="red", markeredgewidth=2)
        self.set_check(self.check_peaks, False)

        # Driver peak
        self.peaks_driver = ax.plot(self.driver_peak, 1, "o", markersize=8, markerfacecolor="none",
                                    markeredgecolor="blue", markeredgewidth=2)

        # Visibility = check boxes
        for box in (self.check_sum, self.check_stocsy, self.check_driver):
            self.set_check(box, True)
        for marker in self.peak_markers:
            marker.set_visible(False)

        self.view.reset_home(restore_xlim=previous_xlim)
        self.canvas.draw()
        self.statusBar().showMessage(f"STOCSY driver {self.driver_peak:.4f} ppm  |  Save data to use it in NMRMultiDB")

    # ---------------- PEAK PICKING OF THE STOCSY TRACE ----------------
    def reset_trace_peaks(self):
        self.peaks_trace = None
        self.trace_markers = []

    def read_value(self, box, default, low, high, name):
        """Number in a box: empty -> default (written in the box); outside [low, high] -> None."""
        text = box.text().strip().replace(",", ".")
        if not text:
            box.setText(f"{default:g}")
            return float(default)
        try:
            value = float(text)
        except ValueError:
            QMessageBox.critical(self, "Error", f"{name} must be a number")
            return None
        if not low <= value <= high:
            QMessageBox.warning(self, "Warning", f"{name} must be between {low:g} and {high:g}")
            return None
        return value

    def peak_picking_trace(self):
        """Peaks of the STOCSY trace: height above Cov. thr (% of the trace maximum) and
        correlation above Corr. thr. Green circles; the list goes to the public databases."""
        if self.stocsy_y is None:
            QMessageBox.warning(self, "Warning", "Choose a Driver peak first (STOCSY trace)")
            return
        cov_pct = self.read_value(self.trace_cov, DEFAULT_TRACE_COV, 0, 100, "Cov. thr (%)")
        r_min = self.read_value(self.trace_corr, DEFAULT_TRACE_CORR, 0, 1, "Corr. thr")
        if cov_pct is None or r_min is None:
            return

        y = self.stocsy_y
        idx, _ = find_peaks(y, height=np.nanmax(y) * cov_pct / 100)
        idx = idx[self.corr_r[idx] >= r_min]
        idx = idx[np.argsort(self.f2[idx])[::-1]]            # high to low ppm
        self.peaks_trace = self.f2[idx]

        for marker in self.trace_markers:
            marker.remove()
        self.trace_markers = self.canvas.ax.plot(
            self.f2[idx], y[idx], "o", markersize=9, markerfacecolor="none",
            markeredgecolor=TRACE_PEAK_COLOR, markeredgewidth=2)
        for marker in self.trace_markers:
            marker.set_visible(self.check_stocsy.isChecked())
        self.canvas.draw()

        self.statusBar().showMessage(
            f"STOCSY trace: {len(idx)} peaks (cov > {cov_pct:g} % of max, r > {r_min:g})"
            + ("  |  choose a Public database to search them" if len(idx) else ""))
        if len(idx) == 0:
            QMessageBox.information(self, "Peak picking", "No peaks found: try lower thresholds")

    def open_public_database(self):
        """Copy the picked peaks (ppm, 3 decimals, one per line) and open the search page."""
        name = self.db_c.currentText()
        if self.peaks_trace is None or len(self.peaks_trace) == 0:
            QMessageBox.information(self, "Public database", "Peak picking was not executed")
            return
        QApplication.clipboard().setText("\n".join(f"{p:.3f}" for p in self.peaks_trace))
        QDesktopServices.openUrl(QUrl(PUBLIC_DATABASES[name]))
        self.statusBar().showMessage(
            f"{len(self.peaks_trace)} peaks copied: paste them (Ctrl+V) in the {name} peak list")

    # ----------------OTHER APPS-----------------------
    def open_app(self, file_name, folders, label):
        """Open another app (.py) in its own window. It is looked for next to this file and
        in the sibling folders (e.g. Documents/GitHub/NMRMultiDB)."""
        here = os.path.dirname(os.path.abspath(__file__))
        candidates = [os.path.join(here, file_name)] + [
            os.path.join(os.path.dirname(here), folder, file_name) for folder in folders]
        for path in candidates:
            if os.path.isfile(path):
                subprocess.Popen([sys.executable, path], cwd=os.path.dirname(path))
                self.statusBar().showMessage(f"Opening {label} ...")
                return
        QMessageBox.warning(self, label, f"{file_name} was not found in:\n" + "\n".join(
            os.path.dirname(p) for p in candidates))

    # ----------------DATABASE FUNCTION-----------------------
    def database_nmr(self):
        self.open_app(*NMRMULTIDB_FILE, "NMRMultiDB")

    # ----------------COSY APP open --------------------
    def cosy_nmr(self):
        self.open_app(*COSY_FILE, "COSY")

    # ---------------- TOGGLE SUM ----------------
    def toggle_line(self):
        if self.sum_line is not None:
            self.sum_line.set_visible(self.check_sum.isChecked())
            self.canvas.draw()

    # ---------------- TOGGLE STOCSY ----------------
    def toggle_stocsy(self):
        if self.lc is not None:
            self.lc.set_visible(self.check_stocsy.isChecked())
            for marker in self.trace_markers:            # green circles go with the trace
                marker.set_visible(self.check_stocsy.isChecked())
            self.canvas.draw()

    #------------------TOGGLE DIVER-----------------
    def toggle_driver(self):
        for marker in self.peaks_driver:
            marker.set_visible(self.check_driver.isChecked())
        self.canvas.draw()

    #------------------------save----------------------
    def save_1H_STOCSY(self):
        if self.corr_r is None:
            QMessageBox.warning(self, "Warning", "Select a driver peak first")
            return

        # Get driver peak
        driver = f"{self.driver_peak:.4f}"  # Driver selected
        default_name = f"STOCSY_1H_Driver_{driver}_ppm.csv"

        # Select file to save
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save STOCSY data", default_name, "CSV files (*.csv);;All files (*)")
        # If the user does not select a file, return
        if not file_path:
            return

        # Creates a dataframe
        df = pd.DataFrame({
            "f2 (ppm)": self.f2,
            "Correlation": self.corr_r,
            "Covariance": self.cov_r
        })

        # Save to csv file
        df.to_csv(file_path, index=False)
        self.statusBar().showMessage(f"STOCSY saved: {file_path}")

    def save_figure(self):
        """Save fig: choose Plot or Whole window, the width (cm) and the dpi, then the file.
        The plot is drawn again by matplotlib at that size, so it is sharp at any dpi
        (.pdf and .svg are vector). The whole window is an image of the screen."""
        if self.canvas.ax is None:
            QMessageBox.warning(self, "Warning", "Nothing to save yet")
            return

        def size_of(target):
            if target == "Plot":
                return self.canvas.width(), self.canvas.height()
            return self.width(), self.height()

        dialog = SaveFigureDialog(self, size_of)
        if not dialog.exec():
            return
        target = dialog.target.currentText()
        width_cm, dpi = dialog.width_cm.value(), dialog.get_dpi()
        w, h = size_of(target)
        width_in = width_cm / 2.54
        height_in = width_in * h / w

        default = "STOCSY_figure.png"
        if self.driver_peak is not None:
            default = f"STOCSY_1H_Driver_{self.driver_peak:.4f}_ppm.png"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save figure", default,
            "PNG (*.png);;TIFF (*.tif *.tiff);;JPEG (*.jpg);;PDF, vector (*.pdf);;SVG, vector (*.svg)")
        if not path:
            return

        try:
            if target == "Plot":
                fig = self.canvas.fig
                old_size = fig.get_size_inches().copy()
                fig.set_size_inches(width_in, height_in, forward=False)
                try:
                    fig.savefig(path, dpi=dpi, facecolor="white")
                finally:
                    fig.set_size_inches(old_size, forward=False)
                    self.canvas.draw()
            else:
                self.save_window(path, width_in, height_in, dpi)
        except Exception as error:
            QMessageBox.critical(self, "Save figure", f"Could not save the figure:\n{error}")
            return
        self.statusBar().showMessage(
            f"Figure saved: {path}  |  {target}, {width_cm:.1f} x {height_in * 2.54:.1f} cm, {dpi} dpi")

    def save_window(self, path, width_in, height_in, dpi):
        """The whole window (buttons included) as an image, or as a PDF page."""
        region = self.rect()
        if path.lower().endswith(".pdf"):
            writer = QPdfWriter(path)
            writer.setResolution(dpi)
            writer.setPageSize(QPageSize(QSizeF(width_in * 25.4, height_in * 25.4),
                                         QPageSize.Unit.Millimeter))
            writer.setPageMargins(QMarginsF(0, 0, 0, 0))
            painter = QPainter(writer)
            scale = writer.width() / region.width()
        else:
            px_w, px_h = round(width_in * dpi), round(height_in * dpi)
            image = QImage(px_w, px_h, QImage.Format.Format_ARGB32)
            image.fill(self.palette().window().color())
            image.setDotsPerMeterX(round(dpi / 0.0254))     # the dpi is written in the file
            image.setDotsPerMeterY(round(dpi / 0.0254))
            painter = QPainter(image)
            scale = px_w / region.width()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        painter.scale(scale, scale)
        self.render(painter, QPoint(0, 0), QRegion(region))
        painter.end()
        if not path.lower().endswith(".pdf"):
            if path.lower().endswith((".jpg", ".jpeg")):
                image = image.convertToFormat(QImage.Format.Format_RGB32)
            if not image.save(path, quality=95):
                raise OSError("this image format could not be written (use .png, .tif or .jpg)")


# -------- Run App --------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())