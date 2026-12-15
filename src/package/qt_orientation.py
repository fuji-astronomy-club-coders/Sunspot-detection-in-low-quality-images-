"""手動で北方向と平行移動を調整する PyQt ダイアログ。

比較モードでは、観測所ごとの ``north_angle_deg`` / ``flip_x`` /
``offset_normalized`` を ``sources.yaml`` または ``comparison.yaml`` に
書いて向きと位置を指定します。このモジュールは、指定済みの値を実行時に
目視で微調整するための補助ダイアログを提供します。

ダイアログは基準観測所（既定は SDO）の共通座標ビューを赤で表示し、
編集中の観測所を緑で重ねます。向きと位置が一致しているほど黄白色に
重なります。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from src.package.qt_dialogs import ensure_qapplication
from src.package.solar_coordinates import Orientation, SolarGeometry, SolarTransform

LOGGER = logging.getLogger("sunspot.orientation_editor")

ANGLES_PER_SLIDER_STEP = 10
COMMON_VIEW_RADIUS_FRACTION = 0.44
MAX_OFFSET_VALUE = 1.0


@dataclass(frozen=True, slots=True)
class OrientationEntry:
    """手動調整の対象となる1観測所。"""

    source_id: str
    source_name: str
    image: np.ndarray
    geometry: SolarGeometry
    orientation: Orientation
    base_orientation: Orientation


@dataclass(frozen=True, slots=True)
class ReferenceOverlay:
    """重ね合わせの基準にする観測所（編集対象外）。"""

    source_id: str
    source_name: str
    image: np.ndarray
    geometry: SolarGeometry
    orientation: Orientation


def _normalize_display(image: np.ndarray) -> np.ndarray:
    """有限な輝度を 8 bit 表示用に正規化する。"""
    values = np.asarray(image, dtype=np.float32)
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return np.zeros(values.shape, dtype=np.uint8)
    low, high = np.percentile(finite_values, [1.0, 99.0])
    if high <= low:
        high = low + 1.0
    return np.clip((values - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)


def _common_view(
    image: np.ndarray,
    geometry: SolarGeometry,
    orientation: Orientation,
    output_size: int,
) -> np.ndarray:
    """画像を共通座標ビュー（+X 右・+Y 北・太陽半径を一定）へ変換する。"""
    display = _normalize_display(image)
    transform = SolarTransform(geometry, orientation)
    matrix = transform.common_view_matrix(output_size, COMMON_VIEW_RADIUS_FRACTION)
    return cv2.warpAffine(
        display,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _orientation_from_angle(
    angle_deg: float,
    flip_x: bool,
    offset: tuple[float, float] = (0.0, 0.0),
) -> Orientation:
    """0°=+X・反時計回りの角度から Orientation を作る。"""
    radians = math.radians(angle_deg % 360.0)
    x = math.cos(radians)
    y = math.sin(radians)
    if math.isclose(x, 0.0, abs_tol=1e-12):
        x = 0.0
    if math.isclose(y, 0.0, abs_tol=1e-12):
        y = 0.0
    return Orientation(north_vector=(x, y), flip_x=bool(flip_x), offset=offset)


def _overlay_rgb(reference: np.ndarray, target: np.ndarray) -> np.ndarray:
    """基準画像を赤、対象画像を緑にして1枚の RGB 画像へ重ねる。"""
    rgb = np.zeros((*reference.shape, 3), dtype=np.uint8)
    rgb[..., 0] = reference
    rgb[..., 1] = target
    return rgb


class _OverlayCanvas(QWidget):
    """重ね合わせ画像を表示し、ドラッグで平行移動量を通知するキャンバス。"""

    offsetDragged = pyqtSignal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._qimage: QImage | None = None
        self._last_position: QPointF | None = None
        self.setMinimumSize(360, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("ドラッグで選択中の観測所を平行移動します。")

    def _display_side(self) -> float:
        """Return the pixel length of the drawn square view."""
        return float(max(1, min(self.width(), self.height()) - 8))

    def set_rgb(self, rgb: np.ndarray) -> None:
        """RGB 配列を QImage に変換して再描画する。"""
        height, width = rgb.shape[:2]
        image = QImage(
            rgb.data,
            width,
            height,
            3 * width,
            QImage.Format.Format_RGB888,
        )
        self._qimage = image.copy()
        self.update()

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """背景と重ね合わせ画像を描画する。"""
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 24, 24))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        if self._qimage is not None:
            side = self._display_side()
            left = (self.width() - side) / 2.0
            top = (self.height() - side) / 2.0
            target = QRectF(left, top, side, side)
            painter.drawImage(target, self._qimage)
            pen = QPen(QColor(255, 220, 0), 1)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawRect(target)
        painter.end()

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        """Start a pan drag on the left button."""
        if event is not None and event.button() == Qt.MouseButton.LeftButton:
            self._last_position = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:
        """Convert screen movement into a normalized common-coordinate shift."""
        if event is None or self._last_position is None:
            return
        position = event.position()
        delta = position - self._last_position
        self._last_position = position
        scale = self._display_side() * COMMON_VIEW_RADIUS_FRACTION
        if scale > 0:
            # Screen +Y is down; common +Y is north (up).
            self.offsetDragged.emit(delta.x() / scale, -delta.y() / scale)

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:
        """Finish a pan drag."""
        if event is not None and event.button() == Qt.MouseButton.LeftButton:
            self._last_position = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)


class _OrientationDialog(QDialog):
    """回転・反転・平行移動で基準観測所に位置を合わせるダイアログ。"""

    def __init__(
        self,
        reference: ReferenceOverlay,
        entries: list[OrientationEntry],
        preview_size: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if not entries:
            raise ValueError("調整対象の観測所がありません。")
        if preview_size <= 0:
            raise ValueError("preview_size は正の整数にしてください。")

        self._entries = list(entries)
        self._reference = reference
        self._preview_size = int(preview_size)
        self._current: dict[str, Orientation] = {
            entry.source_id: entry.orientation for entry in entries
        }
        self._bases: dict[str, Orientation] = {
            entry.source_id: entry.base_orientation for entry in entries
        }
        self._images = {entry.source_id: entry.image for entry in entries}
        self._geometries = {entry.source_id: entry.geometry for entry in entries}
        self._names = {
            entry.source_id: f"{entry.source_id} / {entry.source_name}"
            for entry in entries
        }
        self._syncing = False
        self._index = 0
        self._reference_view = _common_view(
            reference.image,
            reference.geometry,
            reference.orientation,
            self._preview_size,
        )

        self.setWindowTitle("Orientation Editor - align with reference")
        self._build_ui()
        self._load_index(0)

    def _build_ui(self) -> None:
        """ウィジェットを配置する。"""
        layout = QVBoxLayout(self)

        self.selector = QComboBox(self)
        for entry in self._entries:
            self.selector.addItem(self._names[entry.source_id])
        self.selector.currentIndexChanged.connect(self._load_index)
        layout.addWidget(self.selector)

        reference_label = QLabel(
            f"Red = reference: {self._reference.source_id} / "
            f"{self._reference.source_name}    "
            "Green = selected observatory (yellow = aligned)",
            self,
        )
        reference_label.setWordWrap(True)
        layout.addWidget(reference_label)

        self.canvas = _OverlayCanvas(self)
        self.canvas.offsetDragged.connect(self._on_offset_dragged)
        layout.addWidget(self.canvas, 1)

        angle_row = QHBoxLayout()
        angle_row.addWidget(QLabel("north_angle_deg", self))
        self.angle_slider = QSlider(Qt.Orientation.Horizontal, self)
        # 360.0° is equivalent to 0.0°, so the slider tops out at 359.9° to
        # avoid two positions mapping to the same orientation.
        self.angle_slider.setRange(0, 360 * ANGLES_PER_SLIDER_STEP - 1)
        self.angle_slider.setSingleStep(ANGLES_PER_SLIDER_STEP)
        self.angle_slider.setPageStep(90 * ANGLES_PER_SLIDER_STEP)
        self.angle_slider.setTickInterval(90 * ANGLES_PER_SLIDER_STEP)
        self.angle_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.angle_slider.valueChanged.connect(self._on_slider_changed)
        angle_row.addWidget(self.angle_slider, 1)

        self.angle_spin = QDoubleSpinBox(self)
        self.angle_spin.setRange(0.0, 360.0)
        self.angle_spin.setDecimals(1)
        self.angle_spin.setSingleStep(0.1)
        self.angle_spin.setWrapping(True)
        self.angle_spin.setSuffix(" °")
        self.angle_spin.valueChanged.connect(self._on_spin_changed)
        angle_row.addWidget(self.angle_spin)
        layout.addLayout(angle_row)

        self.flip_check = QCheckBox("flip_x (mirror horizontally)", self)
        self.flip_check.toggled.connect(self._on_flip_changed)
        layout.addWidget(self.flip_check)

        offset_row = QHBoxLayout()
        offset_row.addWidget(QLabel("offset_normalized  X (+right)", self))
        self.offset_x_spin = QDoubleSpinBox(self)
        self.offset_x_spin.setRange(-MAX_OFFSET_VALUE, MAX_OFFSET_VALUE)
        self.offset_x_spin.setDecimals(3)
        self.offset_x_spin.setSingleStep(0.005)
        self.offset_x_spin.setToolTip(
            "太陽半径を1とした平行移動量。正で右方向です。"
        )
        self.offset_x_spin.valueChanged.connect(self._on_offset_changed)
        offset_row.addWidget(self.offset_x_spin)

        offset_row.addWidget(QLabel("Y (+north)", self))
        self.offset_y_spin = QDoubleSpinBox(self)
        self.offset_y_spin.setRange(-MAX_OFFSET_VALUE, MAX_OFFSET_VALUE)
        self.offset_y_spin.setDecimals(3)
        self.offset_y_spin.setSingleStep(0.005)
        self.offset_y_spin.setToolTip(
            "太陽半径を1とした平行移動量。正で北（上）方向です。"
        )
        self.offset_y_spin.valueChanged.connect(self._on_offset_changed)
        offset_row.addWidget(self.offset_y_spin)
        layout.addLayout(offset_row)

        hint_label = QLabel(
            "画像をドラッグしても平行移動できます（赤＝基準、緑＝選択中）。",
            self,
        )
        hint_label.setWordWrap(True)
        layout.addWidget(hint_label)

        self.status_label = QLabel("", self)
        layout.addWidget(self.status_label)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        reset_button = buttons.addButton(
            "Reset to YAML",
            QDialogButtonBox.ButtonRole.ResetRole,
        )
        if isinstance(reset_button, QPushButton):
            reset_button.clicked.connect(self._reset_current)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.resize(
            min(self._preview_size + 120, 1000),
            min(self._preview_size + 260, 1100),
        )

    def _current_source_id(self) -> str | None:
        """現在選択中の観測所IDを返す。"""
        if 0 <= self._index < len(self._entries):
            return self._entries[self._index].source_id
        return None

    def _load_index(self, index: int) -> None:
        """選択された観測所の現在値をウィジェットへ反映する。"""
        if not 0 <= index < len(self._entries):
            return
        self._index = index
        orientation = self._current[self._entries[index].source_id]
        angle = orientation.north_angle_deg
        self._syncing = True
        try:
            self.angle_spin.setValue(angle)
            self.angle_slider.setValue(
                int(round((angle % 360.0) * ANGLES_PER_SLIDER_STEP))
            )
            self.flip_check.setChecked(orientation.flip_x)
            self.offset_x_spin.setValue(orientation.offset_x)
            self.offset_y_spin.setValue(orientation.offset_y)
        finally:
            self._syncing = False
        self._refresh_image()

    def _on_slider_changed(self, value: int) -> None:
        """スライダー操作を角度・現在値へ反映する。"""
        if self._syncing:
            return
        source_id = self._current_source_id()
        if source_id is None:
            return
        angle = value / ANGLES_PER_SLIDER_STEP
        self._syncing = True
        try:
            self.angle_spin.setValue(angle)
        finally:
            self._syncing = False
        self._apply_orientation(
            _orientation_from_angle(
                angle,
                self.flip_check.isChecked(),
                self._current[source_id].offset,
            )
        )

    def _on_spin_changed(self, value: float) -> None:
        """数値入力操作をスライダー・現在値へ反映する。"""
        if self._syncing:
            return
        source_id = self._current_source_id()
        if source_id is None:
            return
        self._syncing = True
        try:
            self.angle_slider.setValue(
                int(round((float(value) % 360.0) * ANGLES_PER_SLIDER_STEP))
            )
        finally:
            self._syncing = False
        self._apply_orientation(
            _orientation_from_angle(
                float(value),
                self.flip_check.isChecked(),
                self._current[source_id].offset,
            )
        )

    def _on_flip_changed(self, checked: bool) -> None:
        """反転チェックを現在値へ反映する。"""
        if self._syncing:
            return
        source_id = self._current_source_id()
        if source_id is None:
            return
        current = self._current[source_id]
        self._apply_orientation(
            Orientation(
                north_vector=current.north_vector,
                flip_x=bool(checked),
                offset=current.offset,
            )
        )

    def _on_offset_changed(self, _value: float) -> None:
        """平行移動の数値入力を現在値へ反映する。"""
        if self._syncing:
            return
        source_id = self._current_source_id()
        if source_id is None:
            return
        current = self._current[source_id]
        offset = (
            float(self.offset_x_spin.value()),
            float(self.offset_y_spin.value()),
        )
        self._apply_orientation(
            Orientation(
                north_vector=current.north_vector,
                flip_x=current.flip_x,
                offset=offset,
            )
        )

    def _on_offset_dragged(self, delta_x: float, delta_y: float) -> None:
        """ドラッグ量を平行移動量へ加算して表示を更新する。"""
        source_id = self._current_source_id()
        if source_id is None:
            return
        current = self._current[source_id]
        offset_x = max(
            -MAX_OFFSET_VALUE,
            min(MAX_OFFSET_VALUE, current.offset_x + delta_x),
        )
        offset_y = max(
            -MAX_OFFSET_VALUE,
            min(MAX_OFFSET_VALUE, current.offset_y + delta_y),
        )
        self._syncing = True
        try:
            self.offset_x_spin.setValue(offset_x)
            self.offset_y_spin.setValue(offset_y)
        finally:
            self._syncing = False
        self._apply_orientation(
            Orientation(
                north_vector=current.north_vector,
                flip_x=current.flip_x,
                offset=(offset_x, offset_y),
            )
        )

    def _apply_orientation(self, orientation: Orientation) -> None:
        """現在選択中の観測所へ向きを適用して再描画する。"""
        source_id = self._current_source_id()
        if source_id is None:
            return
        self._current[source_id] = orientation
        self._refresh_image()

    def _refresh_image(self) -> None:
        """現在の向きで対象画像を共通ビューへ変換し、基準と重ねる。"""
        source_id = self._current_source_id()
        if source_id is None:
            return
        orientation = self._current[source_id]
        target = _common_view(
            self._images[source_id],
            self._geometries[source_id],
            orientation,
            self._preview_size,
        )
        self.canvas.set_rgb(_overlay_rgb(self._reference_view, target))
        self.status_label.setText(
            f"{self._names[source_id]}  |  "
            f"north_angle_deg={orientation.north_angle_deg:.1f}  |  "
            f"flip_x={orientation.flip_x}  |  "
            f"offset=({orientation.offset_x:+.3f}, {orientation.offset_y:+.3f})"
        )

    def _reset_current(self) -> None:
        """選択中の観測所を YAML の値へ戻す。"""
        source_id = self._current_source_id()
        if source_id is None:
            return
        self._current[source_id] = self._bases[source_id]
        self._load_index(self._index)

    def result_orientations(self) -> dict[str, Orientation]:
        """確定した観測所ごとの向きを返す。"""
        return dict(self._current)


def edit_orientations(
    reference: ReferenceOverlay,
    entries: list[OrientationEntry],
    preview_size: int = 720,
    parent: QWidget | None = None,
) -> dict[str, Orientation] | None:
    """向き調整ダイアログを表示し、確定した向きを返す。

    Parameters
    ----------
    reference : ReferenceOverlay
        重ね合わせの基準にする観測所。編集対象にはならない。
    entries : list[OrientationEntry]
        回転・反転を調整できる観測所。
    preview_size : int, optional
        プレビュー画像の一辺（画素）。
    parent : QWidget | None, optional
        親ウィジェット。

    Returns
    -------
    dict[str, Orientation] | None
        確定した場合は ``source_id`` ごとの向き。キャンセル時は ``None``。
    """
    if not entries:
        return {}
    ensure_qapplication()
    dialog = _OrientationDialog(reference, entries, preview_size, parent)
    LOGGER.info("向き調整ダイアログを表示します（対象 %d 観測所）。", len(entries))
    if dialog.exec() != QDialog.DialogCode.Accepted:
        LOGGER.info("向き調整ダイアログはキャンセルされました。")
        return None
    return dialog.result_orientations()
