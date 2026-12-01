"""
Controls bar: compact two-row layout with primary actions and context selectors.

Row 1 (primary):  [Record]  [Mic]  ─stretch─  [Capture]  [Settings]
Row 2 (context):  [Standard]  [Teleprompter]  ─stretch─  Context: [▼ mode]

Camera-overlay mode compresses both rows into a single icon toolbar.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpacerItem,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ghostmic.ui.styles import ACCENT_GREEN, ACCENT_RED, TEXT_SECONDARY


class _CameraActionButton(QPushButton):
    """Existing control button with a consistent vector icon in Camera Mode."""

    def __init__(self, kind: str, text: str, parent=None) -> None:
        super().__init__(text, parent)
        self._kind = kind
        self._camera_mode = False
        self.setMouseTracking(True)

    def set_camera_mode(self, active: bool) -> None:
        self._camera_mode = active
        self.update()

    def paintEvent(self, event) -> None:
        if not self._camera_mode:
            super().paintEvent(event)
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = self.rect().adjusted(2, 2, -2, -2)
        checked = self.isCheckable() and self.isChecked()
        if checked:
            fill = QColor(ACCENT_RED if self._kind == "record" else ACCENT_GREEN)
            fill.setAlpha(34)
            painter.setPen(QPen(Qt.PenStyle.NoPen))
            painter.setBrush(fill)
            painter.drawRoundedRect(bounds, 9, 9)
        elif self.underMouse():
            painter.setPen(QPen(Qt.PenStyle.NoPen))
            painter.setBrush(QColor(255, 255, 255, 18))
            painter.drawRoundedRect(bounds, 9, 9)
        if self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(125, 173, 220, 110), 1.2))
            painter.drawRoundedRect(bounds.adjusted(0, 0, -1, -1), 9, 9)

        color = QColor(
            "#657181" if not self.isEnabled() else
            ACCENT_RED if checked and self._kind == "record" else
            ACCENT_GREEN if checked and self._kind == "mic" else "#d7dee8"
        )
        painter.setPen(QPen(color, 1.8, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        cx, cy = self.width() / 2, self.height() / 2

        if self._kind == "mic":
            painter.drawRoundedRect(int(cx - 4), int(cy - 10), 8, 14, 4, 4)
            path = QPainterPath()
            path.moveTo(cx - 8, cy - 1)
            path.cubicTo(cx - 8, cy + 9, cx + 8, cy + 9, cx + 8, cy - 1)
            painter.drawPath(path)
            painter.drawLine(int(cx), int(cy + 8), int(cx), int(cy + 12))
            painter.drawLine(int(cx - 4), int(cy + 12), int(cx + 4), int(cy + 12))
            if not checked:
                painter.drawLine(int(cx - 10), int(cy - 10), int(cx + 10), int(cy + 10))
        elif self._kind == "record":
            painter.drawEllipse(int(cx - 8), int(cy - 8), 16, 16)
            if checked:
                painter.setPen(QPen(Qt.PenStyle.NoPen))
                painter.setBrush(color)
                painter.drawEllipse(int(cx - 4), int(cy - 4), 8, 8)
        elif self._kind == "capture":
            painter.drawRoundedRect(int(cx - 10), int(cy - 6), 20, 15, 3, 3)
            painter.drawRoundedRect(int(cx - 5), int(cy - 9), 9, 4, 1, 1)
            painter.drawEllipse(int(cx - 4), int(cy - 3), 8, 8)
            painter.drawEllipse(int(cx - 1), int(cy), 2, 2)
        else:
            painter.drawEllipse(int(cx - 3), int(cy - 3), 6, 6)
            painter.drawEllipse(int(cx - 7), int(cy - 7), 14, 14)
            for angle in range(0, 360, 45):
                painter.save()
                painter.translate(cx, cy)
                painter.rotate(angle)
                painter.drawLine(0, -8, 0, -10)
                painter.restore()

    def enterEvent(self, event) -> None:
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.update()
        super().leaveEvent(event)


class _CameraDragHandle(QWidget):
    """Small grab surface for manually aligning the compact window."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._fallback_offset = None
        self.setFixedSize(18, 34)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Drag to align below your camera")
        self.setAccessibleName("Move Camera Mode window")

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor("#64748b" if not self.underMouse() else "#a9c9e8")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        for x in (6, 11):
            for y in (10, 15, 20, 25):
                painter.drawEllipse(x, y, 2, 2)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            window = self.window()
            handle = window.windowHandle()
            self._fallback_offset = event.globalPosition().toPoint() - window.frameGeometry().topLeft()
            if handle is not None and handle.startSystemMove():
                self._fallback_offset = None
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._fallback_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.window().move(event.globalPosition().toPoint() - self._fallback_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._fallback_offset = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().mouseReleaseEvent(event)


class APIStatusIndicator(QWidget):
    """Small API connection status indicator with accessible text."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedSize(140, 20)
        self._connected = False
        self._backend = "Groq"
        self.setAccessibleName("API Status")
        self._update_accessible_description()

    def set_status(self, connected: bool, backend: str = "Groq") -> None:
        """Update the connection status."""
        self._connected = connected
        self._backend = backend
        self._update_accessible_description()
        self.update()

    def _update_accessible_description(self) -> None:
        if self._connected:
            self.setAccessibleDescription(f"Connected to {self._backend}")
        else:
            self.setAccessibleDescription("Offline, not connected")

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Dot color
        dot_color = ACCENT_GREEN if self._connected else "#666666"
        painter.fillRect(4, 6, 8, 8, QColor(dot_color))

        # Text (visible alongside dot)
        text = f"✓ {self._backend}" if self._connected else "○ Offline"
        text_color = ACCENT_GREEN if self._connected else TEXT_SECONDARY
        
        painter.setPen(QColor(text_color))
        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)
        painter.drawText(16, 15, text)


class WhisperStatusIndicator(QWidget):
    """Compact local Whisper model readiness indicator."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedSize(68, 20)
        self._ready = False
        self.setAccessibleName("Whisper model status")
        self.set_status(False)

    def set_status(self, ready: bool) -> None:
        self._ready = bool(ready)
        description = (
            "Whisper model loaded. Ready to use."
            if self._ready
            else "Whisper model is not ready."
        )
        self.setAccessibleDescription(description)
        self.setToolTip(description)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = ACCENT_GREEN if self._ready else ACCENT_RED
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        painter.drawEllipse(4, 6, 8, 8)
        painter.setPen(QColor(color))
        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)
        painter.drawText(17, 15, "Whisper")


class ControlsBar(QWidget):
    """Top bar with recording controls in a two-row compact layout.

    Row 1: Record | Mic | ─── | Capture | Settings
    Row 2: Standard | Teleprompter | ─── | Context: [mode ▼]

    Signals:
        record_toggled(bool): Emitted when recording is toggled.
        mode_changed(str): Emitted when the mode dropdown changes.
        settings_requested(): Emitted when the settings button is clicked.
        screenshot_requested(): Emitted when the screen analysis button is clicked.
    """

    record_toggled = pyqtSignal(bool)
    mic_toggled = pyqtSignal(bool)
    mode_changed = pyqtSignal(str)
    workspace_changed = pyqtSignal(str)
    settings_requested = pyqtSignal()
    screenshot_requested = pyqtSignal()

    MODES = ["Interview", "Meeting Notes", "Custom"]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._recording = False
        self._mic_enabled = False
        self._api_connected = False
        self._api_backend = "Groq"
        self._camera_overlay = False
        self._workspace = "standard"
        self._build_ui()

    def _build_ui(self) -> None:
        self.setObjectName("controls_bar")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            "QWidget#controls_bar {"
            " background-color: rgba(22, 27, 34, 0.55);"
            " border-bottom: 1px solid rgba(48, 54, 61, 0.7);"
            "}"
        )

        # Outer vertical layout holding two rows
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 8, 12, 8)
        outer.setSpacing(6)

        # ── Row 1: primary actions ────────────────────────────────────
        self._row1 = QWidget()
        self._row1.setObjectName("controls_row1")
        row1 = QHBoxLayout(self._row1)
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(6)

        # Record button
        self._record_btn = _CameraActionButton("record", "Record")
        self._record_btn.setObjectName("record_btn")
        self._record_btn.setFixedSize(86, 34)
        self._record_btn.setCheckable(True)
        self._record_btn.clicked.connect(self._on_record_clicked)
        row1.addWidget(self._record_btn)

        # Optional microphone capture toggle (speaker-only by default)
        self._mic_btn = _CameraActionButton("mic", "Mic Off")
        self._mic_btn.setObjectName("mic_btn")
        self._mic_btn.setFixedSize(76, 34)
        self._mic_btn.setCheckable(True)
        self._mic_btn.clicked.connect(self._on_mic_clicked)
        row1.addWidget(self._mic_btn)
        self._camera_drag_handle = _CameraDragHandle(self)
        self._camera_drag_handle.hide()
        row1.addWidget(self._camera_drag_handle)
        self._apply_mic_button_state()

        self._row1_spacer = QSpacerItem(
            0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
        )
        row1.addItem(self._row1_spacer)

        # Screen analysis button
        self._screenshot_btn = _CameraActionButton("capture", "Capture")
        self._screenshot_btn.setObjectName("screenshot_btn")
        self._screenshot_btn.setFixedSize(84, 34)
        self._screenshot_btn.clicked.connect(self._on_screenshot_clicked)
        row1.addWidget(self._screenshot_btn)

        # Settings button
        self._settings_btn = _CameraActionButton("settings", "Settings")
        self._settings_btn.setObjectName("settings_btn")
        self._settings_btn.setFixedSize(80, 34)
        self._settings_btn.clicked.connect(self._on_settings_clicked)
        row1.addWidget(self._settings_btn)

        outer.addWidget(self._row1)

        # ── Row 2: workspace and context selectors ────────────────────
        self._row2 = QWidget()
        self._row2.setObjectName("controls_row2")
        row2 = QHBoxLayout(self._row2)
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(6)

        seg_container = QWidget()
        seg_layout = QHBoxLayout(seg_container)
        seg_layout.setContentsMargins(0, 0, 0, 0)
        seg_layout.setSpacing(0)

        self._workspace_group = QButtonGroup(self)
        self._workspace_group.setExclusive(True)
        self._standard_workspace_btn = QPushButton("Standard")
        self._teleprompter_workspace_btn = QPushButton("Teleprompter")
        for button in (
            self._standard_workspace_btn,
            self._teleprompter_workspace_btn,
        ):
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFixedHeight(28)
            self._workspace_group.addButton(button)
            seg_layout.addWidget(button)
        self._standard_workspace_btn.setChecked(True)
        self._workspace_group.idClicked.connect(self._on_workspace_clicked)
        self._apply_workspace_style()
        row2.addWidget(seg_container)

        row2.addItem(QSpacerItem(
            0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
        ))

        self._whisper_status = WhisperStatusIndicator(self)
        row2.addWidget(self._whisper_status)

        # API status (hidden state sink)
        self._api_status = APIStatusIndicator(self)
        self._api_status.setVisible(False)

        context_label = QLabel("Context")
        context_label.setStyleSheet(
            f"color: {TEXT_SECONDARY}; font-size: 8pt; font-weight: 600;"
        )
        row2.addWidget(context_label)

        self._mode_combo = QComboBox(self)
        self._mode_combo.addItems(self.MODES)
        self._mode_combo.setFixedWidth(118)
        self._mode_combo.setFixedHeight(28)
        self._mode_combo.currentTextChanged.connect(self.mode_changed)
        row2.addWidget(self._mode_combo)

        outer.addWidget(self._row2)

        # Kept as hidden state sink so controller calls remain UI-only
        self._status_label = QLabel("Ready", self)
        self._status_label.setObjectName("status_label")
        self._status_label.setStyleSheet(
            f"color: {TEXT_SECONDARY}; font-size: 9pt;"
        )
        self._status_label.setVisible(False)

        # Legacy spacer reference used by set_camera_overlay
        self._controls_spacer = self._row1_spacer

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_recording(self) -> bool:
        """Return whether recording is currently active."""
        return self._recording

    @property
    def is_mic_enabled(self) -> bool:
        """Return whether microphone capture is enabled."""
        return self._mic_enabled

    def set_recording(self, recording: bool) -> None:
        """Sync button state with actual recording status."""
        self._recording = recording
        self._record_btn.setChecked(recording)
        self.set_status(
            "Recording…" if recording else "Ready",
            ACCENT_RED if recording else TEXT_SECONDARY,
        )
        self._record_btn.setAccessibleDescription(
            "Recording is active" if recording else "Recording is stopped"
        )
        if self._camera_overlay:
            self._record_btn.setToolTip("")
        if self._camera_overlay:
            self._record_btn.setStyleSheet("")
        elif recording:
            self._record_btn.setText("Stop")
            self._record_btn.setStyleSheet(
                f"background-color: #5f1118; border-radius: 6px; "
                f"color: white; font-size: 10pt; font-weight: 700; "
                f"border: 1px solid {ACCENT_RED};"
            )
        else:
            self._record_btn.setText("Record")
            self._record_btn.setStyleSheet("")
        self._record_btn.update()

    def set_mic_enabled(self, enabled: bool) -> None:
        """Sync microphone toggle state without re-emitting the signal."""
        self._mic_enabled = bool(enabled)
        prev = self._mic_btn.blockSignals(True)
        self._mic_btn.setChecked(self._mic_enabled)
        self._mic_btn.blockSignals(prev)
        if not self._camera_overlay:
            self._apply_mic_button_state()
        self._mic_btn.setAccessibleDescription(
            "Microphone is on" if self._mic_enabled else "Microphone is off"
        )
        if self._camera_overlay:
            self._mic_btn.setToolTip("")
        self._mic_btn.update()

    def set_status(self, text: str, color: str = TEXT_SECONDARY) -> None:
        """Update the status label."""
        self._status_label.setText(text)
        self._status_label.setStyleSheet(
            f"color: {color}; font-size: 9pt;"
        )

    def set_api_status(self, connected: bool, backend: str = "Groq") -> None:
        """Update the API connection status indicator."""
        self._api_connected = connected
        self._api_backend = (backend.strip() if isinstance(backend, str) else backend) or "Groq"
        self._api_status.set_status(connected, backend)

    def set_whisper_ready(self, ready: bool) -> None:
        """Update the local Whisper model readiness indicator."""
        self._whisper_status.set_status(ready)

    def set_screen_analysis_busy(self, busy: bool) -> None:
        """Disable the screenshot action while a request is in flight."""
        self._screenshot_btn.setEnabled(not busy)
        self._screenshot_btn.setText("Analyzing" if busy else "Capture")

    def set_camera_overlay(self, active: bool) -> None:
        """Use a compact icon toolbar while the camera overlay is active."""
        self._camera_overlay = active
        if active:
            # Collapse into a single-row icon toolbar
            self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            self.setStyleSheet(
                "QWidget#controls_bar { background-color: transparent; border: none; }"
            )
            self._row2.hide()
            row1_layout = self._row1.layout()
            row1_layout.setContentsMargins(4, 2, 4, 2)
            self._row1_spacer.changeSize(
                0, 0, QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
            )
            row1_layout.setSpacing(5)
            self.layout().setContentsMargins(4, 2, 4, 2)
            self.layout().setSpacing(0)
        else:
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self.setStyleSheet(
                "QWidget#controls_bar {"
                " background-color: rgba(22, 27, 34, 0.55);"
                " border-bottom: 1px solid rgba(48, 54, 61, 0.7);"
                "}"
            )
            self._row2.show()
            row1_layout = self._row1.layout()
            row1_layout.setContentsMargins(0, 0, 0, 0)
            self._row1_spacer.changeSize(
                0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
            )
            row1_layout.setSpacing(6)
            self.layout().setContentsMargins(12, 8, 12, 8)
            self.layout().setSpacing(6)

        row1_layout = self._row1.layout()
        self._record_btn.setVisible(True)
        self._mic_btn.setVisible(True)
        self._screenshot_btn.setVisible(True)
        self._settings_btn.setVisible(True)
        self._camera_drag_handle.setVisible(active)
        self._camera_drag_handle.setToolTip(
            "" if active else "Drag to align below your camera"
        )
        row1_layout.removeWidget(self._record_btn)
        row1_layout.removeWidget(self._mic_btn)
        row1_layout.removeWidget(self._camera_drag_handle)
        if active:
            row1_layout.insertWidget(0, self._camera_drag_handle)
            row1_layout.insertWidget(1, self._mic_btn)
            row1_layout.insertWidget(2, self._record_btn)
        else:
            row1_layout.insertWidget(0, self._record_btn)
            row1_layout.insertWidget(1, self._mic_btn)
        buttons = (
            (self._mic_btn, "Microphone"),
            (self._record_btn, "Record"),
            (self._screenshot_btn, "Capture"),
            (self._settings_btn, "Settings"),
        )
        if active:
            for button, name in buttons:
                button.setText("")
                button.setFixedSize(38, 38)
                button.set_camera_mode(True)
                button.setToolTip("")
                button.setAccessibleName(name)
                button.setAccessibleDescription(
                    "Microphone is on" if button is self._mic_btn and self._mic_enabled else
                    "Microphone is off" if button is self._mic_btn else
                    "Recording is active" if button is self._record_btn and self._recording else
                    "Recording is stopped" if button is self._record_btn else name
                )
                button.setStyleSheet(
                    "QPushButton { background: transparent; border: none; "
                    "border-radius: 9px; padding: 0px; color: transparent; }"
                )
        else:
            self._record_btn.setText("Stop" if self._recording else "Record")
            self._mic_btn.setText("Mic On" if self._mic_enabled else "Mic Off")
            self._screenshot_btn.setText("Capture")
            self._settings_btn.setText("Settings")
            for button, _ in buttons:
                button.set_camera_mode(False)
            self._record_btn.setFixedSize(86, 34)
            self._mic_btn.setFixedSize(76, 34)
            self._screenshot_btn.setFixedSize(84, 34)
            self._settings_btn.setFixedSize(80, 34)
            self._record_btn.setToolTip("")
            self._mic_btn.setToolTip("")
            self._screenshot_btn.setToolTip("")
            self._settings_btn.setToolTip("")
            self._record_btn.setAccessibleName("")
            self._mic_btn.setAccessibleName("")
            self._screenshot_btn.setAccessibleName("")
            self._settings_btn.setAccessibleName("")
            self._apply_mic_button_state()
            self.set_recording(self._recording)

    def current_mode(self) -> str:
        return self._mode_combo.currentText()

    def set_camera_mode(self, active: bool) -> None:
        """Backward-compatible alias for camera-overlay presentation."""
        self.set_camera_overlay(active)

    def current_workspace(self) -> str:
        """Return the active presentation workspace."""
        return self._workspace

    def set_workspace(self, workspace: str) -> None:
        """Synchronize the workspace selector without emitting a transition."""
        normalized = workspace.strip().lower()
        if normalized not in {"standard", "teleprompter"}:
            normalized = "standard"
        self._workspace = normalized
        button = (
            self._teleprompter_workspace_btn
            if normalized == "teleprompter"
            else self._standard_workspace_btn
        )
        previous = self._workspace_group.blockSignals(True)
        button.setChecked(True)
        self._workspace_group.blockSignals(previous)
        self._apply_workspace_style()

    def _on_workspace_clicked(self, button_id: int) -> None:
        button = self._workspace_group.button(button_id)
        if button is None:
            return
        workspace = (
            "teleprompter"
            if button is self._teleprompter_workspace_btn
            else "standard"
        )
        self._workspace = workspace
        self._apply_workspace_style()
        self.workspace_changed.emit(workspace)

    def _apply_workspace_style(self) -> None:
        common = (
            "QPushButton { background: rgba(139,148,158,0.10); color: #8b949e;"
            " border: 1px solid rgba(139,148,158,0.30); padding: 0 10px;"
            " font-size: 9pt; font-weight: 600; }"
            "QPushButton:hover { background: rgba(88,166,255,0.16); color: #e6edf3; }"
            "QPushButton:checked { background: rgba(88,166,255,0.28);"
            " color: #f0f6fc; border-color: #58a6ff; }"
        )
        self._standard_workspace_btn.setStyleSheet(
            common + "QPushButton { border-top-left-radius: 6px; border-bottom-left-radius: 6px; border-top-right-radius: 0px; border-bottom-right-radius: 0px; }"
        )
        self._teleprompter_workspace_btn.setStyleSheet(
            common + "QPushButton { border-top-right-radius: 6px; border-bottom-right-radius: 6px; border-top-left-radius: 0px; border-bottom-left-radius: 0px; border-left: none; }"
        )

    def _apply_mic_button_state(self) -> None:
        if self._mic_enabled:
            self._mic_btn.setText("Mic On")
            self._mic_btn.setStyleSheet(
                "QPushButton {"
                " background-color: rgba(63, 185, 80, 0.20);"
                " border: 1px solid rgba(63, 185, 80, 0.65);"
                " border-radius: 6px;"
                " color: #d2ffd9;"
                " font-size: 10pt;"
                " font-weight: 600;"
                "}"
                "QPushButton:hover { background-color: rgba(63, 185, 80, 0.30); }"
            )
            self._mic_btn.setAccessibleDescription("Microphone is on")
            if self._camera_overlay:
                self._mic_btn.setToolTip("Turn microphone off")
            return

        self._mic_btn.setText("Mic Off")
        self._mic_btn.setStyleSheet(
            "QPushButton {"
            " background-color: rgba(139, 148, 158, 0.16);"
            " border: 1px solid rgba(139, 148, 158, 0.45);"
            " border-radius: 6px;"
            " color: #c9d1d9;"
            " font-size: 10pt;"
            " font-weight: 600;"
            "}"
            "QPushButton:hover { background-color: rgba(139, 148, 158, 0.24); }"
        )
        self._mic_btn.setAccessibleDescription("Microphone is off")
        if self._camera_overlay:
            self._mic_btn.setToolTip("Turn microphone on")

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_record_clicked(self, checked: bool) -> None:
        self.set_recording(checked)
        self.record_toggled.emit(checked)

    def _on_mic_clicked(self, checked: bool) -> None:
        self._mic_enabled = bool(checked)
        self._apply_mic_button_state()
        self.mic_toggled.emit(self._mic_enabled)

    def _on_settings_clicked(self) -> None:
        self.settings_requested.emit()

    def _on_screenshot_clicked(self) -> None:
        self.screenshot_requested.emit()
