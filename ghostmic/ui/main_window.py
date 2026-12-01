"""
Main overlay window for GhostMic.

Features:
- Frameless, always-on-top, semi-transparent dark overlay
- Custom drag handle (title bar)
- Resizable from all edges/corners
- WDA_EXCLUDEFROMCAPTURE applied via stealth module
- Three panels: ControlsBar / TranscriptPanel / AIResponsePanel
- Compact / expanded mode toggle on double-click
- Ctrl+MouseWheel to adjust opacity
"""

from __future__ import annotations

import json
import sys
from typing import Optional

from PyQt6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QRect,
    QSize,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QFont,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QShortcut,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QPlainTextEdit,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ghostmic.ui.ai_response_panel import AIResponsePanel
from ghostmic.ui.controls_bar import ControlsBar
from ghostmic.ui.styles import MAIN_STYLE
from ghostmic.ui.transcript_panel import TranscriptPanel
from ghostmic.ui.presentation import Workspace, coerce_workspace
from ghostmic.utils.logger import get_logger
from ghostmic.utils.text_processing import ensure_question_format

# Browser Input panel (optional — app starts normally if unavailable)
try:
    from ghostmic.ui.browser_input_panel import BrowserInputPanel as _BrowserInputPanel
    _BROWSER_INPUT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _BrowserInputPanel = None  # type: ignore[assignment,misc]
    _BROWSER_INPUT_AVAILABLE = False

logger = get_logger(__name__)

RESIZE_MARGIN = 12  # pixels from edge that trigger resize
QWIDGETSIZE_MAX = 16_777_215  # Qt maximum widget dimension
QUESTION_EDITOR_MAX_HEIGHT = 120
QUESTION_EDITOR_MIN_HEIGHT = 48
QUESTION_PANE_MAX_HEIGHT = 180

FOLLOW_UP_BUTTON_STYLE = (
    "QPushButton {"
    " text-align: left;"
    " color: #e6f3ff;"
    " font-size: 10pt;"
    " font-weight: 700;"
    " background-color: rgba(56, 139, 253, 0.20);"
    " border: 1px solid rgba(88, 166, 255, 0.75);"
    " border-radius: 8px;"
    " padding: 6px 10px;"
    "}"
    "QPushButton:hover {"
    " background-color: rgba(56, 139, 253, 0.33);"
    " border-color: rgba(121, 192, 255, 0.95);"
    "}"
    "QPushButton:pressed {"
    " background-color: rgba(31, 111, 235, 0.45);"
    "}"
)

FOLLOW_UP_BUTTON_SENT_STYLE = (
    "QPushButton {"
    " text-align: left;"
    " color: #c7ffd3;"
    " font-size: 10pt;"
    " font-weight: 700;"
    " background-color: rgba(63, 185, 80, 0.26);"
    " border: 1px solid rgba(63, 185, 80, 0.90);"
    " border-radius: 8px;"
    " padding: 6px 10px;"
    "}"
)

QUEUED_SEND_BUTTON_STYLE = (
    "QPushButton {"
    " color: #d2ffd9;"
    " font-size: 9pt;"
    " font-weight: 700;"
    " background-color: rgba(63, 185, 80, 0.22);"
    " border: 1px solid rgba(63, 185, 80, 0.78);"
    " border-radius: 6px;"
    " padding: 4px 10px;"
    "}"
    "QPushButton:hover {"
    " background-color: rgba(63, 185, 80, 0.35);"
    " border-color: rgba(99, 230, 122, 0.95);"
    "}"
    "QPushButton:pressed {"
    " background-color: rgba(47, 162, 65, 0.48);"
    "}"
)

QUEUED_SEND_BUTTON_SENT_STYLE = (
    "QPushButton {"
    " color: #c7ffd3;"
    " font-size: 9pt;"
    " font-weight: 700;"
    " background-color: rgba(63, 185, 80, 0.30);"
    " border: 1px solid rgba(63, 185, 80, 0.90);"
    " border-radius: 6px;"
    " padding: 4px 10px;"
    "}"
)


class TitleBar(QWidget):
    """Custom title bar with drag handle, pin, minimise and close buttons."""

    close_requested = pyqtSignal()
    minimise_requested = pyqtSignal()
    dock_toggle_requested = pyqtSignal()
    pin_toggled = pyqtSignal(bool)
    double_clicked = pyqtSignal()
    browser_input_toggled = pyqtSignal(bool)  # True = expand

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(28)
        self._drag_pos: Optional[QPoint] = None
        self._pinned = True
        self._docked = False
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 0, 6, 0)
        layout.setSpacing(4)

        # Drag label (acts as handle)
        self._title = QLabel("👻 GhostMic")
        self._title.setStyleSheet(
            "color: #8b949e; font-size: 10pt; font-weight: bold;"
        )
        layout.addWidget(self._title)
        layout.addStretch()

        # Pin button
        self._pin_btn = QPushButton("📌")
        self._pin_btn.setFixedSize(22, 22)
        self._pin_btn.setCheckable(True)
        self._pin_btn.setChecked(True)
        self._pin_btn.clicked.connect(lambda c: self.pin_toggled.emit(c))
        self._pin_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; }"
            "QPushButton:checked { color: #58a6ff; }"
        )
        layout.addWidget(self._pin_btn)

        # Browser Input toggle button
        self._browser_input_btn = QPushButton("📡 Remote")
        self._browser_input_btn.setFixedSize(90, 26)
        self._browser_input_btn.setCheckable(True)
        self._browser_input_btn.setChecked(False)
        self._browser_input_btn.setObjectName("browser_input_toggle_btn")
        self._browser_input_btn.setStyleSheet(
            "QPushButton#browser_input_toggle_btn {"
            "  background-color: rgba(121,192,255,0.12);"
            "  border: 1px solid rgba(121,192,255,0.5);"
            "  border-radius: 6px;"
            "  color: #79c0ff;"
            "  font-size: 9.5pt;"
            "  font-weight: 600;"
            "  padding: 0px 8px;"
            "}"
            "QPushButton#browser_input_toggle_btn:checked {"
            "  background-color: rgba(121,192,255,0.28);"
            "  border-color: rgba(121,192,255,0.90);"
            "}"
            "QPushButton#browser_input_toggle_btn:hover {"
            "  background-color: rgba(121,192,255,0.22);"
            "}"
        )
        self._browser_input_btn.clicked.connect(
            lambda checked: self.browser_input_toggled.emit(checked)
        )
        layout.addWidget(self._browser_input_btn)

        # Dock toggle button
        self._dock_btn = QPushButton("⤓ Dock")
        self._dock_btn.setFixedSize(88, 26)
        self._dock_btn.setStyleSheet(
            "QPushButton {"
            "  background-color: rgba(88, 166, 255, 0.16);"
            "  border: 1px solid rgba(88, 166, 255, 0.6);"
            "  border-radius: 6px;"
            "  color: #dce7ff;"
            "  font-size: 10pt;"
            "  font-weight: 600;"
            "  padding: 0px 12px;"
            "}"
            "QPushButton:hover { background-color: rgba(88, 166, 255, 0.28); }"
        )
        self._dock_btn.clicked.connect(self.dock_toggle_requested)
        layout.addWidget(self._dock_btn)

        # Minimise
        min_btn = QPushButton("—")
        min_btn.setFixedSize(22, 22)
        min_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: #8b949e; }"
            "QPushButton:hover { color: white; }"
        )
        min_btn.clicked.connect(self.minimise_requested)
        layout.addWidget(min_btn)

        # Close
        close_btn = QPushButton("✕")
        close_btn.setFixedSize(22, 22)
        close_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: #8b949e; }"
            "QPushButton:hover { color: #f85149; }"
        )
        close_btn.clicked.connect(self.close_requested)
        layout.addWidget(close_btn)

    # Mouse events for dragging
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_pos and event.buttons() & Qt.MouseButton.LeftButton:
            delta = event.globalPosition().toPoint() - self._drag_pos
            window = self.window()
            window.move(window.pos() + delta)
            self._drag_pos = event.globalPosition().toPoint()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_pos = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.double_clicked.emit()
        super().mouseDoubleClickEvent(event)

    def set_docked(self, docked: bool) -> None:
        self._docked = docked
        self._dock_btn.setText("⤒ Undock" if docked else "⤓ Dock")

    def set_browser_input_badge(self, unread: int) -> None:
        """Update the remote button with an unread indicator."""
        if unread > 0:
            self._browser_input_btn.setText(f"📡 Remote 🔴{unread}")
        else:
            self._browser_input_btn.setText("📡 Remote")

    def set_browser_input_checked(self, checked: bool) -> None:
        self._browser_input_btn.setChecked(checked)


class DockIndicator(QPushButton):
    """Small dock pill that can be dragged to reposition the dock without
    changing the mouse pointer.
    """

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self._drag_origin: Optional[QPoint] = None
        self._window_start_pos: Optional[QPoint] = None
        self._dragging = False

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            # Only prepare drag state if dragging is enabled
            if getattr(self.window(), "_dock_draggable", True):
                self._drag_origin = event.globalPosition().toPoint()
                self._window_start_pos = self.window().pos()
                self._dragging = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        # Only move the window when the user actually drags a few pixels
        if self._drag_origin and getattr(self.window(), "_dock_draggable", True):
            pos = event.globalPosition().toPoint()
            delta = pos - self._drag_origin
            if not self._dragging and (abs(delta.x()) > 3 or abs(delta.y()) > 3):
                self._dragging = True

            if self._dragging and self._window_start_pos is not None:
                new_pos = self._window_start_pos + delta
                # Move the whole window to follow the pill drag
                self.window().move(new_pos)
                return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            # End drag and consume the release so it doesn't trigger a click
            self._dragging = False
            self._drag_origin = None
            self._window_start_pos = None
            event.accept()
            return
        self._drag_origin = None
        self._window_start_pos = None
        super().mouseReleaseEvent(event)


class MainWindow(QMainWindow):
    """Main GhostMic overlay window.

    Args:
        config: Full application config dict.
        config_path: Optional path to config.json for persistence.
        parent: Optional parent widget.
    """

    dictation_committed = pyqtSignal(str)
    dock_state_changed = pyqtSignal(bool)
    suggested_follow_up_selected = pyqtSignal(str)
    queued_question_send_requested = pyqtSignal(str)
    normalized_segment_send_requested = pyqtSignal(str)

    def __init__(self, config: dict, config_path: Optional[str] = None, parent=None) -> None:
        super().__init__(parent)
        self._config = config
        self._config_path = config_path
        self._compact_mode = False
        self._camera_overlay_active = False
        self._active_workspace = "standard"
        self._qa_revealed = False
        self._expanded_window_size = QSize(420, 650)
        self._collapsed_window_height = 108
        self._latest_question_text = ""
        self._latest_raw_question_text = ""
        self._latest_normalized_question_text = ""
        self._question_state = "empty"
        self._active_question_segment_id: int | None = None
        self._active_question_generation = 0
        self._question_history: list[str] = []
        self._question_text_locked = False
        self._question_follow_up_suggestions: list[str] = []
        self._follow_up_collapsed = True
        self._queued_questions_collapsed = True
        self._queued_normalized_questions: list[str] = []
        self._queued_question_segment_ids: list[str] = []
        self._queued_question_statuses: list[str] = []
        self._follow_up_buttons: list[QPushButton] = []
        self._follow_up_button_labels: list[QLabel] = []
        self._follow_up_header: QToolButton | None = None
        self._follow_up_container: QWidget | None = None
        self._follow_up_status_label: QLabel | None = None
        self._queued_questions_header: QToolButton | None = None
        self._question_title_label: QLabel | None = None
        self._question_status_label: QLabel | None = None
        self._question_history_header: QToolButton | None = None
        self._question_history_container: QWidget | None = None
        self._question_history_display: QPlainTextEdit | None = None
        self._queued_questions_container: QWidget | None = None
        self._queued_question_labels: list[QLabel] = []
        self._queued_question_send_buttons: list[QPushButton] = []
        self._move_origin: Optional[QPoint] = None
        self._move_window_origin: Optional[QPoint] = None
        self._move_started = False
        self._docked = bool(self._config.get("ui", {}).get("docked", False))
        self._dock_needs_apply = self._docked
        self._dock_transition_in_progress = False
        self._pre_dock_geometry: Optional[QRect] = self._load_pre_dock_geometry()
        self._resize_edge: Optional[str] = None
        self._resize_origin: Optional[QPoint] = None
        self._resize_geometry: Optional[QRect] = None
        self._resize_filter_targets: list[QWidget] = []
        self._dictation_idle_ms = int(
            self._config.get("dictation", {}).get("commit_idle_ms", 1200)
        )
        self._dictation_timer = QTimer(self)
        self._dictation_timer.setSingleShot(True)
        self._dictation_timer.timeout.connect(self._commit_dictation_text)
        self._settings_dialog = None

        # Browser Input state
        self._browser_panel: Optional["_BrowserInputPanel"] = None  # type: ignore[name-defined]
        self._browser_panel_visible = bool(
            self._config.get("ui", {}).get("browser_panel_visible", False)
        )
        self._browser_panel_width = int(
            self._config.get("ui", {}).get("browser_panel_width", 380)
        )
        self._pre_remote_width: Optional[int] = None
        self._h_splitter: Optional[QSplitter] = None  # horizontal content splitter

        self._setup_window()
        hotkey_quit = self._config.get("hotkeys", {}).get("quit_app", "ctrl+shift+q")
        self._quit_shortcut = QShortcut(QKeySequence(hotkey_quit), self)
        self._quit_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self._quit_shortcut.activated.connect(self._on_close)
        self._build_ui()
        if self._docked:
            self._title_bar.set_docked(True)
        self._apply_config()

        # Restore compact mode if previously saved
        if self._config.get("ui", {}).get("compact_mode", False):
            self.toggle_compact_mode()
        saved_workspace = self._config.get("ui", {}).get(
            "active_workspace", "standard"
        )
        if saved_workspace == "teleprompter":
            self.set_workspace("teleprompter")

    # ------------------------------------------------------------------
    # Window setup
    # ------------------------------------------------------------------

    def _setup_window(self) -> None:
        ui = self._config.get("ui", {})

        # Window flags: frameless, always-on-top, tool (hides from taskbar)
        flags = (
            Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowTitle("GhostMic")

        w = max(420, int(ui.get("window_width", 420) or 420))
        h = max(460, int(ui.get("window_height", 650) or 650))
        self._expanded_window_size = QSize(w, h)
        self.resize(w, h)

        # Position: bottom-right corner with 20px margin, clamped to a visible screen
        cfg_x = ui.get("window_x")
        cfg_y = ui.get("window_y")
        primary = QApplication.primaryScreen()
        if cfg_x is not None and cfg_y is not None:
            target_screen = QApplication.screenAt(QPoint(int(cfg_x) + w // 2, int(cfg_y) + h // 2)) or primary
            if target_screen is not None:
                geo = target_screen.availableGeometry()
                clamped_w = min(w, geo.width())
                clamped_h = min(h, geo.height())
                x = max(geo.x(), min(int(cfg_x), geo.x() + geo.width() - clamped_w))
                y = max(geo.y(), min(int(cfg_y), geo.y() + geo.height() - clamped_h))
                self.resize(clamped_w, clamped_h)
                self.move(x, y)
            else:
                self.move(int(cfg_x), int(cfg_y))
        elif primary is not None:
            geo = primary.availableGeometry()
            x = max(geo.x(), geo.x() + geo.width() - w - 20)
            y = max(geo.y(), geo.y() + geo.height() - h - 20)
            self.move(x, y)

        opacity = ui.get("opacity", 0.95)
        self.setWindowOpacity(opacity)

        # Mouse tracking for resize cursor
        self.setMouseTracking(True)

    # ------------------------------------------------------------------
    # Build UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        # Root container (clips the rounded-rect background)
        self._root = QWidget(self)
        self._root.setObjectName("root_widget")
        self._set_root_style(docked=False)
        self.setCentralWidget(self._root)

        root_layout = QVBoxLayout(self._root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Apply dark global styles
        self.setStyleSheet(MAIN_STYLE)

        # Docked state indicator pill (shown only when docked)
        self._dock_indicator = DockIndicator("👻")
        self._dock_indicator.setObjectName("dock_restore_btn")
        self._dock_indicator.setFixedSize(120, 20)
        self._dock_indicator.setStyleSheet(
            "QPushButton#dock_restore_btn {"
            "  background-color: rgba(88, 166, 255, 0.85);"
            "  color: #0d1117;"
            "  border: 1px solid rgba(13, 17, 23, 0.45);"
            "  border-radius: 10px;"
            "  font-size: 9pt;"
            "  font-weight: 600;"
            "  padding: 0px 8px;"
            "}"
            "QPushButton#dock_restore_btn:hover {"
            "  background-color: rgba(88, 166, 255, 0.96);"
            "}"
        )
        self._dock_indicator.clicked.connect(self.exit_dock_mode)
        self._dock_indicator.hide()
        root_layout.addWidget(
            self._dock_indicator,
            alignment=Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
        )

        # Title bar
        self._title_bar = TitleBar()
        self._title_bar.close_requested.connect(self._on_close)
        self._title_bar.minimise_requested.connect(self.showMinimized)
        self._title_bar.dock_toggle_requested.connect(self.toggle_dock_mode)
        self._title_bar.pin_toggled.connect(self._on_pin_toggled)
        self._title_bar.double_clicked.connect(self.toggle_compact_mode)
        self._title_bar.browser_input_toggled.connect(self.toggle_browser_input_panel)
        root_layout.addWidget(self._title_bar)

        # Separator
        self._title_separator = QFrame()
        self._title_separator.setFrameShape(QFrame.Shape.HLine)
        self._title_separator.setStyleSheet("color: #333366;")
        root_layout.addWidget(self._title_separator)

        # Controls bar
        self._controls = ControlsBar()
        self._controls.record_toggled.connect(self._on_record_toggled)
        self._controls.mode_changed.connect(self._on_mode_changed)
        self._controls.workspace_changed.connect(self.set_workspace)
        root_layout.addWidget(self._controls)

        # Hidden transcript store remains wired for app logic; the visible Q&A
        # view mirrors its latest speaker question.
        self.transcript_panel = TranscriptPanel(self._root)
        self.transcript_panel.active_question_changed.connect(
            self._on_transcript_question_changed
        )
        self.transcript_panel.hide()

        self._qa_container = QWidget()
        self._qa_container.setObjectName("qa_container")
        self._qa_container.setStyleSheet(
            "QWidget#qa_container { background-color: transparent; border: none; }"
        )
        qa_layout = QVBoxLayout(self._qa_container)
        qa_layout.setContentsMargins(10, 0, 10, 10)
        qa_layout.setSpacing(0)

        # Content splitter (question above, AI answer below)
        self._splitter = QSplitter(Qt.Orientation.Vertical)
        self._splitter.setHandleWidth(4)
        self._splitter.setStyleSheet(
            "QSplitter::handle { background: rgba(139, 148, 158, 0.22); }"
        )
        self._splitter.setChildrenCollapsible(False)
        qa_layout.addWidget(self._splitter, stretch=1)

        self._question_card = QFrame()
        self._question_card.setObjectName("question_card")
        self._question_card.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._question_card.setMinimumWidth(0)
        self._question_card.setStyleSheet(
            "QFrame#question_card {"
            " background-color: rgba(33, 38, 45, 0.92);"
            " border: 1px solid rgba(139, 148, 158, 0.32);"
            " border-radius: 8px;"
            "}"
        )
        question_layout = QVBoxLayout(self._question_card)
        question_layout.setContentsMargins(12, 10, 12, 10)
        question_layout.setSpacing(6)

        question_header = QWidget()
        question_header_layout = QHBoxLayout(question_header)
        question_header_layout.setContentsMargins(0, 0, 0, 0)
        question_header_layout.setSpacing(8)
        question_title = QLabel("Recognized Question")
        question_title.setStyleSheet("color: #e6edf3; font-size: 10pt; font-weight: 700;")
        self._question_title_label = question_title
        question_header_layout.addWidget(question_title)
        question_status = QLabel("Normalizing…")
        question_status.setStyleSheet(
            "color: #d29922; background: rgba(210,153,34,0.12); "
            "border-radius: 8px; padding: 2px 7px; font-size: 8pt; font-weight: 700;"
        )
        self._question_status_label = question_status
        question_header_layout.addWidget(question_status)
        question_header_layout.addStretch(1)
        question_layout.addWidget(question_header)

        self._question_text = QPlainTextEdit()
        self._question_text.setObjectName("question_text")
        self._question_text.setFrameShape(QFrame.Shape.NoFrame)
        self._question_text.setReadOnly(True)
        self._question_text.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self._question_text.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._question_text.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
        )
        self._question_text.setMinimumWidth(0)
        # Keep the active question readable when the splitter also shows
        # history, queued questions, and follow-up section headers.
        self._question_text.setMinimumHeight(QUESTION_EDITOR_MIN_HEIGHT)
        self._question_text.setMaximumHeight(QUESTION_EDITOR_MAX_HEIGHT)
        self._question_text.setLineWrapMode(
            QPlainTextEdit.LineWrapMode.WidgetWidth
        )
        self._question_text.setStyleSheet(
            "QPlainTextEdit#question_text {"
            " background: transparent;"
            " color: #e6edf3;"
            " font-size: 12pt;"
            " padding: 0px;"
            "}"
        )
        question_layout.addWidget(self._question_text, 1)

        history_header = QToolButton()
        history_header.setText("Previous Questions (0)")
        history_header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        history_header.setArrowType(Qt.ArrowType.RightArrow)
        history_header.setAutoRaise(True)
        history_header.setCursor(Qt.CursorShape.PointingHandCursor)
        history_header.clicked.connect(self._toggle_question_history)
        history_header.setStyleSheet(
            "QToolButton { color: #8b949e; font-size: 8.5pt; padding: 0; border: none; text-align: left; }"
            "QToolButton:hover { color: #c9d1d9; } QToolButton:focus { border: 1px solid #58a6ff; }"
        )
        history_header.hide()
        self._question_history_header = history_header
        question_layout.addWidget(history_header)
        history_container = QWidget()
        history_layout = QVBoxLayout(history_container)
        history_layout.setContentsMargins(8, 2, 0, 2)
        history_layout.setSpacing(0)
        history_display = QPlainTextEdit()
        history_display.setReadOnly(True)
        history_display.setMaximumHeight(75)
        history_display.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        history_display.setStyleSheet(
            "QPlainTextEdit { background: transparent; border: none; color: #8b949e; font-size: 9pt; }"
        )
        self._question_history_display = history_display
        history_layout.addWidget(history_display)
        history_container.hide()
        self._question_history_container = history_container
        question_layout.addWidget(history_container)

        follow_up_header = QToolButton()
        follow_up_header.setText("Follow-up Questions (0)")
        follow_up_header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        follow_up_header.setArrowType(Qt.ArrowType.DownArrow)
        follow_up_header.setCursor(Qt.CursorShape.PointingHandCursor)
        follow_up_header.setAutoRaise(True)
        follow_up_header.clicked.connect(self._toggle_follow_up_visibility)
        follow_up_header.setStyleSheet(
            "QToolButton {"
            " color: #79c0ff; font-size: 9.5pt; font-weight: 800;"
            " padding: 0px; border: none; text-align: left;"
            "}"
            "QToolButton:hover { color: #a5d6ff; }"
            "QToolButton:focus { border: 1px solid #58a6ff; border-radius: 3px; }"
        )
        follow_up_header.hide()
        self._follow_up_header = follow_up_header
        question_layout.addWidget(follow_up_header)

        follow_up_container = QWidget()
        follow_up_container.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        follow_up_container.setMinimumHeight(0)
        follow_up_container.setMaximumHeight(150)
        follow_up_layout = QVBoxLayout(follow_up_container)
        follow_up_layout.setContentsMargins(0, 0, 0, 0)
        follow_up_layout.setSpacing(3)

        for index in range(3):
            button = QPushButton("")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFlat(False)
            button.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
            )
            button.setMinimumWidth(0)
            button.setMinimumHeight(30)
            button.setStyleSheet(FOLLOW_UP_BUTTON_STYLE)
            button_layout = QHBoxLayout(button)
            button_layout.setContentsMargins(10, 5, 10, 5)
            button_label = QLabel("")
            button_label.setWordWrap(True)
            button_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            button_label.setStyleSheet(
                "color: #e6f3ff; font-size: 10pt; font-weight: 600; background: transparent;"
            )
            button_layout.addWidget(button_label)
            button.setProperty("suggestionText", "")
            self._follow_up_button_labels.append(button_label)
            button.clicked.connect(
                lambda _checked=False, idx=index: self._on_follow_up_clicked(idx)
            )
            button.hide()
            self._follow_up_buttons.append(button)
            follow_up_layout.addWidget(button)

        follow_up_container.hide()
        self._follow_up_container = follow_up_container
        question_layout.addWidget(follow_up_container)

        follow_up_status = QLabel("")
        follow_up_status.setStyleSheet(
            "color: #3fb950; font-size: 9pt; font-weight: 700;"
        )
        follow_up_status.hide()
        self._follow_up_status_label = follow_up_status
        question_layout.addWidget(follow_up_status)

        queued_header = QToolButton()
        queued_header.setText("Other Detected Questions (0)")
        queued_header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        queued_header.setArrowType(Qt.ArrowType.RightArrow)
        queued_header.setAutoRaise(True)
        queued_header.setCursor(Qt.CursorShape.PointingHandCursor)
        queued_header.clicked.connect(self._toggle_queued_questions_visibility)
        queued_header.setStyleSheet(
            "QToolButton { color: #8b949e; font-size: 8.5pt; font-weight: 600; padding: 0; border: none; text-align: left; }"
            "QToolButton:hover { color: #c9d1d9; } QToolButton:focus { border: 1px solid #58a6ff; border-radius: 3px; }"
        )
        queued_header.hide()
        self._queued_questions_header = queued_header
        question_layout.addWidget(queued_header)

        queued_container = QWidget()
        queued_layout = QVBoxLayout(queued_container)
        queued_layout.setContentsMargins(0, 0, 0, 0)
        queued_layout.setSpacing(6)

        for index in range(6):
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(8)

            question_label = QLabel("")
            question_label.setWordWrap(True)
            question_label.setStyleSheet(
                "color: #e6edf3; font-size: 9.5pt; font-weight: 600;"
            )
            row_layout.addWidget(question_label, 1)

            send_btn = QPushButton("Send to AI")
            send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            send_btn.setMinimumHeight(28)
            send_btn.setStyleSheet(QUEUED_SEND_BUTTON_STYLE)
            send_btn.clicked.connect(
                lambda _checked=False, idx=index: self._on_queued_question_send_clicked(idx)
            )
            row_layout.addWidget(send_btn)

            row.hide()
            queued_layout.addWidget(row)
            self._queued_question_labels.append(question_label)
            self._queued_question_send_buttons.append(send_btn)
            self._queued_question_segment_ids.append("")
            self._queued_question_statuses.append("pending")

        queued_container.hide()
        self._queued_questions_container = queued_container
        question_layout.addWidget(queued_container)

        self._question_card.hide()
        self._splitter.addWidget(self._question_card)

        self.ai_panel = AIResponsePanel()
        self.ai_panel.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.ai_panel.activity_started.connect(self._reveal_question_answer_area)
        self.ai_panel.camera_mode_requested.connect(self.set_camera_mode)
        self._splitter.addWidget(self.ai_panel)

        # ── Horizontal content splitter (left = QA area, right = Browser Input) ──
        # We wrap the existing _qa_container in a horizontal splitter so the
        # Browser Input panel can appear to its right without altering the
        # vertical splitter that owns question/AI panels.
        self._h_splitter = QSplitter(Qt.Orientation.Horizontal)
        self._h_splitter.setHandleWidth(4)
        self._h_splitter.setStyleSheet(
            "QSplitter::handle { background: rgba(139, 148, 158, 0.18); }"
        )
        self._h_splitter.setChildrenCollapsible(False)

        # Left pane: original QA content
        self._h_splitter.addWidget(self._qa_container)

        # Right pane: Browser Input panel (created if module is available)
        if _BROWSER_INPUT_AVAILABLE and _BrowserInputPanel is not None:
            self._browser_panel = _BrowserInputPanel(self._config, parent=self)
            self._browser_panel.setMinimumWidth(300)
            self._browser_panel.setMaximumWidth(700)
            self._h_splitter.addWidget(self._browser_panel)
            self._browser_panel.setVisible(False)
            self._browser_panel.collapse_requested.connect(
                lambda: self.toggle_browser_input_panel(False)
            )
        else:
            self._browser_panel = None

        root_layout.addWidget(self._h_splitter, stretch=1)
        self._qa_container.setMaximumHeight(0)
        self._qa_container.hide()

        self._install_resize_event_filters()

        # Hidden dictation target used for Windows native Win+H text input.
        self._dictation_input = QLineEdit()
        self._dictation_input.setFixedSize(1, 1)
        self._dictation_input.setStyleSheet(
            "QLineEdit { border: none; background: transparent; color: transparent; }"
        )
        self._dictation_input.setPlaceholderText("")
        self._dictation_input.textChanged.connect(self._on_dictation_text_changed)
        self._dictation_input.returnPressed.connect(self._commit_dictation_text)
        root_layout.addWidget(self._dictation_input)

        # 20/80 split so the AI response area gets the larger share.
        total_h = self._expanded_window_size.height() - 80
        self._splitter.setStretchFactor(0, 1)
        self._splitter.setStretchFactor(1, 4)
        self._splitter.setSizes([int(total_h * 0.20), int(total_h * 0.80)])
        self._apply_startup_collapsed_layout()

    def _set_root_style(self, docked: bool) -> None:
        if docked:
            self._root.setStyleSheet(
                "#root_widget {"
                "  background-color: transparent;"
                "  border: none;"
                "  border-radius: 10px;"
                "}"
            )
            return

        self._root.setStyleSheet(
            "#root_widget {"
            "  background-color: rgba(17, 19, 24, 242);"
            "  border: 1px solid #30363d;"
            "  border-radius: 8px;"
            "}"
        )

    def _apply_splitter_proportions(self) -> None:
        """Keep the question/AI split close to the intended 20/80 ratio."""
        if (
            self._docked
            or self._compact_mode
            or not self._qa_revealed
            or not self._splitter.isVisible()
        ):
            return

        available_height = self._splitter.height()
        if available_height <= 0:
            return

        if not self._question_card.isVisible():
            self._splitter.setSizes([0, available_height])
            return

        question_height = self._target_question_height(available_height)
        ai_height = max(160, available_height - question_height)
        self._splitter.setSizes([question_height, ai_height])

    def _target_question_height(self, available_height: int) -> int:
        """Return a content-aware question-pane height that preserves answer space."""
        doc_height = int(self._question_text.document().size().height() or 0)
        follow_up_height = 30 if self._question_follow_up_suggestions else 0
        if self._question_follow_up_suggestions and not self._follow_up_collapsed:
            follow_up_height += sum(
                max(30, label.sizeHint().height())
                for label in self._follow_up_button_labels[:len(self._question_follow_up_suggestions)]
            )
        history_height = 26 if self._question_history else 0
        if self._question_history and self._question_history_container and self._question_history_container.isVisible():
            history_height += min(75, max(24, len(self._question_history) * 24))
        queue_height = 30 if self._queued_normalized_questions else 0
        if self._queued_normalized_questions and not self._queued_questions_collapsed:
            queue_height += len(self._queued_normalized_questions) * 44
        editor_height = max(doc_height, QUESTION_EDITOR_MIN_HEIGHT)
        natural_height = editor_height + 68 + follow_up_height + history_height + queue_height

        # Keep the AI panel dominant when speaker question is visible.
        ai_min_height = min(
            max(180, int(available_height * 0.70)),
            max(100, available_height - 40),
        )
        question_max = max(40, available_height - ai_min_height)
        question_max = min(question_max, QUESTION_PANE_MAX_HEIGHT)
        question_min = min(120, max(60, int(available_height * 0.12)))
        if question_min > question_max:
            question_min = max(40, question_max)

        return max(question_min, min(question_max, natural_height))

    def _toggle_follow_up_visibility(self) -> None:
        if not self._question_follow_up_suggestions:
            return
        self._follow_up_collapsed = not self._follow_up_collapsed
        self._update_follow_up_visibility()
        if self._qa_revealed:
            QTimer.singleShot(0, self._apply_splitter_proportions)

    def _toggle_question_history(self) -> None:
        if not self._question_history:
            return
        visible = not bool(self._question_history_container and self._question_history_container.isVisible())
        if self._question_history_header is not None:
            self._question_history_header.setArrowType(
                Qt.ArrowType.DownArrow if visible else Qt.ArrowType.RightArrow
            )
        if self._question_history_container is not None:
            self._question_history_container.setVisible(visible)
        if self._qa_revealed:
            QTimer.singleShot(0, self._apply_splitter_proportions)

    def _toggle_queued_questions_visibility(self) -> None:
        if not self._queued_normalized_questions:
            return
        self._queued_questions_collapsed = not self._queued_questions_collapsed
        if self._queued_questions_header is not None:
            self._queued_questions_header.setArrowType(
                Qt.ArrowType.RightArrow
                if self._queued_questions_collapsed else Qt.ArrowType.DownArrow
            )
        self._update_queued_questions_visibility()
        if self._qa_revealed:
            QTimer.singleShot(0, self._apply_splitter_proportions)

    @property
    def active_workspace(self) -> str:
        """Return the current presentation workspace."""
        return self._active_workspace

    def set_workspace(self, workspace: Workspace | str) -> None:
        """Switch presentation without changing session, recording, or content."""
        try:
            normalized = coerce_workspace(workspace)
        except ValueError:
            logger.warning("Ignoring invalid workspace: %r", workspace)
            return
        workspace_value = normalized.value
        self._active_workspace = workspace_value
        self._config.setdefault("ui", {})["active_workspace"] = workspace_value
        self._controls.set_workspace(workspace_value)
        self.ai_panel.set_workspace(normalized)
        # Selecting Teleprompter does not inherently force camera overlay on.
        # However, exiting to Standard workspace clears camera overlay if active.
        if normalized is not Workspace.TELEPROMPTER and self._camera_overlay_active:
            self._set_camera_overlay(False)

    def _apply_startup_collapsed_layout(self) -> None:
        """Start as a toolbar-only rectangle."""
        if self._docked:
            return

        self._qa_revealed = False
        self._qa_container.setMaximumHeight(0)
        self._qa_container.hide()
        self._question_card.setVisible(False)
        self._title_bar.show()
        self._title_separator.show()
        self._dictation_input.hide()
        collapsed_width = max(420, self._controls.sizeHint().width() + 4)
        collapsed_height = max(
            self._collapsed_window_height,
            self._title_bar.height() + self._controls.sizeHint().height() + 4,
        )
        self.resize(collapsed_width, collapsed_height)

    def _on_transcript_question_changed(
        self,
        segment,
        text: str,
        is_new_segment: bool,
        normalized: bool,
    ) -> None:
        if segment is None and not str(text or "").strip():
            self._active_question_segment_id = None
            self._active_question_generation += 1
            self._set_question_text("", force=True, state="empty")
            return
        segment_id = id(segment)
        if is_new_segment:
            self._active_question_segment_id = segment_id
            self._active_question_generation += 1
        elif self._active_question_segment_id is not None and segment_id != self._active_question_segment_id:
            return

        if normalized:
            self._set_question_text(
                text,
                force=True,
                state="normalized",
                raw_text=self._latest_raw_question_text or text,
            )
        else:
            self._set_question_text(
                text,
                force=is_new_segment,
                state="original",
                raw_text=text,
                same_segment_update=not is_new_segment,
                force_new_question=is_new_segment,
            )

    def _set_question_text(
        self,
        text: str,
        *,
        force: bool = False,
        state: str = "original",
        raw_text: str | None = None,
        expected_raw_text: str | None = None,
        same_segment_update: bool = False,
        force_new_question: bool = False,
    ) -> None:
        if self._question_text_locked and not force:
            return

        display_text = str(text or "").strip()
        state = state if state in {"original", "normalized", "failed", "empty"} else "original"
        if expected_raw_text is not None and self._canonical_question(expected_raw_text) != self._canonical_question(self._latest_raw_question_text):
            return

        if not display_text:
            previous_raw = self._latest_raw_question_text
            if previous_raw:
                self._question_history.append(previous_raw)
            self._latest_raw_question_text = ""
            self._latest_normalized_question_text = ""
            self._latest_question_text = ""
            self._question_state = "empty"
            self._active_question_segment_id = None
            self._question_history.clear()
        else:
            source_text = str(raw_text if raw_text is not None else display_text).strip()
            source_key = self._canonical_question(source_text)
            active_key = self._canonical_question(self._latest_raw_question_text)
            is_new_question = bool(
                source_key
                and not same_segment_update
                and (force_new_question or source_key != active_key)
            )
            if is_new_question:
                if self._latest_raw_question_text and active_key != source_key:
                    self._question_history.append(self._latest_raw_question_text)
                    self._question_history = self._question_history[-20:]
                self._question_follow_up_suggestions = []
                for button, label in zip(self._follow_up_buttons, self._follow_up_button_labels):
                    button.setProperty("suggestionText", "")
                    label.clear()
                    button.hide()
                self._follow_up_collapsed = True
                self.clear_follow_up_status()
                self._latest_raw_question_text = source_text
            elif source_text and not self._latest_raw_question_text:
                self._latest_raw_question_text = source_text
            elif same_segment_update and source_text:
                self._latest_raw_question_text = source_text

            self._latest_question_text = display_text
            self._question_state = state
            if state == "normalized":
                self._latest_normalized_question_text = display_text
            elif state in {"original", "failed"}:
                self._latest_normalized_question_text = ""

        self._update_question_header()
        if self._question_history_display is not None:
            self._question_history_display.setPlainText("\n\n".join(reversed(self._question_history)))
        if self._question_history_header is not None:
            self._question_history_header.setText(f"Previous Questions ({len(self._question_history)})")
            self._question_history_header.setVisible(bool(self._question_history))
        if not self._question_history:
            if self._question_history_container is not None:
                self._question_history_container.hide()
            if self._question_history_header is not None:
                self._question_history_header.setArrowType(Qt.ArrowType.RightArrow)

        self._question_text.setPlainText(self._latest_question_text)
        if not self._latest_question_text:
            self._question_follow_up_suggestions = []
            for button, label in zip(self._follow_up_buttons, self._follow_up_button_labels):
                button.setProperty("suggestionText", "")
                label.clear()
                button.hide()
        self._update_follow_up_visibility()
        self._update_queued_questions_visibility()
        self._question_card.setVisible(
            self._qa_revealed
            and (
                bool(self._latest_question_text)
                or bool(self._queued_normalized_questions)
            )
        )
        if self._qa_revealed:
            QTimer.singleShot(0, self._apply_splitter_proportions)

    def _update_question_header(self) -> None:
        if self._question_title_label is None or self._question_status_label is None:
            return
        if self._question_state == "normalized":
            self._question_title_label.setText("Normalized Question")
            self._question_status_label.setText("Normalized")
            self._question_status_label.setStyleSheet(
                "color: #3fb950; background: rgba(63,185,80,0.14); border-radius: 8px; "
                "padding: 2px 7px; font-size: 8pt; font-weight: 700;"
            )
        elif self._question_state == "failed":
            self._question_title_label.setText("Original Transcript")
            self._question_status_label.setText("Normalization failed")
            self._question_status_label.setStyleSheet(
                "color: #d29922; background: rgba(210,153,34,0.14); border-radius: 8px; "
                "padding: 2px 7px; font-size: 8pt; font-weight: 700;"
            )
        elif self._question_state == "empty":
            self._question_title_label.setText("Question")
            self._question_status_label.clear()
        else:
            self._question_title_label.setText("Recognized Question")
            self._question_status_label.setText("Normalizing…")
            self._question_status_label.setStyleSheet(
                "color: #d29922; background: rgba(210,153,34,0.12); border-radius: 8px; "
                "padding: 2px 7px; font-size: 8pt; font-weight: 700;"
            )

    def set_current_question_text(
        self,
        text: str,
        *,
        force: bool = False,
        state: str = "normalized",
        raw_text: str | None = None,
        expected_raw_text: str | None = None,
        same_segment_update: bool = False,
        force_new_question: bool = False,
    ) -> None:
        self._set_question_text(
            text,
            force=force,
            state=state,
            raw_text=raw_text,
            expected_raw_text=expected_raw_text,
            same_segment_update=same_segment_update,
            force_new_question=force_new_question,
        )

    def set_question_lock_enabled(self, locked: bool) -> None:
        self._question_text_locked = bool(locked)

    def set_normalized_segments(self, segments: list[dict]) -> None:
        rows: list[tuple[str, str, str]] = []
        seen_ids: set[str] = set()
        seen_text: set[str] = set()

        for item in list(segments or []):
            segment_id = " ".join(str(item.get("segment_id", "") or "").split()).strip()
            text = " ".join(
                str(item.get("normalized_text") or item.get("text") or "").split()
            ).strip()
            status = "sent" if str(item.get("status", "pending")).strip().lower() == "sent" else "pending"

            if not text:
                continue
            if status == "sent":
                continue

            text = ensure_question_format(text)

            canonical_text = text.rstrip(".?!").lower()
            dedupe_key = segment_id or canonical_text
            if dedupe_key in seen_ids or canonical_text in seen_text:
                continue

            seen_ids.add(dedupe_key)
            seen_text.add(canonical_text)
            rows.append((segment_id, text, status))

        # Keep only the latest three normalized questions in the visible queue.
        rows = rows[-3:]

        self._queued_normalized_questions = [row[1] for row in rows]
        self._queued_question_segment_ids = [row[0] for row in rows]
        self._queued_question_statuses = [row[2] for row in rows]
        if self._queued_questions_header is not None:
            self._queued_questions_header.setText(
                f"Other Detected Questions ({len(rows)})"
            )

        for index, label in enumerate(self._queued_question_labels):
            button = self._queued_question_send_buttons[index]
            if index < len(rows):
                _, text, _status = rows[index]
                label.setText(text)
                label.parentWidget().show()
                button.setEnabled(True)
                button.setText("Send to AI")
                button.setStyleSheet(QUEUED_SEND_BUTTON_STYLE)
            else:
                label.setText("")
                label.parentWidget().hide()

        self._update_queued_questions_visibility()

        has_content = bool(self._latest_question_text) or bool(self._queued_normalized_questions)
        if has_content and not self._qa_revealed:
            # Normalized segments arrived before any AI response — trigger the
            # expanding animation so the user can see the queued questions.
            self._reveal_question_answer_area()
        self._question_card.setVisible(self._qa_revealed and has_content)
        if self._qa_revealed:
            QTimer.singleShot(0, self._apply_splitter_proportions)

    def set_queued_normalized_questions(self, questions: list[str]) -> None:
        deduped: list[str] = []
        seen: set[str] = set()
        for question in questions:
            cleaned = ensure_question_format(question)
            if not cleaned:
                continue
            canonical = cleaned.rstrip(".?!").lower()
            if canonical in seen:
                continue
            seen.add(canonical)
            deduped.append(cleaned)
        self.set_normalized_segments(
            [
                {
                    "segment_id": "",
                    "normalized_text": question,
                    "status": "pending",
                }
                for question in deduped
            ]
        )

    def clear_queued_normalized_questions(self) -> None:
        self._queued_question_segment_ids = []
        self._queued_question_statuses = []
        self.set_normalized_segments([])

    def clear_follow_up_status(self) -> None:
        if self._follow_up_status_label is not None:
            self._follow_up_status_label.clear()
            self._follow_up_status_label.hide()
        for button in self._follow_up_buttons:
            if not button.isHidden():
                button.setEnabled(True)
                button.setStyleSheet(FOLLOW_UP_BUTTON_STYLE)
        for label in self._follow_up_button_labels:
            label.setStyleSheet(
                "color: #e6f3ff; font-size: 10pt; font-weight: 600; background: transparent;"
            )
        self._update_follow_up_visibility()

    def show_follow_up_sent_confirmation(self, question: str) -> None:
        cleaned = " ".join(str(question or "").split()).strip()
        if not cleaned:
            return

        if self._follow_up_status_label is not None:
            self._follow_up_status_label.setText(f"Sent to AI: {cleaned}")
            self._follow_up_status_label.show()

        target = self._canonical_question(cleaned)
        for button in self._follow_up_buttons:
            if button.isHidden():
                continue
            suggestion = str(button.property("suggestionText") or "")
            if self._canonical_question(suggestion) == target:
                button.setStyleSheet(FOLLOW_UP_BUTTON_SENT_STYLE)
                button.setEnabled(False)
                index = self._follow_up_buttons.index(button)
                self._follow_up_button_labels[index].setStyleSheet(
                    "color: #c7ffd3; font-size: 10pt; font-weight: 700; background: transparent;"
                )
            else:
                button.setEnabled(True)
                button.setStyleSheet(FOLLOW_UP_BUTTON_STYLE)

        self._update_follow_up_visibility()
        if self._qa_revealed:
            QTimer.singleShot(0, self._apply_splitter_proportions)

    @staticmethod
    def _canonical_question(text: str) -> str:
        return " ".join(str(text or "").split()).strip().rstrip(".?!").lower()

    def set_question_follow_up_suggestions(
        self,
        questions: list[str],
        *,
        preserve_status: bool = False,
    ) -> None:
        if not preserve_status:
            self.clear_follow_up_status()

        cleaned_questions: list[str] = []
        seen: set[str] = set()

        for question in questions:
            cleaned = " ".join(str(question or "").split()).strip()
            if not cleaned:
                continue
            if not cleaned.endswith("?"):
                cleaned = f"{cleaned.rstrip('.!')}?"

            canonical = cleaned.rstrip(".?!").lower()
            if canonical in seen:
                continue
            seen.add(canonical)
            cleaned_questions.append(cleaned)
            if len(cleaned_questions) >= 3:
                break

        self._question_follow_up_suggestions = cleaned_questions

        for index, button in enumerate(self._follow_up_buttons):
            if index < len(cleaned_questions):
                button.setProperty("suggestionText", cleaned_questions[index])
                self._follow_up_button_labels[index].setText(cleaned_questions[index])
                button.setEnabled(True)
                button.setStyleSheet(FOLLOW_UP_BUTTON_STYLE)
                button.show()
            else:
                button.setProperty("suggestionText", "")
                self._follow_up_button_labels[index].clear()
                button.hide()

        self._update_follow_up_visibility()
        if self._qa_revealed:
            QTimer.singleShot(0, self._apply_splitter_proportions)

    def _update_follow_up_visibility(self) -> None:
        status_text = ""
        if self._follow_up_status_label is not None:
            status_text = self._follow_up_status_label.text().strip()

        visible = (
            self._qa_revealed
            and bool(self._latest_question_text)
            and bool(self._question_follow_up_suggestions)
        )
        if self._follow_up_header is not None:
            self._follow_up_header.setText(
                f"Follow-up Questions ({len(self._question_follow_up_suggestions)})"
                + (" · Sent" if status_text else "")
            )
            self._follow_up_header.setToolTip(status_text)
            self._follow_up_header.setArrowType(
                Qt.ArrowType.RightArrow
                if self._follow_up_collapsed else Qt.ArrowType.DownArrow
            )
            self._follow_up_header.setVisible(visible)
        if self._follow_up_container is not None:
            container_visible = (
                visible
                and not self._follow_up_collapsed
                and bool(self._question_follow_up_suggestions)
            )
            self._follow_up_container.setVisible(container_visible)
            if container_visible:
                button_count = min(3, len(self._question_follow_up_suggestions))
                content_height = (button_count * 30) + max(0, button_count - 1) * 3
                self._follow_up_container.setMinimumHeight(content_height)
            else:
                self._follow_up_container.setMinimumHeight(0)
        if self._follow_up_status_label is not None:
            self._follow_up_status_label.hide()

    def _update_queued_questions_visibility(self) -> None:
        visible = self._qa_revealed and bool(self._queued_normalized_questions)
        if self._queued_questions_header is not None:
            self._queued_questions_header.setVisible(visible)
            self._queued_questions_header.setText(
                f"Other Detected Questions ({len(self._queued_normalized_questions)})"
            )
            self._queued_questions_header.setArrowType(
                Qt.ArrowType.RightArrow
                if self._queued_questions_collapsed else Qt.ArrowType.DownArrow
            )
        if self._queued_questions_container is not None:
            self._queued_questions_container.setVisible(
                visible and not self._queued_questions_collapsed
            )

    def _on_follow_up_clicked(self, index: int) -> None:
        if index < 0 or index >= len(self._question_follow_up_suggestions):
            return
        selected = str(self._follow_up_buttons[index].property("suggestionText") or "").strip()
        if selected:
            self.show_follow_up_sent_confirmation(selected)
            self.suggested_follow_up_selected.emit(selected)

    def _on_queued_question_send_clicked(self, index: int) -> None:
        if index < 0 or index >= len(self._queued_normalized_questions):
            return

        if index < len(self._queued_question_segment_ids):
            segment_id = self._queued_question_segment_ids[index].strip()
            if segment_id:
                self.normalized_segment_send_requested.emit(segment_id)
                return

        selected = self._queued_normalized_questions[index].strip()
        if selected:
            self.queued_question_send_requested.emit(selected)

    def _target_expanded_geometry(self) -> QRect:
        current = self.geometry()
        target_w = max(current.width(), self._expanded_window_size.width())
        target_h = max(460, self._expanded_window_size.height())
        target = QRect(current.x(), current.y(), target_w, target_h)

        screen = QApplication.screenAt(current.center()) or QApplication.primaryScreen()
        if screen is None:
            return target

        available = screen.availableGeometry()
        if target.right() > available.right():
            target.moveLeft(max(available.left(), available.right() - target_w))
        if target.bottom() > available.bottom():
            target.moveTop(max(available.top(), available.bottom() - target_h))
        return target

    def _reveal_question_answer_area(self) -> None:
        if self._docked:
            return

        self._question_card.setVisible(
            bool(self._latest_question_text)
            or bool(self._queued_normalized_questions)
        )
        self._qa_container.show()
        self._splitter.show()

        if self._qa_revealed:
            self._update_follow_up_visibility()
            self._update_queued_questions_visibility()
            self._qa_container.setMaximumHeight(QWIDGETSIZE_MAX)
            QTimer.singleShot(0, self._apply_splitter_proportions)
            return

        self._qa_revealed = True
        self._update_follow_up_visibility()
        self._update_queued_questions_visibility()
        target_geometry = self._target_expanded_geometry()
        self._qa_container.setMaximumHeight(QWIDGETSIZE_MAX)
        self.setGeometry(target_geometry)
        QTimer.singleShot(0, self._apply_splitter_proportions)

    def _install_resize_event_filters(self) -> None:
        """Capture edge-drag resize gestures even when child widgets are under cursor."""
        self._resize_filter_targets = [
            self._root,
            self._title_bar,
            self._controls,
            self._qa_container,
            self._splitter,
            self._question_card,
            self.transcript_panel,
            self.ai_panel,
        ]
        for widget in self._resize_filter_targets:
            widget.setMouseTracking(True)
            widget.installEventFilter(self)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj in self._resize_filter_targets and isinstance(event, QMouseEvent):
            event_type = event.type()

            if (
                self._docked
                and event_type == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton
            ):
                self.exit_dock_mode()
                return True

            pos_in_window = obj.mapTo(self, event.position().toPoint())
            edge = self._get_resize_edge(pos_in_window)

            if (
                event_type == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton
                and edge
            ):
                self._resize_edge = edge
                self._resize_origin = event.globalPosition().toPoint()
                self._resize_geometry = self.geometry()
                return True

            if (
                event_type == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton
                and self._can_drag_from(obj)
                and edge is None
            ):
                self._move_origin = event.globalPosition().toPoint()
                self._move_window_origin = self.pos()
                self._move_started = False
                return False

            if event_type == QEvent.Type.MouseMove:
                if (
                    self._resize_edge
                    and self._resize_origin
                    and self._resize_geometry
                    and (event.buttons() & Qt.MouseButton.LeftButton)
                ):
                    delta = event.globalPosition().toPoint() - self._resize_origin
                    self._do_resize(delta)
                    return True
                if (
                    self._move_origin
                    and self._move_window_origin
                    and self._can_drag_from(obj)
                    and (event.buttons() & Qt.MouseButton.LeftButton)
                ):
                    delta = event.globalPosition().toPoint() - self._move_origin
                    if not self._move_started and (
                        abs(delta.x()) > 3 or abs(delta.y()) > 3
                    ):
                        self._move_started = True
                    if self._move_started:
                        self.move(self._move_window_origin + delta)
                        return True

            if event_type == QEvent.Type.MouseButtonRelease and self._resize_edge:
                self._resize_edge = None
                self._resize_origin = None
                self._resize_geometry = None
                return True
            if event_type == QEvent.Type.MouseButtonRelease and self._move_origin:
                consumed = self._move_started
                self._move_origin = None
                self._move_window_origin = None
                self._move_started = False
                if consumed:
                    return True

        return super().eventFilter(obj, event)

    def _can_drag_from(self, obj: QObject) -> bool:
        """Allow dragging from the compact shell without stealing button clicks."""
        if self._docked:
            return False
        return obj in (self._root, self._controls, self._qa_container, self._question_card)

    # ------------------------------------------------------------------
    # Show + stealth
    # ------------------------------------------------------------------

    def show(self) -> None:
        super().show()
        # Apply stealth after window has a valid HWND (100 ms delay)
        QTimer.singleShot(100, self._apply_stealth)

    def _apply_stealth(self) -> None:
        if sys.platform != "win32":
            return
        try:
            from ghostmic.core.stealth import (
                apply_stealth,
                hide_from_taskbar,
                remove_stealth,
            )
            hwnd = int(self.winId())
            hide_from_taskbar(hwnd)
            stealth_enabled = bool(
                self._config.get("ui", {}).get("stealth_enabled", True)
            )
            if stealth_enabled:
                apply_stealth(hwnd)
            else:
                remove_stealth(hwnd)
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("MainWindow: could not apply stealth: %s", exc)

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    def _apply_config(self) -> None:
        ui = self._config.get("ui", {})
        font_size = ui.get("font_size", 11)
        font = QFont("Segoe UI", font_size)
        QApplication.setFont(font)
        # Allow optional toggling of dock dragging behavior
        self._dock_draggable = bool(ui.get("dock_draggable", True))
        self._dictation_idle_ms = int(
            self._config.get("dictation", {}).get("commit_idle_ms", 1200)
        )

    def update_config(self, config: dict) -> None:
        """Apply updated config (called after settings dialog saves).

        Note: config persistence to disk is handled by the caller
        (GhostMicApp._on_settings_saved) to avoid double writes.
        """
        self._config = config
        hotkey_quit = config.get("hotkeys", {}).get("quit_app", "ctrl+shift+q")
        if getattr(self, "_quit_shortcut", None):
            self._quit_shortcut.setKey(QKeySequence(hotkey_quit))
        ui = config.get("ui", {})
        try:
            from ghostmic.ui.teleprompter_preferences import TeleprompterPreferences
            self.ai_panel.set_shared_preferences(
                TeleprompterPreferences.load_from_config(config)
            )
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("Could not apply teleprompter preferences: %s", exc)
        self.setWindowOpacity(ui.get("opacity", 0.95))
        self._expanded_window_size = QSize(
            max(420, int(ui.get("window_width", 420) or 420)),
            max(460, int(ui.get("window_height", 650) or 650)),
        )
        if self._docked:
            self._apply_docked_state()
        elif self._qa_revealed:
            self.resize(
                self._expanded_window_size.width(),
                self._expanded_window_size.height(),
            )
            QTimer.singleShot(0, self._apply_splitter_proportions)
        else:
            self._apply_startup_collapsed_layout()
        self._dictation_idle_ms = int(config.get("dictation", {}).get("commit_idle_ms", 1200))
        QTimer.singleShot(100, self._apply_stealth)

    @property
    def is_docked(self) -> bool:
        return self._docked

    @property
    def pre_dock_geometry(self) -> Optional[QRect]:
        if self._pre_dock_geometry is None:
            return None
        return QRect(self._pre_dock_geometry)

    @property
    def controls(self) -> "ControlsBar":
        """Public accessor for the controls bar."""
        return self._controls

    def set_status(self, text: str, color: str = "") -> None:
        """Set the status label text (delegates to ControlsBar)."""
        if color:
            self._controls.set_status(text, color)
        else:
            self._controls.set_status(text)

    def set_api_status(self, connected: bool, backend: str = "Groq") -> None:
        """Update API connection status indicator."""
        self._controls.set_api_status(connected, backend)

    def set_whisper_ready(self, ready: bool) -> None:
        """Update local Whisper model readiness indicator."""
        self._controls.set_whisper_ready(ready)

    def focus_dictation_target(self) -> bool:
        """Focus hidden text input so Win+H dictation inserts text into this app."""
        self.show()
        self.raise_()
        self.activateWindow()
        self._dictation_input.show()
        self._dictation_input.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self._dictation_input.selectAll()
        return self._dictation_input.hasFocus()

    def _on_dictation_text_changed(self, text: str) -> None:
        if not text.strip():
            self._dictation_timer.stop()
            return
        self._dictation_timer.start(self._dictation_idle_ms)

    def _commit_dictation_text(self) -> None:
        text = self._dictation_input.text().strip()
        if not text:
            return
        self._dictation_timer.stop()
        self._dictation_input.clear()
        self.dictation_committed.emit(text)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        QTimer.singleShot(0, self._apply_splitter_proportions)

    # ------------------------------------------------------------------
    # Compact mode
    # ------------------------------------------------------------------

    def toggle_compact_mode(self) -> None:
        if self._docked or not self._qa_revealed:
            return
        self._compact_mode = not self._compact_mode
        if self._compact_mode:
            self.ai_panel.setMaximumHeight(80)
            self._question_card.setMaximumHeight(60)
            self.resize(self.width(), 200)
        else:
            self._question_card.setMaximumHeight(QWIDGETSIZE_MAX)
            self.ai_panel.setMaximumHeight(QWIDGETSIZE_MAX)
            QTimer.singleShot(0, self._apply_splitter_proportions)

    # ------------------------------------------------------------------
    # Resize logic (frameless window)
    # ------------------------------------------------------------------

    def _get_resize_edge(self, pos: QPoint) -> Optional[str]:
        """Return which edge/corner the cursor is on, or None."""
        if self._docked:
            return None
        r = self.rect()
        m = RESIZE_MARGIN
        x, y = pos.x(), pos.y()
        on_left = x < m
        on_right = x > r.width() - m
        on_top = y < m
        on_bottom = y > r.height() - m

        if on_top and on_left:
            return "top-left"
        if on_top and on_right:
            return "top-right"
        if on_bottom and on_left:
            return "bottom-left"
        if on_bottom and on_right:
            return "bottom-right"
        if on_left:
            return "left"
        if on_right:
            return "right"
        if on_top:
            return "top"
        if on_bottom:
            return "bottom"
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._docked and event.button() == Qt.MouseButton.LeftButton:
            self.exit_dock_mode()
            return
        edge = self._get_resize_edge(event.position().toPoint())
        if edge and event.button() == Qt.MouseButton.LeftButton:
            self._resize_edge = edge
            self._resize_origin = event.globalPosition().toPoint()
            self._resize_geometry = self.geometry()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._resize_edge and self._resize_origin and self._resize_geometry:
            delta = event.globalPosition().toPoint() - self._resize_origin
            self._do_resize(delta)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._resize_edge = None
        self._resize_origin = None
        self._resize_geometry = None
        super().mouseReleaseEvent(event)

    def _do_resize(self, delta: QPoint) -> None:
        edge = self._resize_edge
        g = self._resize_geometry
        if not edge or not g:
            return
        dx, dy = delta.x(), delta.y()
        x, y, w, h = g.x(), g.y(), g.width(), g.height()
        min_w = 360
        min_h = 170 if self._qa_revealed else self._collapsed_window_height

        if "right" in edge:
            w = max(min_w, w + dx)
        if "left" in edge:
            new_w = max(min_w, w - dx)
            x = x + (w - new_w)
            w = new_w
        if "bottom" in edge:
            h = max(min_h, h + dy)
        if "top" in edge:
            new_h = max(min_h, h - dy)
            y = y + (h - new_h)
            h = new_h

        self.setGeometry(x, y, w, h)

    # ------------------------------------------------------------------
    # Opacity control via Ctrl+Wheel
    # ------------------------------------------------------------------

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y() / 120  # steps
            new_opacity = max(0.3, min(1.0, self.windowOpacity() + delta * 0.05))
            self.setWindowOpacity(new_opacity)
        else:
            super().wheelEvent(event)

    # ------------------------------------------------------------------
    # changeEvent / showEvent — re-apply stealth
    # ------------------------------------------------------------------

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if sys.platform == "win32":
            if event.type() == QEvent.Type.WindowStateChange:
                QTimer.singleShot(100, self._apply_stealth)

    def showEvent(self, event: QEvent) -> None:
        super().showEvent(event)
        if self._dock_needs_apply:
            self._dock_needs_apply = False
            QTimer.singleShot(0, self._apply_docked_state)
        elif not self._docked and not self._compact_mode:
            QTimer.singleShot(0, self._apply_splitter_proportions)
        QTimer.singleShot(100, self._apply_stealth)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _set_camera_overlay(self, active: bool) -> None:
        """Apply the camera overlay layout without owning workspace state."""
        if active == self._camera_overlay_active:
            return
        if active:
            self._camera_overlay_active = True
            self._qa_revealed = True
            self._qa_container.setMaximumHeight(QWIDGETSIZE_MAX)
            root_layout = self._root.layout()
            qa_layout = self._qa_container.layout()
            self._camera_restore = {
                "geometry": QRect(self.geometry()),
                "title": self._title_bar.isVisible(),
                "title_separator": self._title_separator.isVisible(),
                "controls": self._controls.isVisible(),
                "capture": self._controls._screenshot_btn.isVisible(),
                "settings": self._controls._settings_btn.isVisible(),
                "qa": self._qa_container.isVisible(),
                "splitter": self._splitter.isVisible(),
                "browser_panel": self._browser_panel.isVisible() if self._browser_panel is not None else False,
                "question_hidden": self._question_card.isHidden(),
                "splitter_sizes": self._splitter.sizes(),
                "controls_index": root_layout.indexOf(self._controls),
                "root_margins": (
                    root_layout.contentsMargins().left(),
                    root_layout.contentsMargins().top(),
                    root_layout.contentsMargins().right(),
                    root_layout.contentsMargins().bottom(),
                ),
                "qa_margins": (
                    qa_layout.contentsMargins().left(),
                    qa_layout.contentsMargins().top(),
                    qa_layout.contentsMargins().right(),
                    qa_layout.contentsMargins().bottom(),
                ),
                "qa_spacing": qa_layout.spacing(),
                "root_style": self._root.styleSheet(),
            }
            self._title_bar.hide()
            self._title_separator.hide()
            self._controls.show()
            self._controls.set_camera_overlay(True)
            self._controls.adjustSize()
            root_layout.setContentsMargins(8, 7, 8, 8)
            self._root.setStyleSheet(
                "#root_widget { background-color: rgba(12,15,21,244); "
                "border: 1px solid rgba(203,213,225,0.18); border-radius: 14px; }"
            )
            self._qa_container.show()
            self._splitter.show()
            if self._browser_panel is not None:
                self._browser_panel.hide()
            qa_layout.setContentsMargins(0, 0, 0, 0)
            qa_layout.setSpacing(0)
            self._question_card.hide()
            self.ai_panel.set_camera_overlay(True)
            root_layout.removeWidget(self._controls)
            root_layout.addWidget(
                self._controls, alignment=Qt.AlignmentFlag.AlignHCenter
            )
            self.resize(640, 252)
            screen = QApplication.screenAt(self.frameGeometry().center()) or QApplication.primaryScreen()
            if screen is not None:
                area = screen.availableGeometry()
                width = max(1, min(self.width(), area.width() - 24))
                height = max(1, min(self.height(), area.height() - 24))
                x = area.x() + (area.width() - width) // 2
                top_offset = min(80, max(24, area.height() // 20))
                y = area.y() + min(top_offset, max(0, area.height() - height))
                self.setGeometry(x, y, width, height)
        else:
            self._camera_overlay_active = False
            self.ai_panel.set_camera_overlay(False)
            restore = getattr(self, "_camera_restore", None)
            if restore:
                self._controls.set_camera_overlay(False)
                root_layout = self._root.layout()
                root_layout.removeWidget(self._controls)
                root_layout.insertWidget(
                    restore["controls_index"], self._controls, 0
                )
                root_layout.setContentsMargins(*restore["root_margins"])
                self._root.setStyleSheet(restore["root_style"])
                self._qa_container.layout().setContentsMargins(*restore["qa_margins"])
                self._qa_container.layout().setSpacing(restore["qa_spacing"])
                self._question_card.setVisible(not restore["question_hidden"])
                self._splitter.setSizes(restore["splitter_sizes"])
                self.setGeometry(restore["geometry"])
                self._title_bar.setVisible(restore["title"])
                self._title_separator.setVisible(restore["title_separator"])
                self._controls.setVisible(restore["controls"])
                self._controls._screenshot_btn.setVisible(restore["capture"])
                self._controls._settings_btn.setVisible(restore["settings"])
                self._qa_container.setVisible(restore["qa"])
                self._splitter.setVisible(restore["splitter"])
                if self._browser_panel is not None:
                    self._browser_panel.setVisible(restore.get("browser_panel", False))
        # Reapply capture exclusion after the compact-window geometry settles.
        QTimer.singleShot(100, self._apply_stealth)

    def set_camera_mode(self, active: bool) -> None:
        """Toggle camera overlay appearance independently of teleprompter playback."""
        if active and self._active_workspace != Workspace.TELEPROMPTER.value:
            self.set_workspace(Workspace.TELEPROMPTER)
        self._set_camera_overlay(active)

    # ------------------------------------------------------------------
    # Browser Input panel
    # ------------------------------------------------------------------

    def _fit_geometry_to_screen(self, x: int, y: int, w: int, h: int) -> QRect:
        """Clamp size and position so the window stays within the active screen."""
        screen = (
            QApplication.screenAt(QPoint(x + w // 2, y + h // 2))
            or QApplication.screenAt(self.frameGeometry().center())
            or QApplication.primaryScreen()
        )
        if screen is None:
            return QRect(x, y, w, h)

        available = screen.availableGeometry()
        clamped_w = min(w, available.width())
        clamped_h = min(h, available.height())
        clamped_x = max(available.x(), min(x, available.x() + available.width() - clamped_w))
        clamped_y = max(available.y(), min(y, available.y() + available.height() - clamped_h))
        return QRect(clamped_x, clamped_y, clamped_w, clamped_h)

    def toggle_browser_input_panel(self, show: bool) -> None:
        """
        Expand or collapse the Browser Input panel to the right of the main content.

        When expanding:
          - Make the panel visible inside the horizontal splitter.
          - Grow the window width by the panel's saved/default width, clamped to
            the active screen's available geometry so the window stays on-screen.
          - Shift the window left/up if needed so it never overflows the screen.

        When collapsing:
          - Hide the panel.
          - Restore the window to the original GhostMic width.
          - Keep received messages in memory.
        """
        if self._browser_panel is None:
            logger.warning("MainWindow: Browser Input panel not available.")
            return

        if show:
            if self._browser_panel.isVisible() and self._browser_panel.is_panel_expanded:
                self._title_bar.set_browser_input_checked(True)
                return

            self._pre_remote_width = self.width()
            panel_w = max(300, self._browser_panel_width)
            target_h = self.height()
            if not self._qa_revealed:
                target_h = max(target_h, self._expanded_window_size.height())

            new_w = self.width() + panel_w
            target = self._fit_geometry_to_screen(self.x(), self.y(), new_w, target_h)
            final_w = target.width()

            handle_w = self._h_splitter.handleWidth() if self._h_splitter is not None else 0
            avail_panes_w = max(0, final_w - handle_w)
            effective_panel_w = (
                min(panel_w, max(300, avail_panes_w // 2))
                if avail_panes_w >= 300
                else avail_panes_w
            )
            left_w = max(0, avail_panes_w - effective_panel_w)

            self._browser_panel.setVisible(True)
            self._browser_panel.set_collapsed(False)
            if self._h_splitter is not None:
                self._h_splitter.setSizes([left_w, effective_panel_w])

            self.setGeometry(target)
        else:
            if not self._browser_panel.isVisible() and not self._browser_panel.is_panel_expanded:
                self._title_bar.set_browser_input_checked(False)
                return

            # Persist the panel width only when both panes are visible so hidden QA
            # does not inflate browser_panel_width up to maximumWidth.
            if (
                self._qa_revealed
                and self._h_splitter is not None
                and len(self._h_splitter.sizes()) > 1
                and self._h_splitter.sizes()[0] > 0
                and self._h_splitter.sizes()[1] > 0
            ):
                self._browser_panel_width = max(300, min(700, self._h_splitter.sizes()[1]))

            self._browser_panel.setVisible(False)
            self._browser_panel.set_collapsed(True)

            if (
                self._qa_revealed
                and self._h_splitter is not None
                and self._h_splitter.sizes()
                and self._h_splitter.sizes()[0] > 0
            ):
                left_w = self._h_splitter.sizes()[0]
            elif self._pre_remote_width:
                left_w = self._pre_remote_width
            else:
                left_w = self._expanded_window_size.width()

            target_h = self.height() if self._qa_revealed else self._collapsed_window_height
            target = self._fit_geometry_to_screen(self.x(), self.y(), left_w, target_h)
            self.setGeometry(target)

        self._browser_panel_visible = show
        self._title_bar.set_browser_input_checked(show)
        # Persist preferences
        self._config.setdefault("ui", {})["browser_panel_visible"] = show
        self._config.setdefault("ui", {})["browser_panel_width"] = self._browser_panel_width

    def setup_browser_input_service(self, service) -> None:
        """
        Connect a BrowserBridgeService to the browser input panel.
        Called from main.py after the service is created.
        """
        if self._browser_panel is None:
            return
        # Connect service → panel signals
        service.message_received.connect(self._browser_panel.append_message)
        service.connection_state_changed.connect(self._browser_panel.on_state_changed)
        service.pairing_code_ready.connect(self._browser_panel.on_pairing_code_ready)
        service.session_closed.connect(self._browser_panel.on_session_closed)
        # Connect panel → service signals
        self._browser_panel.start_session_requested.connect(service.start_session)
        self._browser_panel.stop_session_requested.connect(service.stop_session)
        # Unread badge
        service.message_received.connect(self._on_browser_message_for_badge)

    def _on_browser_message_for_badge(self, _msg=None) -> None:
        """Update title bar unread badge when a new browser message arrives."""
        if self._browser_panel and not self._browser_panel.is_panel_expanded:
            self._title_bar.set_browser_input_badge(self._browser_panel.unread_count)
        else:
            self._title_bar.set_browser_input_badge(0)

    @property
    def browser_panel(self):
        """Return the BrowserInputPanel instance, or None if unavailable."""
        return self._browser_panel

    def _on_close(self) -> None:
        QApplication.instance().quit()

    def _on_pin_toggled(self, pinned: bool) -> None:
        flags = self.windowFlags()
        if pinned:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        else:
            flags &= ~Qt.WindowType.WindowStaysOnTopHint
        flags |= Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
        self.setWindowFlags(flags)
        self.show()

    def toggle_dock_mode(self) -> None:
        if self._dock_transition_in_progress:
            return
        self._dock_transition_in_progress = True
        QTimer.singleShot(220, self._clear_dock_transition_lock)
        if self._docked:
            self.exit_dock_mode()
        else:
            self.enter_dock_mode()

    def enter_dock_mode(self) -> None:
        if self._docked:
            return
        self._pre_dock_geometry = QRect(self.geometry())
        self._persist_pre_dock_geometry(self._pre_dock_geometry)
        self._docked = True
        self._config.setdefault("ui", {})["docked"] = True
        self._title_bar.set_docked(True)
        self._apply_docked_state()
        self.dock_state_changed.emit(True)

    def exit_dock_mode(self) -> None:
        if not self._docked:
            return
        self._docked = False
        self._config.setdefault("ui", {})["docked"] = False
        self._title_bar.set_docked(False)
        self._set_docked_ui(False)

        geo = self._pre_dock_geometry or self._load_pre_dock_geometry()
        if geo is None:
            ui = self._config.get("ui", {})
            x = ui.get("window_x")
            y = ui.get("window_y")
            w = ui.get("window_width")
            h = ui.get("window_height")
            geo = QRect(
                int(x) if isinstance(x, int) else self.x(),
                int(y) if isinstance(y, int) else self.y(),
                int(w) if isinstance(w, int) else self.width(),
                int(h) if isinstance(h, int) else self.height(),
            )
        self.setGeometry(geo)
        if not self._qa_revealed:
            self._apply_startup_collapsed_layout()
        self.show()
        self.raise_()
        self.activateWindow()
        QTimer.singleShot(60, self._apply_stealth)
        self.dock_state_changed.emit(False)

    def _apply_docked_state(self) -> None:
        if not self._docked:
            return
        self._set_docked_ui(True)
        ui = self._config.get("ui", {})
        screen = QApplication.screenAt(self.frameGeometry().center()) or QApplication.primaryScreen()
        if screen is None:
            return

        # Make dock a visible pill centered at the top of the active screen.
        available = screen.availableGeometry()
        dock_width = 120
        dock_height = 20
        x = available.x() + (available.width() - dock_width) // 2
        y = available.y()

        self.show()
        self.raise_()
        self.activateWindow()
        QTimer.singleShot(0, lambda: self.setGeometry(x, y, dock_width, dock_height))
        QTimer.singleShot(60, self._apply_stealth)

    def _set_docked_ui(self, docked: bool) -> None:
        self._set_root_style(docked)
        if docked:
            self.setStyleSheet(
                MAIN_STYLE
                + "\nQMainWindow { background-color: transparent; }\n"
            )
        else:
            self.setStyleSheet(MAIN_STYLE)
        self._dock_indicator.setVisible(docked)
        # Hide full controls when docked so only the restore pill remains.
        self._title_bar.setVisible(not docked)
        self._title_separator.setVisible(not docked)
        self._controls.setVisible(not docked)
        self._qa_container.setVisible(not docked and self._qa_revealed)
        self._splitter.setVisible(not docked and self._qa_revealed)
        if self._browser_panel is not None:
            self._browser_panel.setVisible(not docked and self._browser_panel_visible)
        self._dictation_input.setVisible(False)

    def _persist_pre_dock_geometry(self, geo: QRect) -> None:
        ui = self._config.setdefault("ui", {})
        ui["pre_dock_x"] = geo.x()
        ui["pre_dock_y"] = geo.y()
        ui["pre_dock_width"] = geo.width()
        ui["pre_dock_height"] = geo.height()

    def _load_pre_dock_geometry(self) -> Optional[QRect]:
        ui = self._config.get("ui", {})
        x = ui.get("pre_dock_x")
        y = ui.get("pre_dock_y")
        w = ui.get("pre_dock_width")
        h = ui.get("pre_dock_height")
        if all(isinstance(v, int) for v in (x, y, w, h)):
            return QRect(x, y, w, h)
        return None

    def _clear_dock_transition_lock(self) -> None:
        self._dock_transition_in_progress = False

    def _on_record_toggled(self, recording: bool) -> None:
        # This signal is wired up by main.py to start/stop audio threads
        pass

    def _on_mode_changed(self, mode: str) -> None:
        logger.info("Mode changed to: %s", mode)

    def _show_settings(self) -> None:
        if self._active_workspace == Workspace.TELEPROMPTER.value:
            self.set_workspace(Workspace.STANDARD)
        from ghostmic.ui.settings_dialog import SettingsDialog
        if self._settings_dialog is not None:
            self._settings_dialog.raise_()
            self._settings_dialog.activateWindow()
            self._settings_dialog.setFocus()
            return
        dlg = SettingsDialog(self._config, parent=self)
        self._settings_dialog = dlg
        dlg.settings_saved.connect(self.update_config)
        dlg.finished.connect(lambda _result, dialog=dlg: setattr(
            self,
            "_settings_dialog",
            None if self._settings_dialog is dialog else self._settings_dialog,
        ))
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        dlg.setFocus()
