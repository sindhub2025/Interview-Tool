"""
Settings dialog with tabs for General, Audio & Transcription, AI, Appearance, Resume, About.
Stealth (WDA_EXCLUDEFROMCAPTURE) is applied to this window too.

Revamped layout: each tab wraps its content in a QScrollArea so everything
is accessible even in small windows.  Related settings are grouped inside
QGroupBox containers with clear section headings, generous spacing, and
consistent margins.
"""

from __future__ import annotations

import copy
import sys
from typing import Any, Dict

from PyQt6.QtCore import Qt, QSettings, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QGraphicsOpacityEffect,
    QStackedWidget,
    QSlider,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ghostmic.ui.styles import ACCENT_BLUE, MAIN_STYLE
from ghostmic.utils.logger import get_logger

logger = get_logger(__name__)

# ── Shared layout constants ───────────────────────────────────────────
_GROUP_SPACING = 10        # spacing inside a group box form
_SECTION_SPACING = 16      # spacing between group boxes
_TAB_MARGINS = (16, 16, 16, 16)  # (left, top, right, bottom)

# Extra QSS applied to the settings dialog on top of the global theme.
_SETTINGS_QSS = """
QGroupBox {
    font-weight: 600;
    padding-top: 20px;
    margin-top: 12px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
"""

_SETTING_DESCRIPTIONS = {
    "Language:": "Choose the language used to interpret speech, or let GhostMic detect it.",
    "Stealth mode:": "Hide this window from screen capture when the operating system supports it.",
    "Toggle recording:": "Keyboard shortcut to start or stop audio capture.",
    "Toggle window:": "Keyboard shortcut to show or hide the main window.",
    "Generate AI response:": "Keyboard shortcut to request an answer from the configured provider.",
    "Copy response:": "Copy the latest generated answer to the clipboard.",
    "Clear transcript:": "Remove the current transcript from the session.",
    "Win+H dictation:": "Shortcut used to capture Windows dictation text.",
    "Screenshot-to-email:": "Capture the desktop and send it with the configured Gmail account.",
    "Quit app:": "Keyboard shortcut to close GhostMic.",
    "Recipient:": "Email address that receives desktop screenshots.",
    "Subject:": "Subject line used for screenshot emails.",
    "Message:": "Message included with each screenshot email.",
    "OAuth JSON:": "Path to your Gmail desktop OAuth credentials file.",
    "Commit idle:": "Wait this long after dictation stops before committing its text.",
    "Microphone:": "Audio device used to capture your voice.",
    "System audio (loopback):": "Audio device used to capture sound playing on this computer.",
    "Whisper model:": "Choose the local speech recognition model. Larger models can be more accurate and slower.",
    "Compute type:": "Select the numeric format used by the transcription model.",
    "Beam size:": "Higher values can improve recognition while using more compute.",
    "Cloud fallback:": "Use your configured AI provider if local transcription is unavailable.",
    "Backend:": "Select which AI provider GhostMic uses for generated responses.",
    "Groq API key:": "Your key is stored in the local app configuration and sent only to Groq.",
    "Groq model:": "Model used by Groq to generate interview responses.",
    "OpenAI API key:": "Your key is stored in the local app configuration and sent only to OpenAI.",
    "OpenAI model:": "Model used by OpenAI to generate interview responses.",
    "Trigger mode:": "Choose whether responses start automatically, manually, or continuously.",
    "Temperature:": "Lower values are more consistent; higher values allow more variation.",
    "System prompt:": "Instructions that guide the style and content of generated responses.",
    "Session context:": "Add a short description of the role, company, or interview.",
    "Resume context:": "Allow answers to use information from the active resume profile.",
    "Person name:": "Name associated with the active resume profile.",
    "Target role:": "Role to tailor resume context and answers toward.",
    "Experience:": "Briefly summarize relevant years of experience.",
    "Opacity:": "Adjust how much of the window underneath GhostMic remains visible.",
    "Window width:": "Set the main window width in pixels.",
    "Window height:": "Set the main window height in pixels.",
    "Font size:": "Set the default text size in the main response panel.",
    "Connection:": "Shows the result of the latest live check for the selected provider.",
    "Reading font size:": "Set the large text size shown in the teleprompter reading view.",
    "Scroll speed:": "Set the teleprompter's automatic scrolling rate.",
    "Reading width:": "Choose how wide the text column appears while reading.",
    "Line spacing:": "Set the vertical space between lines in the reading view.",
    "Supabase URL:": "Project URL used by the browser input connection.",
    "Client API Key:": "Public client key used to authenticate browser input requests.",
    "Sender Webpage URL:": "Address of the browser page used to send text to GhostMic.",
    "Max in-memory messages:": "Limit how many browser messages are kept in the current session.",
    "Enable desktop screenshot capture and Gmail delivery": "Turn screenshot email delivery on or off.",
    "Enable Win+H dictation capture": "Capture text entered through Windows voice dictation.",
    "Use uploaded resume as context for resume-related questions": "Add your active resume profile to relevant AI responses.",
    "Enable remote Browser Input panel": "Receive transcript text from the paired browser sender.",
}


class _DescriptiveFormLayout(QFormLayout):
    """QFormLayout that places concise help text under setting labels."""

    def addRow(self, *args) -> None:  # noqa: N802 - Qt API name
        if len(args) == 2 and isinstance(args[0], str) and args[0] in _SETTING_DESCRIPTIONS:
            label = QWidget()
            column = QVBoxLayout(label)
            column.setContentsMargins(0, 0, 8, 0)
            column.setSpacing(2)
            title = QLabel(args[0])
            detail = QLabel(_SETTING_DESCRIPTIONS[args[0]])
            detail.setWordWrap(True)
            detail.setStyleSheet("color: #8b949e; font-size: 9pt;")
            column.addWidget(title)
            column.addWidget(detail)
            super().addRow(label, args[1])
            return
        if len(args) == 1 and isinstance(args[0], QCheckBox):
            description = _SETTING_DESCRIPTIONS.get(args[0].text())
            if description:
                row = QWidget()
                column = QVBoxLayout(row)
                column.setContentsMargins(0, 0, 0, 0)
                column.setSpacing(2)
                detail = QLabel(description)
                detail.setWordWrap(True)
                detail.setStyleSheet("color: #8b949e; font-size: 9pt;")
                column.addWidget(args[0])
                column.addWidget(detail)
                super().addRow(row)
                return
        super().addRow(*args)


# ══════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════

def _scrollable(inner: QWidget) -> QScrollArea:
    """Wrap *inner* in a transparent QScrollArea that stretches to fill."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setWidget(inner)
    return area


def _make_group(title: str) -> tuple[QGroupBox, QFormLayout]:
    """Return a titled QGroupBox with a QFormLayout ready for addRow."""
    grp = QGroupBox(title)
    form = _DescriptiveFormLayout()
    form.setSpacing(_GROUP_SPACING)
    form.setContentsMargins(12, 12, 12, 12)
    grp.setLayout(form)
    return grp, form


def _section_label(text: str) -> QLabel:
    """Small muted description label below a group heading."""
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    lbl.setStyleSheet("color: #8b949e; font-size: 10pt; margin-bottom: 2px;")
    return lbl


class ApiConnectivityWorker(QThread):
    """Runs API connectivity checks in a background thread."""

    result_ready = pyqtSignal(bool, str, str)

    def __init__(self, ai_config: dict, parent=None) -> None:
        super().__init__(parent)
        self._ai_config = ai_config

    def run(self) -> None:
        try:
            from ghostmic.core.ai_engine import AIThread

            ai_test = AIThread(self._ai_config)
            success, backend, message = ai_test.test_api_connectivity()
            self.result_ready.emit(bool(success), str(backend), str(message))
        except Exception as exc:  # pylint: disable=broad-except
            self.result_ready.emit(False, "unknown", f"Error testing connection: {exc}")


class SettingsDialog(QDialog):
    """Multi-tab settings dialog.

    Signals:
        settings_saved(dict): Full updated config dict when OK is clicked.
    """

    settings_saved = pyqtSignal(dict)
    resume_context_saved = pyqtSignal(str)
    resume_upload_requested = pyqtSignal(str, dict)
    resume_remove_requested = pyqtSignal()

    def __init__(self, config: dict, resume_status: Dict[str, Any] | None = None, parent=None) -> None:
        super().__init__(parent)
        self._config = config
        self._resume_status = dict(resume_status or {})
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        # Explicit busy flag for resume operations. Use this instead of
        # inspecting `_resume_message_label` text to determine busy state.
        self._resume_busy = False
        self._expose_openai_provider = bool(
            self._config.get("ai", {}).get("expose_openai_provider", False)
        )
        self.setWindowTitle("GhostMic — Settings")
        self.setMinimumSize(820, 580)
        self.setStyleSheet(MAIN_STYLE + _SETTINGS_QSS)
        self._stealth_enabled_check = QCheckBox("Hide from Windows capture (stealth mode)")
        self._stealth_enabled_check.setChecked(True)
        self._build_ui()
        self._load_values()
        self._connect_change_tracking()
        self._set_dirty(False)
        self._stealth_enabled_check.toggled.connect(lambda _checked: self._apply_stealth())
        # Apply stealth after the dialog has a valid HWND
        QTimer.singleShot(100, self._apply_stealth)

    # ------------------------------------------------------------------
    # Build UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        body = QHBoxLayout()
        body.setSpacing(14)
        nav_panel = QWidget()
        nav_panel.setFixedWidth(205)
        nav = QVBoxLayout(nav_panel)
        nav.setContentsMargins(8, 10, 8, 10)
        nav.setSpacing(5)
        nav_title = QLabel("SETTINGS")
        nav_title.setStyleSheet("font-size: 9pt; font-weight: 700; color: #8b949e; padding: 4px 8px;")
        nav.addWidget(nav_title)
        self._settings_stack = QStackedWidget()
        self._section_buttons: dict[str, QPushButton] = {}
        self._section_pages: dict[str, QWidget] = {}
        sections = [
            ("BASIC", [("General", self._make_general_tab), ("Audio & Transcription", self._make_audio_tab), ("Appearance", self._make_appearance_tab)]),
            ("ADVANCED", [("AI Providers", self._make_ai_tab), ("Resume", self._make_resume_tab), ("Browser Input", self._make_browser_input_tab)]),
            ("OTHER", [("About", self._make_about_tab)]),
        ]
        for heading, items in sections:
            section_title = QLabel(heading)
            section_title.setStyleSheet("font-size: 8pt; font-weight: 700; color: #6e7681; padding: 12px 8px 3px;")
            nav.addWidget(section_title)
            for name, builder in items:
                button = QPushButton(name)
                button.setCheckable(True)
                button.setCursor(Qt.CursorShape.PointingHandCursor)
                button.setStyleSheet(
                    "QPushButton { text-align: left; padding: 8px 10px; border: 0; border-radius: 5px; }"
                    "QPushButton:checked { background: rgba(88,166,255,0.18); color: #dce7ff; font-weight: 600; }"
                )
                page = builder()
                index = self._settings_stack.addWidget(page)
                self._section_pages[name] = page
                self._section_buttons[name] = button
                button.clicked.connect(lambda _checked=False, n=name, i=index: self._select_section(n, i))
                nav.addWidget(button)
        nav.addStretch()
        self._section_status = QLabel("All changes saved")
        self._section_status.setStyleSheet("color: #3fb950; font-size: 9pt; padding: 5px 8px;")
        nav.addWidget(self._section_status)
        body.addWidget(nav_panel)
        body.addWidget(self._settings_stack, 1)
        layout.addLayout(body, 1)

        footer = QHBoxLayout()
        self._unsaved_warning = QLabel("You have unsaved changes")
        self._unsaved_warning.setStyleSheet("color: #d29922; font-size: 9pt;")
        self._unsaved_warning.hide()
        footer.addWidget(self._unsaved_warning)
        footer.addStretch()
        self._save_button = QPushButton("Save Changes")
        self._save_button.setDefault(True)
        self._save_button.clicked.connect(self._save)
        self._cancel_button = QPushButton("Cancel")
        self._cancel_button.clicked.connect(self.reject)
        footer.addWidget(self._save_button)
        footer.addWidget(self._cancel_button)
        layout.addLayout(footer)
        saved_section = QSettings("GhostMic", "GhostMic").value("settings/last_section", "General")
        if saved_section not in self._section_pages:
            saved_section = "General"
        self._select_section(saved_section, list(self._section_pages).index(saved_section))

    def _select_section(self, name: str, index: int) -> None:
        self._settings_stack.setCurrentIndex(index)
        for section_name, button in self._section_buttons.items():
            button.setChecked(section_name == name)
        QSettings("GhostMic", "GhostMic").setValue("settings/last_section", name)

    def _connect_change_tracking(self) -> None:
        for widget_type, signal_name in (
            (QLineEdit, "textChanged"), (QTextEdit, "textChanged"),
            (QComboBox, "currentIndexChanged"), (QCheckBox, "toggled"),
            (QSlider, "valueChanged"), (QSpinBox, "valueChanged"),
            (QDoubleSpinBox, "valueChanged"),
        ):
            for control in self.findChildren(widget_type):
                getattr(control, signal_name).connect(self._mark_dirty)

    def _mark_dirty(self, *_args) -> None:
        self._set_dirty(True)

    def _set_dirty(self, dirty: bool) -> None:
        self._dirty = dirty
        self._section_status.setText("Unsaved changes" if dirty else "All changes saved")
        self._section_status.setStyleSheet(
            "color: #d29922; font-size: 9pt; padding: 5px 8px;" if dirty
            else "color: #3fb950; font-size: 9pt; padding: 5px 8px;"
        )
        self._unsaved_warning.setVisible(dirty)

    def _confirm_discard(self) -> bool:
        if not getattr(self, "_dirty", False):
            return True
        answer = QMessageBox.question(
            self, "Discard unsaved changes?",
            "Your settings have changed. Discard these unsaved changes?",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Discard

    def reject(self) -> None:
        if getattr(self, "_api_worker", None) and self._api_worker.isRunning():
            self._section_status.setText("Wait for the connection test to finish")
            return
        if self._confirm_discard():
            super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API name
        if getattr(self, "_api_worker", None) and self._api_worker.isRunning():
            self._section_status.setText("Wait for the connection test to finish")
            event.ignore()
            return
        if self._confirm_discard():
            event.accept()
        else:
            event.ignore()

    # ── Tab: General ──────────────────────────────────────────────────

    def _make_general_tab(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setSpacing(_SECTION_SPACING)
        outer.setContentsMargins(*_TAB_MARGINS)

        # ── Language & App ────────────────────────────────────────────
        grp_app, form_app = _make_group("Language & App")
        self._lang_combo = QComboBox()
        self._lang_combo.addItems(["en", "es", "fr", "de", "zh", "ja", "auto"])
        form_app.addRow("Language:", self._lang_combo)

        form_app.addRow("Stealth mode:", self._stealth_enabled_check)
        outer.addWidget(grp_app)

        # ── Keyboard shortcuts ────────────────────────────────────────
        grp_keys, form_keys = _make_group("Keyboard Shortcuts")

        self._hotkey_toggle = QLineEdit()
        form_keys.addRow("Toggle recording:", self._hotkey_toggle)

        self._hotkey_window = QLineEdit()
        form_keys.addRow("Toggle window:", self._hotkey_window)

        self._hotkey_ai = QLineEdit()
        form_keys.addRow("Generate AI response:", self._hotkey_ai)

        self._hotkey_copy = QLineEdit()
        form_keys.addRow("Copy response:", self._hotkey_copy)

        self._hotkey_clear = QLineEdit()
        form_keys.addRow("Clear transcript:", self._hotkey_clear)

        self._hotkey_dictation = QLineEdit()
        form_keys.addRow("Win+H dictation:", self._hotkey_dictation)

        self._hotkey_screenshot_email = QLineEdit()
        form_keys.addRow("Screenshot-to-email:", self._hotkey_screenshot_email)

        self._hotkey_quit = QLineEdit()
        form_keys.addRow("Quit app:", self._hotkey_quit)

        outer.addWidget(grp_keys)

        # ── Screenshot Email ──────────────────────────────────────────
        grp_email, form_email = _make_group("Screenshot Email")

        self._screenshot_email_enabled = QCheckBox(
            "Enable desktop screenshot capture and Gmail delivery"
        )
        form_email.addRow(self._screenshot_email_enabled)

        self._screenshot_email_recipient = QLineEdit()
        form_email.addRow("Recipient:", self._screenshot_email_recipient)

        self._screenshot_email_subject = QLineEdit()
        form_email.addRow("Subject:", self._screenshot_email_subject)

        self._screenshot_email_message = QTextEdit()
        self._screenshot_email_message.setFixedHeight(60)
        form_email.addRow("Message:", self._screenshot_email_message)

        self._screenshot_oauth_credentials = QLineEdit()
        self._screenshot_oauth_credentials.setPlaceholderText(
            "Path to downloaded Gmail OAuth desktop client JSON"
        )
        form_email.addRow("OAuth JSON:", self._screenshot_oauth_credentials)

        outer.addWidget(grp_email)

        # ── Dictation ─────────────────────────────────────────────────
        grp_dict, form_dict = _make_group("Dictation")

        self._dictation_enabled = QCheckBox("Enable Win+H dictation capture")
        form_dict.addRow(self._dictation_enabled)

        self._dictation_idle_spin = QSpinBox()
        self._dictation_idle_spin.setRange(300, 5000)
        self._dictation_idle_spin.setSingleStep(100)
        self._dictation_idle_spin.setSuffix(" ms")
        form_dict.addRow("Commit idle:", self._dictation_idle_spin)

        outer.addWidget(grp_dict)

        outer.addStretch()
        return _scrollable(page)

    # ── Tab: Audio & Transcription ────────────────────────────────────

    def _make_audio_tab(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setSpacing(_SECTION_SPACING)
        outer.setContentsMargins(*_TAB_MARGINS)

        # ── Input Devices ─────────────────────────────────────────────
        grp_dev, form_dev = _make_group("Input Devices")

        self._input_combo = QComboBox()
        self._refresh_input_devices()
        btn_refresh = QPushButton("↻ Refresh")
        btn_refresh.setFixedWidth(80)
        btn_refresh.clicked.connect(self._refresh_input_devices)
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self._input_combo)
        rl.addWidget(btn_refresh)
        form_dev.addRow("Microphone:", row)

        self._loopback_combo = QComboBox()
        self._refresh_loopback_devices()
        btn_lb = QPushButton("↻ Refresh")
        btn_lb.setFixedWidth(80)
        btn_lb.clicked.connect(self._refresh_loopback_devices)
        row2 = QWidget()
        rl2 = QHBoxLayout(row2)
        rl2.setContentsMargins(0, 0, 0, 0)
        rl2.addWidget(self._loopback_combo)
        rl2.addWidget(btn_lb)
        form_dev.addRow("System audio (loopback):", row2)

        outer.addWidget(grp_dev)

        # ── Whisper Model ─────────────────────────────────────────────
        grp_model, form_model = _make_group("Transcription Model")

        self._model_combo = QComboBox()
        self._model_combo.addItems(
            ["tiny.en", "base.en", "small.en", "medium.en", "large-v3"]
        )
        form_model.addRow("Whisper model:", self._model_combo)

        self._compute_combo = QComboBox()
        self._compute_combo.addItems(["int8", "float16", "float32"])
        form_model.addRow("Compute type:", self._compute_combo)

        self._beam_size_spin = QSpinBox()
        self._beam_size_spin.setRange(1, 10)
        self._beam_size_spin.setValue(5)
        form_model.addRow("Beam size:", self._beam_size_spin)

        self._remote_fallback_check = QCheckBox(
            "Use cloud transcription while local model loads/fails"
        )
        form_model.addRow("Cloud fallback:", self._remote_fallback_check)

        outer.addWidget(grp_model)

        outer.addStretch()
        return _scrollable(page)

    # ── Tab: AI ───────────────────────────────────────────────────────

    def _make_ai_tab(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setSpacing(_SECTION_SPACING)
        outer.setContentsMargins(*_TAB_MARGINS)

        # ── Provider & Keys ───────────────────────────────────────────
        grp_prov, form_prov = _make_group("Provider & API Keys")

        self._backend_combo = QComboBox()
        backend_options = ["groq"]
        if self._expose_openai_provider:
            backend_options.append("openai")
        self._backend_combo.addItems(backend_options)
        self._backend_combo.setEnabled(True)
        form_prov.addRow("Backend:", self._backend_combo)

        # Groq key
        self._groq_api_key_edit = QLineEdit()
        self._groq_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._groq_api_key_edit.setPlaceholderText("Get a free key at console.groq.com")
        self._groq_key_toggle = QPushButton("👁")
        self._groq_key_toggle.setFixedSize(28, 28)
        self._groq_key_toggle.setCheckable(True)
        self._groq_key_toggle.setStyleSheet("QPushButton { background: transparent; border: none; }")
        self._groq_key_toggle.toggled.connect(
            lambda checked: self._groq_api_key_edit.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )
        groq_key_row = QWidget()
        groq_key_layout = QHBoxLayout(groq_key_row)
        groq_key_layout.setContentsMargins(0, 0, 0, 0)
        groq_key_layout.addWidget(self._groq_api_key_edit)
        groq_key_layout.addWidget(self._groq_key_toggle)
        form_prov.addRow("Groq API key:", groq_key_row)

        self._groq_model_combo = QComboBox()
        self._groq_model_combo.addItems(
            [
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "qwen/qwen3.8-27b",
                "qwen/qwen3.6-27b",
            ]
        )
        form_prov.addRow("Groq model:", self._groq_model_combo)

        # OpenAI key (only when exposed)
        self._openai_api_key_edit = QLineEdit()
        self._openai_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._openai_api_key_edit.setPlaceholderText(
            "Get your key at platform.openai.com"
        )
        self._openai_key_toggle = QPushButton("👁")
        self._openai_key_toggle.setFixedSize(28, 28)
        self._openai_key_toggle.setCheckable(True)
        self._openai_key_toggle.setStyleSheet("QPushButton { background: transparent; border: none; }")
        self._openai_key_toggle.toggled.connect(
            lambda checked: self._openai_api_key_edit.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )

        self._openai_model_combo = QComboBox()
        self._openai_model_combo.addItems(["gpt-5-mini", "gpt-5-nano", "gpt-5.4-nano"])

        if self._expose_openai_provider:
            openai_key_row = QWidget()
            openai_key_layout = QHBoxLayout(openai_key_row)
            openai_key_layout.setContentsMargins(0, 0, 0, 0)
            openai_key_layout.addWidget(self._openai_api_key_edit)
            openai_key_layout.addWidget(self._openai_key_toggle)
            form_prov.addRow("OpenAI API key:", openai_key_row)
            form_prov.addRow("OpenAI model:", self._openai_model_combo)

        self._provider_status = QLabel("Not tested")
        self._provider_status.setStyleSheet("color: #8b949e; font-size: 9pt;")
        self._test_connection_btn = QPushButton("Test Connection")
        self._test_connection_btn.clicked.connect(self._test_provider_connection)
        connection_row = QWidget()
        connection_layout = QHBoxLayout(connection_row)
        connection_layout.setContentsMargins(0, 0, 0, 0)
        connection_layout.addWidget(self._provider_status)
        connection_layout.addStretch()
        connection_layout.addWidget(self._test_connection_btn)
        form_prov.addRow("Connection:", connection_row)
        self._backend_combo.currentIndexChanged.connect(self._update_provider_status)
        self._groq_api_key_edit.textChanged.connect(self._update_provider_status)
        self._openai_api_key_edit.textChanged.connect(self._update_provider_status)

        outer.addWidget(grp_prov)

        # ── Generation ────────────────────────────────────────────────
        grp_gen, form_gen = _make_group("Generation")

        self._trigger_combo = QComboBox()
        self._trigger_combo.addItems(["auto", "manual", "continuous"])
        form_gen.addRow("Trigger mode:", self._trigger_combo)

        self._temp_slider = QSlider(Qt.Orientation.Horizontal)
        self._temp_slider.setRange(0, 100)
        self._temp_slider.setValue(70)
        self._temp_label = QLabel("0.7")
        self._temp_slider.valueChanged.connect(
            lambda v: self._temp_label.setText(f"{v / 100:.1f}")
        )
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self._temp_slider)
        rl.addWidget(self._temp_label)
        form_gen.addRow("Temperature:", row)

        self._system_prompt = QTextEdit()
        self._system_prompt.setFixedHeight(100)
        form_gen.addRow("System prompt:", self._system_prompt)

        self._session_ctx = QLineEdit()
        self._session_ctx.setPlaceholderText(
            "e.g. Python developer interview at Google"
        )
        form_gen.addRow("Session context:", self._session_ctx)

        self._resume_context_enabled = QCheckBox("Use uploaded resume as context for resume-related questions")
        self._resume_context_enabled.setChecked(True)
        form_gen.addRow("Resume context:", self._resume_context_enabled)

        outer.addWidget(grp_gen)

        outer.addStretch()
        return _scrollable(page)

    # ── Tab: Resume ───────────────────────────────────────────────────

    def _make_resume_tab(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setSpacing(_SECTION_SPACING)
        outer.setContentsMargins(*_TAB_MARGINS)

        # ── Profile info ──────────────────────────────────────────────
        grp_profile, form_profile = _make_group("Profile Information")

        self._profile_person_name = QLineEdit()
        self._profile_person_name.setPlaceholderText("e.g. Jane Doe")
        form_profile.addRow("Person name:", self._profile_person_name)

        self._profile_target_role = QLineEdit()
        self._profile_target_role.setPlaceholderText("e.g. Senior Data Engineer")
        form_profile.addRow("Target role:", self._profile_target_role)

        self._profile_experience = QLineEdit()
        self._profile_experience.setPlaceholderText("e.g. 7 years")
        form_profile.addRow("Experience:", self._profile_experience)

        outer.addWidget(grp_profile)

        # ── Upload & manage ───────────────────────────────────────────
        grp_upload, _ = _make_group("Resume Document")
        upload_vbox = QVBoxLayout()
        upload_vbox.setSpacing(10)

        detail = QLabel(
            "Supported formats: PDF, DOCX, TXT. Resume data is extracted into a structured "
            "active profile used for transcript normalization and personalized interview answers."
        )
        detail.setWordWrap(True)
        detail.setStyleSheet("color: #8b949e; font-size: 10pt;")
        upload_vbox.addWidget(detail)

        self._resume_status_label = QLabel("")
        self._resume_status_label.setWordWrap(True)
        self._resume_status_label.setStyleSheet(
            "background-color: rgba(88, 166, 255, 0.08);"
            "border: 1px solid rgba(88, 166, 255, 0.35);"
            "border-radius: 6px;"
            "padding: 8px;"
            "color: #dce7ff;"
        )
        upload_vbox.addWidget(self._resume_status_label)

        self._resume_message_label = QLabel("")
        self._resume_message_label.setWordWrap(True)
        self._resume_message_label.setStyleSheet("color: #8b949e;")
        upload_vbox.addWidget(self._resume_message_label)

        button_row = QHBoxLayout()
        self._resume_upload_btn = QPushButton("Upload / Replace")
        self._resume_upload_btn.clicked.connect(self._on_resume_upload_clicked)
        button_row.addWidget(self._resume_upload_btn)

        self._resume_remove_btn = QPushButton("Remove")
        self._resume_remove_btn.clicked.connect(self._on_resume_remove_clicked)
        button_row.addWidget(self._resume_remove_btn)
        button_row.addStretch()
        upload_vbox.addLayout(button_row)

        # Replace the QFormLayout from _make_group with our custom layout
        grp_upload.layout().deleteLater()
        grp_upload.setLayout(upload_vbox)
        outer.addWidget(grp_upload)

        # ── Extracted context ─────────────────────────────────────────
        grp_ctx, _ = _make_group("Extracted Context")
        ctx_vbox = QVBoxLayout()
        ctx_vbox.setSpacing(8)

        context_label = QLabel("Review the extracted context before using it in interview answers:")
        context_label.setWordWrap(True)
        context_label.setStyleSheet("color: #8b949e; font-size: 10pt;")
        ctx_vbox.addWidget(context_label)

        self._resume_context_edit = QTextEdit()
        self._resume_context_edit.setPlaceholderText("Extracted resume context will appear here")
        self._resume_context_edit.setMinimumHeight(140)
        ctx_vbox.addWidget(self._resume_context_edit)

        grp_ctx.layout().deleteLater()
        grp_ctx.setLayout(ctx_vbox)
        outer.addWidget(grp_ctx)

        outer.addStretch()

        self.set_resume_status(self._resume_status)
        return _scrollable(page)

    # ── Tab: Appearance ───────────────────────────────────────────────

    def _make_appearance_tab(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setSpacing(_SECTION_SPACING)
        outer.setContentsMargins(*_TAB_MARGINS)

        # ── Window ────────────────────────────────────────────────────
        grp_win, form_win = _make_group("Window")

        self._opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._opacity_slider.setRange(30, 100)
        self._opacity_slider.setValue(95)
        self._opacity_label = QLabel("95%")
        self._opacity_slider.valueChanged.connect(
            lambda v: self._opacity_label.setText(f"{v}%")
        )
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self._opacity_slider)
        rl.addWidget(self._opacity_label)
        form_win.addRow("Opacity:", row)

        self._width_spin = QSpinBox()
        self._width_spin.setRange(300, 1200)
        self._width_spin.setValue(420)
        form_win.addRow("Window width:", self._width_spin)

        self._height_spin = QSpinBox()
        self._height_spin.setRange(300, 1200)
        self._height_spin.setValue(650)
        form_win.addRow("Window height:", self._height_spin)

        outer.addWidget(grp_win)

        # ── Typography ────────────────────────────────────────────────
        grp_type, form_type = _make_group("Typography")

        self._font_spin = QSpinBox()
        self._font_spin.setRange(8, 20)
        self._font_spin.setValue(11)
        form_type.addRow("Font size:", self._font_spin)

        outer.addWidget(grp_type)

        # ── Teleprompter ──────────────────────────────────────────────
        grp_tp, form_tp = _make_group("Teleprompter")
        self._tp_font_spin = QSpinBox()
        self._tp_font_spin.setRange(16, 40)
        form_tp.addRow("Reading font size:", self._tp_font_spin)
        self._tp_speed_spin = QDoubleSpinBox()
        self._tp_speed_spin.setRange(0.5, 5.0)
        self._tp_speed_spin.setSingleStep(0.25)
        self._tp_speed_spin.setSuffix("×")
        form_tp.addRow("Scroll speed:", self._tp_speed_spin)
        self._tp_line_spacing_spin = QDoubleSpinBox()
        self._tp_line_spacing_spin.setRange(1.0, 2.5)
        self._tp_line_spacing_spin.setSingleStep(0.1)
        self._tp_line_spacing_spin.setSuffix("×")
        form_tp.addRow("Line spacing:", self._tp_line_spacing_spin)
        self._tp_width_combo = QComboBox()
        self._tp_width_combo.addItems(["comfortable", "wide", "full"])
        form_tp.addRow("Reading width:", self._tp_width_combo)
        outer.addWidget(grp_tp)

        grp_preview, _ = _make_group("Live Preview")
        preview_layout = QVBoxLayout()
        preview_layout.setContentsMargins(14, 14, 14, 14)
        preview_layout.setSpacing(8)
        self._appearance_preview = QWidget()
        self._appearance_preview.setStyleSheet(
            "background: #101820; border: 1px solid #344454; border-radius: 8px; color: #e6edf3;"
        )
        self._appearance_preview_effect = QGraphicsOpacityEffect(self._appearance_preview)
        self._appearance_preview.setGraphicsEffect(self._appearance_preview_effect)
        preview_card_layout = QVBoxLayout(self._appearance_preview)
        preview_card_layout.setContentsMargins(14, 12, 14, 12)
        self._preview_heading = QLabel("Sample response")
        self._preview_heading.setStyleSheet("font-weight: 700; color: #79c0ff; border: 0; background: transparent;")
        self._preview_body = QLabel(
            "I would start by clarifying the goal, then explain the tradeoffs and how I would measure the result."
        )
        self._preview_body.setWordWrap(True)
        self._preview_body.setStyleSheet("border: 0; background: transparent;")
        self._preview_tp_body = QLabel(
            "Teleprompter reading view\nKeep the answer clear, concise, and easy to follow while speaking."
        )
        self._preview_tp_body.setWordWrap(True)
        self._preview_tp_body.setStyleSheet(
            "color: #e6edf3; border-top: 1px solid #344454; padding-top: 8px; background: transparent;"
        )
        preview_card_layout.addWidget(self._preview_heading)
        preview_card_layout.addWidget(self._preview_body)
        preview_card_layout.addWidget(self._preview_tp_body)
        preview_layout.addWidget(self._appearance_preview)
        preview_note = QLabel("Opacity, response text size, and teleprompter reading preferences update here as you edit.")
        preview_note.setWordWrap(True)
        preview_note.setStyleSheet("color: #8b949e; font-size: 9pt;")
        preview_layout.addWidget(preview_note)
        grp_preview.setLayout(preview_layout)
        outer.addWidget(grp_preview)
        for signal in (
            self._opacity_slider.valueChanged,
            self._font_spin.valueChanged,
            self._tp_font_spin.valueChanged,
            self._tp_speed_spin.valueChanged,
            self._tp_line_spacing_spin.valueChanged,
            self._tp_width_combo.currentIndexChanged,
        ):
            signal.connect(self._update_appearance_preview)

        outer.addStretch()
        return _scrollable(page)

    def _update_appearance_preview(self, *_args) -> None:
        if not hasattr(self, "_appearance_preview"):
            return
        self._appearance_preview_effect.setOpacity(self._opacity_slider.value() / 100.0)
        self._preview_body.setStyleSheet(
            f"font-size: {self._font_spin.value()}pt; border: 0; background: transparent;"
        )
        tp_width = {"comfortable": 440, "wide": 620, "full": 900}.get(
            self._tp_width_combo.currentText(), 440
        )
        self._preview_tp_body.setMaximumWidth(tp_width)
        self._preview_tp_body.setStyleSheet(
            f"color: #e6edf3; font-size: {self._tp_font_spin.value()}pt; "
            "border-top: 1px solid #344454; padding-top: 8px; background: transparent;"
        )
        self._preview_heading.setText(
            f"Teleprompter preview · {self._tp_font_spin.value()} pt · "
            f"{self._tp_speed_spin.value():g}× speed · "
            f"{self._tp_line_spacing_spin.value():g}× spacing · {self._tp_width_combo.currentText()} width"
        )

    def _current_ai_config(self) -> dict:
        config = copy.deepcopy(self._config.get("ai", {}))
        backend = self._backend_combo.currentText() or "groq"
        config["backend"] = backend
        config["main_backend"] = backend
        config["groq_api_key"] = self._groq_api_key_edit.text().strip()
        config["groq_model"] = self._groq_model_combo.currentText()
        if self._expose_openai_provider:
            config["openai_api_key"] = self._openai_api_key_edit.text().strip()
            config["openai_model"] = self._openai_model_combo.currentText()
        return config

    def _update_provider_status(self, *_args) -> None:
        backend = self._backend_combo.currentText() or "groq"
        api_key = (
            self._openai_api_key_edit.text().strip()
            if backend == "openai" else self._groq_api_key_edit.text().strip()
        )
        if not api_key:
            self._provider_status.setText("Missing API key")
            self._provider_status.setStyleSheet("color: #f85149; font-size: 9pt;")
        else:
            self._provider_status.setText("Ready to test")
            self._provider_status.setStyleSheet("color: #d29922; font-size: 9pt;")

    def _test_provider_connection(self) -> None:
        if getattr(self, "_api_worker", None) and self._api_worker.isRunning():
            return
        config = self._current_ai_config()
        self._provider_status.setText("Connecting…")
        self._provider_status.setStyleSheet("color: #d29922; font-size: 9pt;")
        self._test_connection_btn.setEnabled(False)
        self._api_worker = ApiConnectivityWorker(config, parent=self)
        self._api_worker.result_ready.connect(self._on_provider_test_result)
        self._api_worker.finished.connect(self._on_provider_test_finished)
        self._save_button.setEnabled(False)
        self._cancel_button.setEnabled(False)
        self._api_worker.start()

    def _on_provider_test_finished(self) -> None:
        self._test_connection_btn.setEnabled(True)
        self._save_button.setEnabled(True)
        self._cancel_button.setEnabled(True)

    def _on_provider_test_result(self, success: bool, backend: str, message: str) -> None:
        state = "Connected" if success else "Connection failed"
        self._provider_status.setText(f"{state} · {backend.title()}: {message[:120]}")
        color = "#3fb950" if success else "#f85149"
        self._provider_status.setStyleSheet(f"color: {color}; font-size: 9pt;")
        self._provider_status.setToolTip(message)

    # ── Tab: Browser Input ────────────────────────────────────────────

    def _make_browser_input_tab(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setSpacing(_SECTION_SPACING)
        outer.setContentsMargins(*_TAB_MARGINS)

        # ── Connection ────────────────────────────────────────────────
        grp_conn, form_conn = _make_group("Connection")

        self._bb_enabled_check = QCheckBox("Enable remote Browser Input panel")
        form_conn.addRow(self._bb_enabled_check)

        self._bb_supabase_url_edit = QLineEdit()
        self._bb_supabase_url_edit.setPlaceholderText("https://<project-ref>.supabase.co")
        form_conn.addRow("Supabase URL:", self._bb_supabase_url_edit)

        self._bb_publishable_key_edit = QLineEdit()
        self._bb_publishable_key_edit.setPlaceholderText("sb_publishable_... or anon key")
        form_conn.addRow("Client API Key:", self._bb_publishable_key_edit)

        key_note = QLabel(
            "Use the public client/anon key only — never enter the service_role key."
        )
        key_note.setStyleSheet("color: #8b949e; font-size: 10pt;")
        key_note.setWordWrap(True)
        form_conn.addRow("", key_note)

        outer.addWidget(grp_conn)

        # ── Sender ────────────────────────────────────────────────────
        grp_sender, form_sender = _make_group("Sender App")

        self._bb_sender_url_edit = QLineEdit()
        self._bb_sender_url_edit.setPlaceholderText("https://your-sender-app.netlify.app")
        form_sender.addRow("Sender Webpage URL:", self._bb_sender_url_edit)

        self._bb_max_messages_spin = QSpinBox()
        self._bb_max_messages_spin.setRange(10, 1000)
        form_sender.addRow("Max in-memory messages:", self._bb_max_messages_spin)

        outer.addWidget(grp_sender)

        outer.addStretch()
        return _scrollable(page)

    # ── Tab: About ────────────────────────────────────────────────────

    def _make_about_tab(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setSpacing(_SECTION_SPACING)
        outer.setContentsMargins(*_TAB_MARGINS)

        grp_about, _ = _make_group("GhostMic")
        about_vbox = QVBoxLayout()
        about_vbox.setSpacing(10)

        title = QLabel("<b>GhostMic</b> — Real-time AI meeting assistant")
        about_vbox.addWidget(title)

        about_vbox.addWidget(QLabel("Version 1.0.0"))

        link = QLabel(
            '<a href="https://github.com/sindhub2025/Interview-Tool" '
            'style="color: #58a6ff;">GitHub Repository</a>'
        )
        link.setOpenExternalLinks(True)
        about_vbox.addWidget(link)

        desc = QLabel(
            "Invisible to screen-capture (WDA_EXCLUDEFROMCAPTURE).\n"
            "Your conversations are processed locally or via your own API keys."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #8b949e;")
        about_vbox.addWidget(desc)

        about_vbox.addStretch()

        grp_about.layout().deleteLater()
        grp_about.setLayout(about_vbox)
        outer.addWidget(grp_about)

        outer.addStretch()
        return _scrollable(page)

    # ------------------------------------------------------------------
    # Load / Save
    # ------------------------------------------------------------------

    def _load_values(self) -> None:
        ai = self._config.get("ai", {})
        audio = self._config.get("audio", {})
        transcription = self._config.get("transcription", {})
        ui = self._config.get("ui", {})
        hotkeys = self._config.get("hotkeys", {})
        screenshot_email = self._config.get("screenshot_email", {})

        # General
        lang = transcription.get("language", "en")
        idx = self._lang_combo.findText(lang)
        if idx >= 0:
            self._lang_combo.setCurrentIndex(idx)
        self._hotkey_toggle.setText(hotkeys.get("toggle_recording", "ctrl+shift+g"))
        self._hotkey_window.setText(hotkeys.get("toggle_window", "ctrl+shift+a"))
        self._hotkey_ai.setText(hotkeys.get("generate_response", "ctrl+g"))
        self._hotkey_copy.setText(hotkeys.get("copy_response", "ctrl+shift+c"))
        self._hotkey_clear.setText(hotkeys.get("clear_transcript", "ctrl+shift+x"))
        self._hotkey_dictation.setText(hotkeys.get("win_h_dictation", "win+h"))
        self._hotkey_screenshot_email.setText(
            hotkeys.get("screenshot_email", "ctrl+shift+z")
        )
        self._hotkey_quit.setText(hotkeys.get("quit_app", "ctrl+shift+q"))
        self._screenshot_email_enabled.setChecked(
            bool(screenshot_email.get("enabled", False))
        )
        self._screenshot_email_recipient.setText(
            str(screenshot_email.get("recipient", ""))
        )
        self._screenshot_email_subject.setText(
            str(screenshot_email.get("subject", "Desktop screenshot"))
        )
        self._screenshot_email_message.setPlainText(
            str(
                screenshot_email.get(
                    "message",
                    "Desktop screenshot attached.",
                )
            )
        )
        self._screenshot_oauth_credentials.setText(
            str(screenshot_email.get("oauth_credentials_file", ""))
        )

        dictation = self._config.get("dictation", {})
        self._dictation_enabled.setChecked(bool(dictation.get("enabled", True)))
        self._dictation_idle_spin.setValue(int(dictation.get("commit_idle_ms", 1200)))

        # Audio
        input_device = audio.get("input_device", None)
        loopback_device = audio.get("loopback_device", None)
        input_idx = self._input_combo.findData(input_device)
        if input_idx >= 0:
            self._input_combo.setCurrentIndex(input_idx)
        loopback_idx = self._loopback_combo.findData(loopback_device)
        if loopback_idx >= 0:
            self._loopback_combo.setCurrentIndex(loopback_idx)

        model_size = transcription.get("model_size", "base.en")
        m_idx = self._model_combo.findText(model_size)
        if m_idx >= 0:
            self._model_combo.setCurrentIndex(m_idx)
        compute = transcription.get("compute_type", "int8")
        c_idx = self._compute_combo.findText(compute)
        if c_idx >= 0:
            self._compute_combo.setCurrentIndex(c_idx)
        self._beam_size_spin.setValue(int(transcription.get("beam_size", 5)))
        self._remote_fallback_check.setChecked(
            bool(transcription.get("remote_fallback", True))
        )

        # AI
        backend = ai.get("main_backend") or ai.get("backend", "groq")
        if self._backend_combo.findText(backend) < 0:
            backend = "groq"
        b_idx = self._backend_combo.findText(backend)
        if b_idx >= 0:
            self._backend_combo.setCurrentIndex(b_idx)

        self._openai_api_key_edit.setText(ai.get("openai_api_key", ""))
        openai_model = ai.get("openai_model", "gpt-5-mini")
        openai_model_idx = self._openai_model_combo.findText(openai_model)
        if openai_model_idx >= 0:
            self._openai_model_combo.setCurrentIndex(openai_model_idx)

        self._groq_api_key_edit.setText(ai.get("groq_api_key", ""))
        gm = ai.get("groq_model", "openai/gpt-oss-120b")
        gm_idx = self._groq_model_combo.findText(gm)
        if gm_idx >= 0:
            self._groq_model_combo.setCurrentIndex(gm_idx)

        trigger = ai.get("trigger_mode", "auto")
        t_idx = self._trigger_combo.findText(trigger)
        if t_idx >= 0:
            self._trigger_combo.setCurrentIndex(t_idx)
        self._temp_slider.setValue(int(ai.get("temperature", 0.7) * 100))
        from ghostmic.core.ai_engine import DEFAULT_SYSTEM_PROMPT
        self._system_prompt.setPlainText(
            ai.get("system_prompt", DEFAULT_SYSTEM_PROMPT)
        )
        self._session_ctx.setText(ai.get("session_context", ""))
        self._resume_context_enabled.setChecked(bool(ai.get("resume_context_enabled", True)))

        # Appearance
        self._opacity_slider.setValue(int(ui.get("opacity", 0.95) * 100))
        self._font_spin.setValue(ui.get("font_size", 11))
        self._width_spin.setValue(ui.get("window_width", 420))
        self._height_spin.setValue(ui.get("window_height", 650))
        self._stealth_enabled_check.setChecked(bool(ui.get("stealth_enabled", True)))
        teleprompter = ui.get("teleprompter", {})
        self._tp_font_spin.setValue(int(teleprompter.get("font_size", 24)))
        self._tp_speed_spin.setValue(float(teleprompter.get("scroll_speed", 2.0)))
        self._tp_line_spacing_spin.setValue(float(teleprompter.get("line_spacing", 1.45)))
        tp_width = str(teleprompter.get("reading_width", "comfortable"))
        tp_width_idx = self._tp_width_combo.findText(tp_width)
        if tp_width_idx >= 0:
            self._tp_width_combo.setCurrentIndex(tp_width_idx)
        self._update_appearance_preview()
        self._update_provider_status()

        # Browser Input
        bb = self._config.get("browser_bridge", {})
        self._bb_enabled_check.setChecked(bool(bb.get("enabled", True)))
        self._bb_supabase_url_edit.setText(str(bb.get("supabase_url", "")))
        self._bb_publishable_key_edit.setText(str(bb.get("publishable_key", "")))
        self._bb_sender_url_edit.setText(str(bb.get("sender_url", "")))
        self._bb_max_messages_spin.setValue(int(bb.get("max_messages", 100)))

    def _save(self) -> None:
        cfg = copy.deepcopy(self._config)

        # General / hotkeys
        cfg.setdefault("hotkeys", {})
        cfg["hotkeys"]["toggle_recording"] = self._hotkey_toggle.text()
        cfg["hotkeys"]["toggle_window"] = (
            self._hotkey_window.text().strip().lower() or "ctrl+shift+a"
        )
        cfg["hotkeys"]["generate_response"] = self._hotkey_ai.text()
        cfg["hotkeys"]["copy_response"] = self._hotkey_copy.text()
        cfg["hotkeys"]["clear_transcript"] = self._hotkey_clear.text()
        cfg["hotkeys"]["win_h_dictation"] = self._hotkey_dictation.text()
        cfg["hotkeys"]["screenshot_email"] = (
            self._hotkey_screenshot_email.text().strip().lower()
            or "ctrl+shift+z"
        )
        cfg["hotkeys"]["quit_app"] = (
            self._hotkey_quit.text().strip().lower() or "ctrl+shift+q"
        )

        recipient = self._screenshot_email_recipient.text().strip()
        if recipient and (
            "@" not in recipient
            or "." not in recipient.rsplit("@", 1)[-1]
        ):
            recipient = ""
        cfg.setdefault("screenshot_email", {})
        cfg["screenshot_email"]["enabled"] = (
            self._screenshot_email_enabled.isChecked()
        )
        cfg["screenshot_email"]["recipient"] = recipient
        cfg["screenshot_email"]["subject"] = (
            self._screenshot_email_subject.text().strip()
            or "Desktop screenshot"
        )
        cfg["screenshot_email"]["message"] = (
            self._screenshot_email_message.toPlainText().strip()
            or "Desktop screenshot attached."
        )
        cfg["screenshot_email"]["oauth_credentials_file"] = (
            self._screenshot_oauth_credentials.text().strip()
        )

        cfg.setdefault("dictation", {})
        cfg["dictation"]["enabled"] = self._dictation_enabled.isChecked()
        cfg["dictation"]["commit_idle_ms"] = self._dictation_idle_spin.value()

        # Transcription
        cfg.setdefault("transcription", {})
        cfg["transcription"]["language"] = self._lang_combo.currentText()
        cfg["transcription"]["model_size"] = self._model_combo.currentText()
        cfg["transcription"]["compute_type"] = self._compute_combo.currentText()
        cfg["transcription"]["beam_size"] = int(self._beam_size_spin.value())
        cfg["transcription"]["remote_fallback"] = bool(
            self._remote_fallback_check.isChecked()
        )

        cfg.setdefault("audio", {})
        cfg["audio"]["input_device"] = self._input_combo.currentData()
        cfg["audio"]["loopback_device"] = self._loopback_combo.currentData()

        # AI
        cfg.setdefault("ai", {})
        cfg["ai"]["expose_openai_provider"] = self._expose_openai_provider

        selected_backend = self._backend_combo.currentText() or "groq"
        cfg["ai"]["backend"] = selected_backend
        cfg["ai"]["main_backend"] = selected_backend
        if not self._expose_openai_provider:
            cfg["ai"]["fallback_backend"] = selected_backend
            cfg["ai"]["enable_fallback"] = False

        if self._expose_openai_provider:
            cfg["ai"]["openai_api_key"] = self._openai_api_key_edit.text()
            cfg["ai"]["openai_model"] = self._openai_model_combo.currentText()

        cfg["ai"]["groq_api_key"] = self._groq_api_key_edit.text()
        cfg["ai"]["groq_model"] = self._groq_model_combo.currentText()
        cfg["ai"].pop("ollama_model", None)
        cfg["ai"].pop("ollama_url", None)
        cfg["ai"].pop("gemini_api_key", None)
        cfg["ai"].pop("gemini_model", None)
        cfg["ai"].pop("gemini_vision_model", None)
        cfg["ai"].pop("two_stage_enabled", None)
        cfg["ai"]["trigger_mode"] = self._trigger_combo.currentText()
        cfg["ai"]["temperature"] = self._temp_slider.value() / 100.0
        cfg["ai"]["system_prompt"] = self._system_prompt.toPlainText()
        cfg["ai"]["session_context"] = self._session_ctx.text()
        cfg["ai"]["resume_context_enabled"] = self._resume_context_enabled.isChecked()

        self.resume_context_saved.emit(self._resume_context_edit.toPlainText())

        # Appearance / UI
        cfg.setdefault("ui", {})
        cfg["ui"]["opacity"] = self._opacity_slider.value() / 100.0
        cfg["ui"]["font_size"] = self._font_spin.value()
        cfg["ui"]["window_width"] = self._width_spin.value()
        cfg["ui"]["window_height"] = self._height_spin.value()
        cfg["ui"]["stealth_enabled"] = self._stealth_enabled_check.isChecked()
        cfg["ui"]["teleprompter"] = {
            "font_size": self._tp_font_spin.value(),
            "scroll_speed": self._tp_speed_spin.value(),
            "line_spacing": self._tp_line_spacing_spin.value(),
            "reading_width": self._tp_width_combo.currentText(),
        }
        cfg["ui"]["last_settings_section"] = self._settings_stack.currentWidget().objectName() or next(
            (name for name, page in self._section_pages.items() if page is self._settings_stack.currentWidget()),
            "General",
        )

        # Browser Input
        cfg.setdefault("browser_bridge", {})
        cfg["browser_bridge"]["enabled"] = self._bb_enabled_check.isChecked()
        cfg["browser_bridge"]["supabase_url"] = self._bb_supabase_url_edit.text().strip()
        cfg["browser_bridge"]["publishable_key"] = self._bb_publishable_key_edit.text().strip()
        cfg["browser_bridge"]["sender_url"] = self._bb_sender_url_edit.text().strip()
        cfg["browser_bridge"]["max_messages"] = int(self._bb_max_messages_spin.value())

        self.settings_saved.emit(cfg)
        self._config = cfg
        self._set_dirty(False)
        self.accept()

    # ------------------------------------------------------------------
    # Device helpers
    # ------------------------------------------------------------------

    def _refresh_input_devices(self) -> None:
        self._input_combo.clear()
        self._input_combo.addItem("Default", None)
        try:
            from ghostmic.core.audio_capture import list_input_devices
            for dev in list_input_devices():
                self._input_combo.addItem(dev["name"], dev["index"])
        except Exception:  # pylint: disable=broad-except
            pass

    def _refresh_loopback_devices(self) -> None:
        self._loopback_combo.clear()
        self._loopback_combo.addItem("Default (WASAPI loopback)", None)
        try:
            from ghostmic.core.audio_capture import list_loopback_devices
            for dev in list_loopback_devices():
                self._loopback_combo.addItem(dev["name"], dev["index"])
        except Exception:  # pylint: disable=broad-except
            pass
    # Resume actions
    # ------------------------------------------------------------------

    def _on_resume_upload_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Resume",
            "",
            "Resume files (*.pdf *.docx *.txt);;All files (*.*)",
        )
        if not file_path:
            return
        self.set_resume_busy(True, "Processing resume…")
        self.resume_upload_requested.emit(file_path, self._active_profile_context())

    def _on_resume_remove_clicked(self) -> None:
        # Prevent duplicate clicks by entering a busy state before emitting the
        # `resume_remove_requested` signal. See `_on_resume_remove_clicked` and
        # the `resume_remove_requested` signal handler in `main.py` which must
        # clear this busy state when removal completes or fails.
        self.set_resume_busy(True, "Removing resume…")
        self.resume_remove_requested.emit()

    def set_resume_busy(self, busy: bool, message: str = "") -> None:
        # Remember previous busy state so we can clear processing messages only
        # when transitioning from busy -> not-busy (instead of inspecting
        # the label text for the word "Processing").
        prev_busy = getattr(self, "_resume_busy", False)
        self._resume_busy = busy

        self._resume_upload_btn.setEnabled(not busy)
        self._resume_remove_btn.setEnabled(not busy)

        if message:
            self._resume_message_label.setText(message)
            self._resume_message_label.setStyleSheet("color: #58a6ff;")
        # If we're leaving the busy state and there was no explicit message,
        # clear any previous processing message.
        elif not busy and prev_busy:
            self._resume_message_label.setText("")

    def set_resume_error(self, message: str) -> None:
        # Show the error message and ensure resume controls are re-enabled.
        # Call `set_resume_busy(False)` so callers don't need to remember to
        # clear the busy state after reporting an error.
        self._resume_message_label.setText(message)
        self._resume_message_label.setStyleSheet("color: #f85149;")
        self.set_resume_busy(False)

    def set_resume_status(self, status: Dict[str, Any], message: str = "") -> None:
        self._resume_status = dict(status or {})
        has_resume = bool(self._resume_status.get("has_resume", False))
        if has_resume:
            self._resume_context_edit.setPlainText(
                str(self._resume_status.get("resume_context", ""))
            )
            source_name = str(self._resume_status.get("source_file_name", "Uploaded resume"))
            person_name = str(self._resume_status.get("person_name", "")).strip()
            target_role = str(self._resume_status.get("target_role", "")).strip()
            experience = str(self._resume_status.get("experience", "")).strip()
            enrichment = str(self._resume_status.get("profile_enrichment_source", "")).strip()
            terms_count = int(self._resume_status.get("normalization_terms_count", 0) or 0)
            skills_count = int(self._resume_status.get("skills_count", 0) or 0)
            companies_count = int(self._resume_status.get("companies_count", 0) or 0)
            projects_count = int(self._resume_status.get("projects_count", 0) or 0)
            certifications_count = int(self._resume_status.get("certifications_count", 0) or 0)
            if person_name and not self._profile_person_name.text().strip():
                self._profile_person_name.setText(person_name)
            if target_role and not self._profile_target_role.text().strip():
                self._profile_target_role.setText(target_role)
            if experience and not self._profile_experience.text().strip():
                self._profile_experience.setText(experience)
            self._resume_status_label.setText(
                f"Active profile: {person_name or 'Unnamed'}"
                f"{f' | {target_role}' if target_role else ''}\n"
                f"Resume: {source_name} | Normalization terms: {terms_count}"
                f"{f' ({enrichment})' if enrichment else ''}\n"
                f"Skills: {skills_count} | Companies: {companies_count} | "
                f"Projects: {projects_count} | Certifications: {certifications_count}"
            )
        else:
            self._resume_context_edit.clear()
            self._resume_status_label.setText("No active profile.")

        self._resume_upload_btn.setEnabled(True)
        self._resume_remove_btn.setEnabled(has_resume)
        if message:
            self._resume_message_label.setText(message)
            self._resume_message_label.setStyleSheet("color: #3fb950;")

    def _active_profile_context(self) -> Dict[str, str]:
        return {
            "person_name": self._profile_person_name.text().strip(),
            "target_role": self._profile_target_role.text().strip(),
            "experience": self._profile_experience.text().strip(),
        }

    # ------------------------------------------------------------------
    # Stealth
    # ------------------------------------------------------------------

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
            stealth_enabled = bool(self._stealth_enabled_check.isChecked())
            if stealth_enabled:
                apply_stealth(hwnd)
            else:
                remove_stealth(hwnd)
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("SettingsDialog: could not apply stealth: %s", exc)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if sys.platform == "win32":
            from PyQt6.QtCore import QEvent
            if event.type() == QEvent.Type.WindowStateChange:
                QTimer.singleShot(100, self._apply_stealth)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(100, self._apply_stealth)
