from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMainWindow

from ghostmic.domain import TranscriptSegment
from ghostmic.ui.main_window import MainWindow


def _qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _NoResizeRatioMainWindow(MainWindow):
    def resizeEvent(self, event) -> None:
        QMainWindow.resizeEvent(self, event)


def _load_config() -> dict:
    config_path = Path(__file__).resolve().parents[1] / "ghostmic" / "config.json"
    return copy.deepcopy(json.loads(config_path.read_text(encoding="utf-8")))


@pytest.fixture(autouse=True)
def _close_main_windows_after_test():
    yield
    app = QApplication.instance()
    if app is None:
        return
    for widget in app.topLevelWidgets():
        if isinstance(widget, MainWindow):
            widget.close()
            widget.deleteLater()
    app.processEvents()


def test_splitter_proportions_are_applied_after_show() -> None:
    app = _qt_app()
    assert app is not None

    window = _NoResizeRatioMainWindow(_load_config())
    window.show()

    for _ in range(10):
        app.processEvents()

    transcript_height, ai_height = window._splitter.sizes()

    assert ai_height > transcript_height * 2



def test_splitter_proportions_are_reapplied_on_config_update() -> None:
    app = _qt_app()
    assert app is not None

    window = _NoResizeRatioMainWindow(_load_config())
    window.show()

    for _ in range(10):
        app.processEvents()

    window._splitter.setSizes([400, 400])

    updated_config = _load_config()
    updated_config["ui"]["window_width"] = 1100
    updated_config["ui"]["window_height"] = 900

    window.update_config(updated_config)

    for _ in range(10):
        app.processEvents()

    transcript_height, ai_height = window._splitter.sizes()

    assert ai_height > transcript_height * 2


def test_docked_mode_clears_the_main_window_background_style() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())

    window.show()
    for _ in range(10):
        app.processEvents()

    window.enter_dock_mode()
    for _ in range(10):
        app.processEvents()

    assert "QMainWindow { background-color: transparent; }" in window.styleSheet()
    assert "background-color: transparent" in window._root.styleSheet()
    assert window.geometry().width() == 120
    assert window.geometry().height() == 20


def test_pin_toggle_preserves_tool_window_flag() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())
    try:
        window._on_pin_toggled(False)
        assert window.windowFlags() & Qt.WindowType.Tool

        window._on_pin_toggled(True)
        assert window.windowFlags() & Qt.WindowType.Tool
    finally:
        window.close()


def test_speaker_question_layout_preserves_majority_height_for_ai_panel() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())
    window.show()
    for _ in range(10):
        app.processEvents()

    window._set_question_text(
        "Can you explain your ETL validation strategy in production and how you "
        "handle late-arriving source records?"
    )
    window._reveal_question_answer_area()
    QTest.qWait(500)
    for _ in range(10):
        app.processEvents()

    question_height, ai_height = window._splitter.sizes()
    total = max(1, question_height + ai_height)
    assert ai_height > question_height
    assert ai_height / total >= 0.70
    assert question_height <= 220


def test_follow_up_suggestions_are_limited_and_clickable() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())
    window.show()
    for _ in range(10):
        app.processEvents()

    window._set_question_text(
        "How do you validate data quality when ETL source schema changes in production?"
    )
    window._reveal_question_answer_area()
    window.set_question_follow_up_suggestions(
        [
            "Can you share a real production incident where this happened",
            "How would you prevent the same issue from recurring?",
            "What monitoring and alerts would you add?",
            "What monitoring and alerts would you add?",
            "How do you align this with release timelines?",
        ]
    )
    for _ in range(10):
        app.processEvents()

    emitted: list[str] = []
    window.suggested_follow_up_selected.connect(emitted.append)

    visible_buttons = [btn for btn in window._follow_up_buttons if btn.isVisible()]
    assert visible_buttons == []
    assert window._follow_up_collapsed is True
    assert window._follow_up_header is not None
    assert window._follow_up_header.text() == "Follow-up Questions (3)"
    window._follow_up_header.click()
    for _ in range(5):
        app.processEvents()
    visible_buttons = [btn for btn in window._follow_up_buttons if btn.isVisible()]
    assert len(visible_buttons) == 3

    second_text = str(visible_buttons[1].property("suggestionText"))
    assert second_text.endswith("?")

    visible_buttons[1].click()
    for _ in range(5):
        app.processEvents()

    assert emitted == [second_text]
    assert window._follow_up_status_label is not None
    assert window._follow_up_header.text() == "Follow-up Questions (3) · Sent"
    window._follow_up_header.click()
    assert window._follow_up_container.isVisible() is False
    assert "Sent to AI" in window._follow_up_header.toolTip()
    window._follow_up_header.click()
    assert window._follow_up_buttons[1].isEnabled() is False


def test_main_question_panel_keeps_previous_questions_visible() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())
    window.show()
    for _ in range(10):
        app.processEvents()

    first_question = "How do you validate data quality in production?"
    second_question = "How do you handle schema drift across services?"
    window._set_question_text(first_question)
    window._reveal_question_answer_area()
    window._set_question_text(second_question)
    window.set_question_follow_up_suggestions(["What would you monitor next?"])
    for _ in range(10):
        app.processEvents()

    displayed_questions = window._question_text.toPlainText()
    assert first_question not in displayed_questions
    assert second_question in displayed_questions
    assert window._question_title_label.text() == "Recognized Question"
    assert window._question_history == [first_question]
    assert window._question_history_header.isVisible() is True
    window._question_history_header.click()
    assert first_question in window._question_history_display.toPlainText()
    assert window._follow_up_header is not None
    assert window._follow_up_header.isVisible() is True
    assert window._follow_up_container is not None
    assert window._follow_up_container.isVisible() is False


def test_follow_up_section_can_be_collapsed_and_reopened() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())
    window.show()
    for _ in range(10):
        app.processEvents()

    window._set_question_text("How do you validate data quality in production?")
    window._reveal_question_answer_area()
    window.set_question_follow_up_suggestions(["What would you monitor next?"])
    for _ in range(10):
        app.processEvents()

    assert window._follow_up_container is not None
    assert window._follow_up_container.isVisible() is False
    assert all(not button.isVisible() for button in window._follow_up_buttons)

    assert window._follow_up_header is not None
    window._follow_up_header.click()
    for _ in range(5):
        app.processEvents()

    assert window._follow_up_container.isVisible() is True
    window._follow_up_header.click()
    for _ in range(5):
        app.processEvents()

    assert window._follow_up_container.isVisible() is False
    window._follow_up_header.click()
    for _ in range(5):
        app.processEvents()

    assert window._follow_up_container.isVisible() is True


def test_active_question_replaces_raw_text_and_exposes_normalization_state() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())
    try:
        raw = "Wut is your data quality approach"
        normalized = "What is your approach to data quality?"
        segment = TranscriptSegment(text=raw, source="speaker")
        window.transcript_panel.add_segment(segment)
        assert window._question_text.toPlainText() == raw
        assert window._question_title_label.text() == "Recognized Question"
        assert window._question_status_label.text() == "Normalizing…"

        window.transcript_panel.set_segment_text(
            segment, normalized, update_primary=False, normalized=True
        )
        assert window._question_text.toPlainText() == normalized
        assert window._question_title_label.text() == "Normalized Question"
        assert window._question_status_label.text() == "Normalized"
        assert window._question_history == []
        window.set_question_follow_up_suggestions(["What would you monitor next?"])
        window._toggle_follow_up_visibility()
        assert window._follow_up_collapsed is False

        next_segment = TranscriptSegment(
            text="How would you monitor data quality?", source="speaker"
        )
        window.transcript_panel.add_segment(next_segment)
        assert window._question_text.toPlainText() == next_segment.text
        assert window._question_history == [raw]
        assert window._follow_up_collapsed is True
        assert window._follow_up_header.isVisible() is False

        window.set_current_question_text(
            next_segment.text,
            force=True,
            state="failed",
            raw_text=next_segment.text,
        )
        assert window._question_text.toPlainText() == next_segment.text
        assert window._question_title_label.text() == "Original Transcript"
        assert window._question_status_label.text() == "Normalization failed"
    finally:
        window.close()


def test_stale_normalization_cannot_replace_a_newer_active_question() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())
    window._set_question_text("What is the newer question?", force=True)
    window.set_current_question_text(
        "What was the older question?",
        force=True,
        state="normalized",
        raw_text="What was the older question?",
        expected_raw_text="What was the older question?",
    )
    assert window._question_text.toPlainText() == "What is the newer question?"
    window.close()


def test_long_question_wraps_without_horizontal_expansion() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())
    window.show()
    for _ in range(10):
        app.processEvents()

    window._set_question_text("What is your production validation strategy? " * 20)
    window._reveal_question_answer_area()
    window.set_question_follow_up_suggestions(
        [
            "Can you explain in detail how you would validate this strategy across multiple production regions and deployment stages?",
            "What tradeoffs would you consider when designing monitoring and alerting for this workflow?",
            "How would you test failure recovery and communicate the results to stakeholders?",
        ]
    )
    QTest.qWait(100)
    for _ in range(10):
        app.processEvents()

    assert window._question_text.horizontalScrollBar().maximum() == 0
    assert window._question_text.verticalScrollBar().maximum() > 0
    question_height, answer_height = window._splitter.sizes()
    assert question_height <= 180
    assert answer_height > question_height
    assert window.width() <= window._expanded_window_size.width()
    assert all(
        button.width() <= window._question_card.width()
        for button in window._follow_up_buttons
        if button.isVisible()
    )


def test_queued_normalized_questions_show_send_actions_and_respect_lock() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())
    window.show()
    for _ in range(10):
        app.processEvents()

    window.set_current_question_text("What is your ETL validation strategy?")
    window.set_question_lock_enabled(True)
    window.set_current_question_text("This should not override")

    assert window._question_text.toPlainText().strip() == "What is your ETL validation strategy?"

    window.set_queued_normalized_questions(
        [
            "How do you handle schema drift in production pipelines",
            "How do you tune retry backoff across dependent services?",
            "How do you validate data completeness after late arrivals?",
            "How do you monitor SLA breaches in production?",
            "How do you prioritize incidents in a live release?",
        ]
    )
    window._reveal_question_answer_area()
    assert window._queued_questions_header.isVisible() is True
    assert window._queued_questions_container.isVisible() is False
    window._queued_questions_header.click()
    QTest.qWait(300)
    for _ in range(10):
        app.processEvents()

    assert window._queued_questions_container is not None
    assert window._queued_questions_container.isVisible() is True
    assert window._queued_normalized_questions == [
        "How do you validate data completeness after late arrivals?",
        "How do you monitor SLA breaches in production?",
        "How do you prioritize incidents in a live release?",
    ]

    emitted: list[str] = []
    window.queued_question_send_requested.connect(emitted.append)

    visible_buttons = [
        btn
        for btn in window._queued_question_send_buttons
        if btn.parentWidget() is not None and btn.parentWidget().isVisible()
    ]
    assert len(visible_buttons) == 3

    visible_buttons[1].click()
    for _ in range(5):
        app.processEvents()

    assert emitted == [window._queued_normalized_questions[1]]


def test_pending_normalized_segments_render_as_questions() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())
    window.show()
    for _ in range(10):
        app.processEvents()

    window.set_normalized_segments(
        [
            {
                "segment_id": "segment-1",
                "normalized_text": "How do you validate data quality in production",
                "status": "pending",
            }
        ]
    )
    for _ in range(5):
        app.processEvents()

    assert window._queued_question_labels[0].text() == (
        "How do you validate data quality in production?"
    )
    assert window._queued_normalized_questions[0] == (
        "How do you validate data quality in production?"
    )


def test_sent_normalized_segments_are_hidden_from_queue() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())
    window.show()
    for _ in range(10):
        app.processEvents()

    window.set_normalized_segments(
        [
            {
                "segment_id": "segment-1",
                "normalized_text": "How do you validate data quality in production",
                "status": "sent",
            }
        ]
    )
    for _ in range(5):
        app.processEvents()

    assert window._queued_normalized_questions == []


def test_workspace_switch_preserves_session_content_and_recording_state() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())
    window.show()
    for _ in range(10):
        app.processEvents()

    window._set_question_text("How do you preserve state across workspace changes?")
    window._reveal_question_answer_area()
    window.ai_panel.finish_response("The response remains available.")
    window.controls.set_recording(True)
    QTest.qWait(350)

    window.set_workspace("teleprompter")
    assert window.active_workspace == "teleprompter"
    assert window.ai_panel.get_last_response_text() == (
        "The response remains available."
    )
    assert "preserve state" in window._question_text.toPlainText()
    assert window.controls.is_recording
    window.controls.set_mic_enabled(True)
    window.controls.set_recording(False)
    window.controls.set_recording(True)
    card = window.ai_panel._cards[-1]
    assert window.active_workspace == "teleprompter"
    assert card._reading_view.isVisible()
    assert card._teleprompter_toolbar.isVisible()
    assert card._start_scroll_btn.isVisible()
    assert card._speed_up_btn.isVisible()
    assert card._speed_down_btn.isVisible()

    for _ in range(4):
        window.set_workspace("standard")
        window.set_workspace("teleprompter")

    assert window.active_workspace == "teleprompter"
    assert window.controls.is_recording
    assert window.ai_panel.get_last_response_text() == (
        "The response remains available."
    )
    window.close()
    window.deleteLater()
    app.processEvents()
    assert window._queued_question_labels[0].text() == ""
    assert not window._queued_question_labels[0].parentWidget().isVisible()


def test_pending_normalized_segments_keep_latest_three() -> None:
    app = _qt_app()
    assert app is not None

    window = MainWindow(_load_config())
    window.show()
    for _ in range(10):
        app.processEvents()

    window.set_normalized_segments(
        [
            {
                "segment_id": "segment-1",
                "normalized_text": "How do you handle schema drift in production",
                "status": "pending",
            },
            {
                "segment_id": "segment-2",
                "normalized_text": "How do you validate row counts after late arriving data",
                "status": "pending",
            },
            {
                "segment_id": "segment-3",
                "normalized_text": "How do you monitor SLA breaches in production",
                "status": "pending",
            },
            {
                "segment_id": "segment-4",
                "normalized_text": "How do you prioritize incidents in a live release",
                "status": "pending",
            },
            {
                "segment_id": "segment-5",
                "normalized_text": "How do you prevent duplicate processing in production",
                "status": "pending",
            },
        ]
    )
    for _ in range(5):
        app.processEvents()

    assert window._queued_normalized_questions == [
        "How do you monitor SLA breaches in production?",
        "How do you prioritize incidents in a live release?",
        "How do you prevent duplicate processing in production?",
    ]
    assert window._queued_question_labels[0].text() == (
        "How do you monitor SLA breaches in production?"
    )
    assert window._queued_question_labels[1].text() == (
        "How do you prioritize incidents in a live release?"
    )
    assert window._queued_question_labels[2].text() == (
        "How do you prevent duplicate processing in production?"
    )
