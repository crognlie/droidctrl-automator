import unittest
from unittest.mock import patch

import cv2
import numpy as np

import automator
import gem


class NukeDetectionTests(unittest.TestCase):
    def frame(self, y, border, glyph=True):
        frame = np.full((1024, 459, 3), (30, 20, 15), dtype=np.uint8)
        if glyph:
            ink = gem._NUKE_GLYPH >= 100
            frame[y:y + 30, 22:54][ink] = 235
        cv2.rectangle(frame, (8, y - 5), (66, y + 33), border, 3)
        return frame

    def test_ready_in_both_hud_positions_at_native_size(self):
        for y in (554, 844):
            with self.subTest(y=y):
                frame = cv2.resize(self.frame(y, (110, 235, 220)), (1080, 2400))
                (x, cy), ready = gem.detect_nuke_button(frame)
                self.assertTrue(ready)
                self.assertAlmostEqual(x, 89, delta=4)
                self.assertAlmostEqual(cy, (y + 15) * 2400 / 1024, delta=4)

    def test_intro_sprint_is_visible_but_not_ready(self):
        _, ready = gem.detect_nuke_button(self.frame(844, (30, 100, 85)))
        self.assertFalse(ready)

    def test_spent_or_unrelated_border_does_not_match(self):
        self.assertIsNone(gem.detect_nuke_button(self.frame(844, (110, 235, 220), glyph=False)))
        self.assertIsNone(gem.detect_nuke_button(np.zeros((1024, 459, 3), dtype=np.uint8)))


class AutoNukeTests(unittest.TestCase):
    @patch.object(automator, "tap")
    @patch.object(automator, "flag", return_value=False)
    @patch.object(gem, "detect_nuke_button")
    def test_disabled_toggle_skips_detection(self, detect, flag, tap):
        automator._AutoNuke().poll("ready")
        detect.assert_not_called()
        tap.assert_not_called()

    @patch.object(automator.time, "sleep")
    @patch.object(automator, "tap")
    @patch.object(automator, "flag", return_value=True)
    @patch.object(automator, "is_tower_focused", return_value=True)
    @patch.object(gem, "screencap_raw")
    @patch.object(gem, "detect_nuke_button")
    def test_tap_fresh_position_once_and_rearm_after_absence(
        self, detect, capture, focus, flag, tap, sleep,
    ):
        detect.side_effect = {
            "ready": ((89, 2013), True),
            "moved": ((89, 1338), True),
            "dim": ((89, 2013), False),
            "spent": None,
        }.get
        capture.side_effect = ["dim", "moved", "ready", "moved", "spent"]
        nuke = automator._AutoNuke()
        nuke.poll("dim")
        nuke.poll("ready")  # fresh frame has dimmed: do not tap
        tap.assert_not_called()
        nuke.poll("ready")  # first tap, but button is still visible afterwards
        tap.assert_called_once_with(89, 1338)
        nuke.poll("spent")
        nuke.poll("ready")  # one miss is not enough to re-arm
        tap.assert_called_once_with(89, 1338)
        nuke.poll("spent")
        nuke.poll("spent")
        nuke.poll("ready")
        self.assertEqual(tap.call_count, 2)

    @patch.object(automator, "tap")
    @patch.object(automator, "flag", return_value=True)
    @patch.object(automator, "is_tower_focused", return_value=False)
    @patch.object(gem, "screencap_raw")
    @patch.object(gem, "detect_nuke_button", return_value=((89, 2013), True))
    def test_round_end_rearms_but_background_app_cannot_tap(
        self, detect, capture, focus, flag, tap,
    ):
        nuke = automator._AutoNuke()
        nuke.attempted = True
        nuke.round_ended()
        nuke.poll("ready")
        focus.assert_called_once()
        tap.assert_not_called()
        self.assertFalse(nuke.attempted)


if __name__ == "__main__":
    unittest.main()
