"""Automatic configuration: which settings are picked, and when a saved choice is respected.

usage:  .venv\\Scripts\\python -m unittest discover -s tests
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from blurcam import autotune, gui
from blurcam.autotune import LADDER, choose
from blurcam.pipeline import Stats

app = QApplication.instance() or QApplication([])


class FakeTuner:
    """Stands in for AutoTuner: the test decides when it finishes and with what."""
    def __init__(self):
        self.result, self.error, self.done, self.step, self.progress = None, "", False, "", 0.0
        self.cancelled = False

    def start(self): pass
    def cancel(self): self.cancelled = True
    def join(self, timeout=None): pass


class ChooseTest(unittest.TestCase):
    def test_fast_gpu_keeps_the_original_default(self):
        # README, RX 9070 XT: 1440p ResNet50 takes ~11-13 ms
        r = choose(lambda c: 13.0)
        c = r.candidate
        self.assertEqual((c.width, c.height, c.fps, c.model, c.side, c.tta), (2560, 1440, 30, "resnet50", 288, True))
        self.assertTrue(r.fits)

    def test_radeon_740m_gets_a_format_it_can_hold(self):
        # medians measured on a Radeon 740M; the 216 rows use the 224 measurements
        ms = {(1440, "resnet50", 288, True): 180.6, (1080, "resnet50", 288, True): 119.3,
              (1080, "resnet50", 288, False): 87.2, (1080, "mobilenetv3", 288, False): 56.0,
              (720, "resnet50", 288, False): 68.8, (720, "mobilenetv3", 288, False): 37.0,
              (720, "mobilenetv3", 216, False): 33.4, (540, "mobilenetv3", 288, False): 31.1,
              (540, "mobilenetv3", 216, False): 25.7, (360, "mobilenetv3", 216, False): 20.4}
        r = choose(lambda c: ms[(c.height, c.model, c.side, c.tta)])
        self.assertEqual((r.candidate.height, r.candidate.side), (540, 216))
        self.assertTrue(r.fits)

    def test_barely_reaching_the_frame_rate_is_not_enough(self):
        self.assertFalse(choose(lambda c: 1000 / c.fps - 0.1).fits)

    def test_too_slow_for_everything_returns_the_lightest_and_says_so(self):
        r = choose(lambda c: 900.0)
        self.assertEqual(r.candidate, LADDER[-1])
        self.assertFalse(r.fits)

    def test_cancel_stops_measuring(self):
        calls = []
        self.assertIsNone(choose(lambda c: calls.append(c) or 900.0, cancelled=lambda: len(calls) >= 2))
        self.assertEqual(len(calls), 2)


class WindowTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = os.path.join(d.name, "settings.json")
        for p in (mock.patch.object(gui, "SETTINGS_PATH", self.path),
                  mock.patch.object(gui, "AutoTuner", FakeTuner),
                  mock.patch.object(gui, "hardware_id", lambda: "GPU A | CPU A"),
                  mock.patch.object(gui, "gpu_name", lambda: "GPU A"),
                  mock.patch.object(gui, "list_cameras", lambda: ["cam"])):
            p.start()
            self.addCleanup(p.stop)

    def window(self, saved=None):
        if saved is not None:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(saved, f)
        w = gui.MainWindow()
        w.timer.stop()
        w.tune_if_needed()
        return w

    def finish(self, w, candidate=LADDER[-1], ms=20.0, fits=True):
        w.tuner.result, w.tuner.done = autotune.Result(candidate, ms, fits), True
        w.refresh()

    def saved(self, w):
        w.save_settings()
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def test_every_rung_can_be_shown_in_the_window(self):
        w = self.window({})
        for c in LADDER:
            w.apply_candidate(c)
            self.assertEqual(w.selected_format(), (c.width, c.height, c.fps))
            p = w.current_params()
            self.assertEqual((gui.MODELS[w.model_box.currentText()], p.internal_short_side, p.tta),
                             (c.model, c.side, c.tta))

    def test_first_run_measures_and_applies(self):
        w = self.window()
        self.assertIsNotNone(w.tuner)
        self.assertFalse(w.start_btn.isEnabled())
        self.finish(w)
        self.assertIsNone(w.tuner)
        self.assertTrue(w.start_btn.isEnabled())
        self.assertEqual(w.selected_format(), (640, 360, 30))
        self.assertEqual(self.saved(w)["tuned_for"], "GPU A | CPU A")

    def test_settings_from_an_older_version_are_kept(self):
        w = self.window({"preset": "720p 60 fps", "model": "Rápido (MobileNetV3)", "tta": False})
        self.assertIsNone(w.tuner)
        self.assertEqual(w.selected_format(), (1280, 720, 60))

    def test_new_hardware_measures_again_only_if_the_choice_was_automatic(self):
        self.assertIsNotNone(self.window({"tuned_for": "GPU B | CPU A"}).tuner)
        self.assertIsNone(self.window({"tuned_for": "GPU A | CPU A"}).tuner)
        self.assertIsNone(self.window({"tuned_for": None}).tuner)

    def test_changing_a_measured_setting_makes_the_choice_manual(self):
        for change in (lambda w: w.preset_box.setCurrentText("1080p 60 fps"),
                       lambda w: w.model_box.setCurrentIndex(0),
                       lambda w: w.quality_box.setCurrentIndex(2),
                       lambda w: w.tta_chk.setChecked(True)):
            w = self.window({"tuned_for": "GPU A | CPU A", "tta": False, "model": "Rápido (MobileNetV3)"})
            change(w)
            self.assertIsNone(self.saved(w)["tuned_for"])

    def test_closing_during_the_first_measurement_measures_next_time(self):
        w = self.window()
        tuner = w.tuner
        w.close()
        self.assertTrue(tuner.cancelled)
        with open(self.path, encoding="utf-8") as f:
            self.assertIsNotNone(self.window(json.load(f)).tuner)

    def test_failed_measurement_leaves_the_app_usable(self):
        w = self.window()
        w.tuner.error, w.tuner.done = "modelo ausente", True
        w.refresh()
        self.assertTrue(w.start_btn.isEnabled())
        self.assertIn("modelo ausente", w.status_lbl.text())

    def test_custom_format_is_saved_and_even(self):
        w = self.window({})
        w.preset_box.setCurrentText(gui.CUSTOM)
        w.custom_w.setValue(855); w.custom_h.setValue(481); w.custom_fps.setValue(24)
        width, height, fps = w.selected_format()
        self.assertEqual((width % 2, height % 2, fps), (0, 0, 24))      # NV12 needs even sides
        again = self.window(self.saved(w))
        self.assertEqual(again.selected_format(), (width, height, fps))

    def test_damaged_custom_format_does_not_stop_the_app(self):
        w = self.window({"custom": "x", "preset": gui.CUSTOM})
        self.assertEqual(len(w.selected_format()), 3)

    # ---------- simple / advanced ----------
    def test_new_user_starts_in_simple_and_old_settings_keep_every_control(self):
        self.assertTrue(self.window().advanced.isHidden())
        self.assertFalse(self.window({"blur": 10}).advanced.isHidden())

    def test_mode_is_remembered_and_simple_keeps_advanced_settings(self):
        w = self.window({"edge": 70})
        w.ui_box.setCurrentText(gui.SIMPLE)
        saved = self.saved(w)
        self.assertEqual((saved["ui"], saved["edge"]), (gui.SIMPLE, 70))
        self.assertTrue(self.window(saved).advanced.isHidden())

    def test_simple_never_leaves_the_mask_or_a_hidden_preview_on(self):
        w = self.window({})
        w.mask_chk.setChecked(True); w.preview_chk.setChecked(False)
        w.ui_box.setCurrentText(gui.SIMPLE)
        self.assertFalse(w.current_params().mask_view)
        self.assertTrue(w.preview_chk.isChecked())

    def test_only_the_controls_of_the_chosen_effect_are_shown(self):
        w = self.window({})
        for text, mode in gui.MODES.items():
            w.mode_box.setCurrentText(text)
            self.assertEqual(w.current_params().mode, mode)
            shown = [k for k, x in w.mode_box.settings.items() if x and not x.isHidden()]
            self.assertEqual(shown, [] if mode == "off" else [text])

    def test_scrolling_the_panel_does_not_change_settings(self):
        w = self.window({})
        for x in (w.edge_sl, w.blur_sl, w.preset_box, w.custom_w):
            before = self.saved(w)
            e = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, -240), Qt.NoButton, Qt.NoModifier,
                            Qt.NoScrollPhase, False)
            QApplication.sendEvent(x, e)
            self.assertEqual(self.saved(w), before)

    # ---------- background image and colour ----------
    def image(self, name):
        path = os.path.join(os.path.dirname(self.path), name)
        cv2.imencode(".png", np.full((9, 16, 3), 80, np.uint8))[1].tofile(path)
        return path

    def choosing(self, path):
        return mock.patch.object(gui.QFileDialog, "getOpenFileName", return_value=(path, ""))

    def test_image_effect_asks_for_an_image_only_once(self):
        w, a = self.window({}), self.image("a.png")
        with self.choosing(a) as ask:
            w.image_effect.click()
            w.mode_box.setCurrentText("Desfoque")
            w.image_effect.click()
        self.assertEqual((ask.call_count, w.bg_path, w.current_params().mode), (1, a, "image"))

    def test_image_effect_without_an_image_goes_back_to_the_previous_one(self):
        w = self.window({})
        w.mode_box.setCurrentText("Cor sólida (chroma)")
        with self.choosing(""):
            w.image_effect.click()
        self.assertEqual(w.current_params().mode, "color")

    def test_unreadable_image_is_refused(self):
        w = self.window({})
        with self.choosing("nao-existe.png"), mock.patch.object(gui.QMessageBox, "warning") as warn:
            w.image_effect.click()
        warn.assert_called_once()
        self.assertEqual((w.current_params().mode, w.bg_path), ("blur", None))

    def test_last_three_images_are_kept_and_one_click_away(self):
        w = self.window({})
        paths = [self.image(f"{i}.png") for i in range(4)]
        for p in paths:
            w.use_image(p)
        self.assertEqual(list(w.images), [paths[3], paths[2], paths[1]])
        w.use_image(paths[1])
        again = self.window(self.saved(w))
        self.assertEqual((again.bg_path, set(again.images)), (paths[1], set(paths[1:])))
        self.assertEqual(again.current_params().mode, "image")

    def test_deleted_images_are_forgotten(self):
        a, b = self.image("a.png"), self.image("b.png")
        os.remove(a)
        w = self.window({"mode": "Imagem de fundo", "bg_path": a, "images": [a, b]})
        self.assertEqual((w.bg_path, list(w.images)), (b, [b]))
        os.remove(b)
        w = self.window({"mode": "Imagem de fundo", "bg_path": a, "images": [a, b]})
        self.assertEqual((w.bg_path, w.current_params().mode), (None, "blur"))

    def test_colour_changes_live(self):
        w = self.window({})
        w.pipeline = mock.MagicMock()
        w.color_picks.picked.emit((1, 2, 3))
        w.pipeline.set_color.assert_called_once_with((1, 2, 3))
        self.assertEqual(self.saved(w)["bg_color"], [1, 2, 3])
        w.pipeline = None

    def test_every_setting_survives_a_restart(self):
        image = self.image("fundo.png")
        values = dict(images=[image], preset="720p 60 fps", model="Rápido (MobileNetV3)", mode="Cor sólida (chroma)",
                      quality="Corpo inteiro (384)", blur=11, edge=22, fgr=33, stab=44, wrap=55, bokeh=False,
                      preview=False, mirror=True, tta=False, vcam=False, bg_path=image, bg_color=[1, 2, 3],
                      custom=[640, 480, 25], autostart=False, follow=True, closeness=77, ui=gui.ADVANCED, tuned_for=None)
        w = self.window(values)
        saved = self.saved(w)
        self.assertEqual({k: saved[k] for k in values}, values)
        p = w.current_params()
        self.assertEqual((p.mode, p.blur_strength, p.edge_tightness, p.use_fgr, p.stabilize, p.light_wrap,
                          p.internal_short_side, p.bokeh, p.mirror, p.tta),
                         ("color", .11, .22, .33, .44, .55, 384, False, True, False))

    def test_changing_the_camera_while_running_restarts_with_it(self):
        started = []

        class P(mock.MagicMock):
            def __init__(self, *a, **k):
                super().__init__()
                if a:
                    started.append(a[0])
        with mock.patch.object(gui, "list_cameras", lambda: ["a", "b"]), mock.patch.object(gui, "Pipeline", P):
            w = self.window({})
            w.cam_box.setCurrentIndex(1); w.cam_box.setCurrentIndex(0)
            self.assertEqual(started, [])                      # stopped: nothing starts by itself
            w.start()
            w.cam_box.setCurrentIndex(1)
            w.stop()
        self.assertEqual([c.camera_index for c in started], [0, 1])

    # ---------- opening the app ----------
    def opened(self, saved=None):
        with mock.patch.object(gui, "Pipeline") as P:
            P.return_value.stats = Stats(status="rodando", vcam="OBS Virtual Camera")
            P.return_value.latest_preview.return_value = None
            if saved is not None:
                with open(self.path, "w", encoding="utf-8") as f:
                    json.dump(saved, f)
            w = gui.MainWindow(); w.timer.stop(); w.begin()
            yield w
            w.stop()

    def test_camera_starts_by_itself_and_the_saved_measurement_is_reused(self):
        for w in self.opened({"tuned_for": "GPU A | CPU A"}):
            self.assertIsNone(w.tuner)
            self.assertIsNotNone(w.pipeline)

    def test_first_opening_explains_on_the_large_area_then_starts_the_camera(self):
        for w in self.opened():
            w.tuner.step, w.tuner.progress = "720p", 0.5
            w.refresh()
            self.assertIn("720p", w.preview.detail)
            self.assertEqual(w.preview.progress, 0.5)
            self.assertIsNone(w.pipeline)
            self.finish(w)
            self.assertIsNotNone(w.pipeline)

    def test_camera_stays_off_if_the_user_prefers(self):
        for w in self.opened({"tuned_for": "GPU A | CPU A", "autostart": False}):
            self.assertIsNone(w.pipeline)

    def test_measuring_again_by_hand_does_not_turn_the_camera_on(self):
        for w in self.opened({"tuned_for": "GPU A | CPU A", "autostart": False}):
            w.start_tuning(); self.finish(w)
            self.assertIsNone(w.pipeline)

    def test_following_the_face_applies_live(self):
        started = []
        with mock.patch.object(gui, "Pipeline", lambda cfg, p: started.append(cfg) or mock.MagicMock()):
            w = self.window({})
            self.assertTrue(w.close_row.isHidden())
            w.start(); w.follow_chk.setChecked(True); w.close_sl.setValue(80)
            self.assertFalse(w.close_row.isHidden())
            w.pipeline.set_closeness.assert_called_with(0.8)
            w.stop()
        self.assertEqual([c.follow_face for c in started], [False, True])

    def test_error_is_shown_and_the_app_can_start_again(self):
        w = self.window({})
        w.pipeline = mock.MagicMock()
        w.pipeline.stats = Stats(status="erro", error="câmera em uso")
        w.refresh()
        self.assertIn("câmera em uso", w.preview.detail)
        self.assertEqual((w.pipeline, w.start_btn.text()), (None, "Iniciar"))

    def test_status_tells_the_user_what_to_do_next(self):
        w = self.window({})
        self.assertIn("OBS Virtual Camera", w._status_text(Stats(status="rodando", vcam="OBS Virtual Camera")))
        self.assertIn("instale o OBS", w._status_text(Stats(status="rodando", vcam="indisponível: x")))


if __name__ == "__main__":
    unittest.main()
