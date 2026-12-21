from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools import long_robots as robots


class LongRobotsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = robots.Scene()

    def test_motion_is_visible_and_proxy_converges(self):
        for gap in robots.GAPS:
            straight, cross = (robots.events(gap, route) for route in ("straight", "cross"))
            start, end = cross["route_start_frame"], cross["common_from_frame"]
            self.assertEqual(end - start, 6 * robots.FPS)
            self.assertEqual(end, cross["hide_frame"] - 2 * robots.FPS)
            a, _ = self.scene.draw(straight, 0, personalized=True)
            b, _ = self.scene.draw(cross, 0, personalized=True)
            np.testing.assert_array_equal(a, b)
            mid = (start + end) // 2
            self.assertFalse(np.array_equal(self.scene.draw(cross, mid)[0],
                                            self.scene.draw(straight, mid)[0]))
            # The two silhouettes remain disjoint even at the exact crossing.
            for i in range(start, end):
                (x1, y1), (x2, y2) = robots.positions(cross, i)
                self.assertTrue(abs(x2 - x1) >= 150 or abs(y2 - y1) >= 160)
            for i in range(end, robots.FRAMES):
                self.assertEqual(sorted(robots.positions(straight, i)),
                                 sorted(robots.positions(cross, i)))

    def test_exact_absence_and_opposite_exit_ids(self):
        for gap in robots.GAPS:
            for route, expected in (("straight", [1, 2]), ("cross", [2, 1])):
                event = robots.events(gap, route)
                hide, exit_at = event["hide_frame"], event["exit_frame"]
                self.assertEqual(exit_at - hide, gap * robots.FPS)
                for i in (hide, (hide + exit_at) // 2, exit_at - 1):
                    self.assertFalse(self.scene.draw(event, i)[1].any())
                for i in (hide - 1, exit_at, event["fully_visible_frame"], robots.FRAMES - 1):
                    _, ids = self.scene.draw(event, i)
                    self.assertEqual([int(half.max()) for half in np.hsplit(ids, 2)], expected)
                    self.assertEqual(event["exit_ids"], expected)

    def test_lossless_pair_roundtrip(self):
        # Encode short excerpts spanning the end of the differing trajectories.
        class Excerpt(robots.Scene):
            def draw(self, event, i, **kwargs):
                return super().draw(event, event["common_from_frame"] - 12 + i, **kwargs)

        with TemporaryDirectory() as tmp, patch.object(robots, "FRAMES", 18):
            scene = Excerpt()
            clips = []
            for route in ("straight", "cross"):
                event = robots.events(1, route)
                robots.write_case(scene, Path(tmp), event)
                key = event["case"]
                with np.load(Path(tmp) / "labels" / f"{key}.npz") as labels:
                    ids = labels["ids"]
                    np.testing.assert_array_equal(labels["palette"], robots.PALETTE)
                video = cv2.VideoCapture(str(Path(tmp) / "Cases" / key / "code_video.mp4"))
                try:
                    frames = []
                    for i in range(robots.FRAMES):
                        rgb, gt = scene.draw(event, i)
                        ok, bgr = video.read()
                        self.assertTrue(ok)
                        np.testing.assert_array_equal(ids[i], gt)
                        self.assertTrue(np.array_equal(bgr[:, :, ::-1], rgb))
                        frames.append(bgr)
                    self.assertFalse(video.read()[0])
                    clips.append(np.stack(frames))
                finally:
                    video.release()
            self.assertFalse(np.array_equal(*clips))
            self.assertTrue(np.array_equal(clips[0][12:], clips[1][12:]))
