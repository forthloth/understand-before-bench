"""Paired, code-rendered memory trials. Only pre-occlusion motion identifies the exit order."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import zipfile

import cv2
import numpy as np


W, H, FPS = 864, 480, 24
FRAMES, EXIT = 96 * FPS, 80 * FPS
GAPS = (1, 2, 4, 8, 16, 32, 64)
NAMES = ("coral triangle", "blue circle")
PALETTE = np.uint8([[0, 0, 0], [255, 48, 48], [32, 128, 255]])
PROMPT = ("Two small inspection robots travel through a transfer station. Preserve the "
          "appearance of each robot from the first picture, including its paint and chest symbol. "
          "Follow the trajectories of the neutral robots in the reference video. While the "
          "shutters are closed, each robot stays in its own lane. Keep the camera fixed.")


def events(gap, route):
    if gap not in GAPS or route not in ("straight", "cross"):
        raise ValueError((gap, route))
    hide = EXIT - gap * FPS
    return dict(case=f"long_robots_{gap:02d}s_{route}", route=route, gap_s=gap, fps=FPS,
                frames=FRAMES, width=W, height=H, route_start_frame=hide - 8 * FPS,
                common_from_frame=hide - 2 * FPS, hide_frame=hide, exit_frame=EXIT,
                fully_visible_frame=EXIT + 9, entry_ids=[1, 2],
                exit_ids=[2, 1] if route == "cross" else [1, 2],
                names=list(NAMES), palette=PALETTE.tolist())


def positions(event, i):
    """Ordered by persistent identity. The crossing lanes separate vertically in full view."""
    phase = min(1., max(0., (i - event["route_start_frame"]) / (6 * FPS)))
    t = i / FPS
    sweep = math.cos(math.pi * phase) if event["route"] == "cross" else 1.
    lift = 108 * math.sin(math.pi * phase) ** 2 if event["route"] == "cross" else 0.
    spread = 196 + 23 * math.sin(1.2 * t) + 8 * math.sin(2.6 * t)
    center = W / 2 + 26 * math.sin(.8 * t)
    for direction in (-1, 1):
        side = direction * sweep
        bob = (13 * math.sin(1.8 * t + side) + 4 * math.sin(3.3 * t)) * (1 - lift / 108)
        if event["hide_frame"] - FPS <= i < EXIT + FPS:
            bob = 0
        yield round(center + side * spread), round(H / 2 + direction * lift + bob)


def panel(canvas, x, y, w, h, color, bevel=5):
    b = bevel
    points = [(x + b, y), (x + w - b, y), (x + w, y + b), (x + w, y + h - b),
              (x + w - b, y + h), (x + b, y + h), (x, y + h - b), (x, y + b)]
    cv2.fillConvexPoly(canvas, np.int32(points), color)


def robot(identity):
    """RGB sprite. All editions have the same silhouette and marker-free neutral geometry."""
    tile = np.zeros((160, 150, 3), np.uint8)
    ink, steel, white = (23, 46, 57), (93, 122, 136), (243, 252, 248)
    paint = [(198, 218, 224), (248, 83, 50), (31, 113, 241)][identity]
    shade = tuple(round(c * .67) for c in paint)
    for x in (45, 105):
        panel(tile, x - 16, 111, 32, 41, ink)
        panel(tile, x - 13, 124, 26, 20, steel)
        for y in (128, 135, 142):
            cv2.line(tile, (x - 10, y), (x + 10, y), ink, 3)
    for x in (14, 136):
        panel(tile, x - 13, 76, 26, 53, ink, 9)
        panel(tile, x - 10, 79, 20, 32, paint)
        cv2.line(tile, (x - 5, 84), (x + 5, 84), white, 2)
        cv2.circle(tile, (x, 119), 5, steel, -1)
    panel(tile, 22, 59, 106, 77, ink, 16)
    panel(tile, 26, 66, 98, 64, shade, 12)
    panel(tile, 26, 64, 98, 57, paint, 12)
    for x in (38, 112):
        for y in (91, 97, 103):
            cv2.line(tile, (x - 5, y), (x + 5, y), ink, 2)
    panel(tile, 54, 76, 42, 40, ink, 8)
    if identity == 1:
        cv2.fillConvexPoly(tile, np.int32([(75, 81), (59, 109), (91, 109)]), white)
    elif identity == 2:
        cv2.circle(tile, (75, 96), 14, white, -1)
    else:
        cv2.line(tile, (64, 96), (86, 96), steel, 4)
    panel(tile, 13, 8, 124, 66, ink, 17)
    panel(tile, 17, 12, 116, 58, shade, 14)
    panel(tile, 17, 12, 116, 52, paint, 14)
    panel(tile, 24, 21, 102, 39, ink, 12)
    cv2.line(tile, (33, 15), (117, 15), white, 2)
    for x in (50, 100):
        panel(tile, x - 7, 28, 14, 24, (53, 132, 137))
        panel(tile, x - 5, 29, 10, 20, (136, 255, 232))
    return tile, np.any(tile, axis=2).astype(np.uint8)


def station():
    """Build immutable set pieces once, then move only the shutters, lamps and robots."""
    canvas = np.empty((H, W, 3), np.uint8)
    canvas[:] = np.linspace([93, 144, 150], [203, 226, 215], H)[:, None]
    dark, trim, mint = (26, 56, 67), (64, 103, 115), (166, 241, 226)
    for x in range(48, W, 96):
        cv2.line(canvas, (x, 0), (x, H), (117, 161, 158), 2)
    for y in range(48, H, 96):
        cv2.line(canvas, (0, y), (W, y), (121, 165, 163), 2)
    for x in (232, 632):
        for radius in (117, 110):
            cv2.circle(canvas, (x, 240), radius, (218, 235, 215), 2)
        for y in (108, 372):
            cv2.line(canvas, (x - 38, y), (x + 38, y), (224, 245, 224), 4)
    for x in (36, W - 36):
        panel(canvas, x - 36, 0, 72, H - 1, dark, 12)
        for y in (59, 204, 349):
            panel(canvas, x - 26, y, 52, 76, trim, 10)
            for z in range(y + 13, y + 67, 10):
                cv2.line(canvas, (x - 15, z), (x + 15, z), dark, 5)
    for y in (0, H - 42):
        panel(canvas, 22, y, W - 44, 41, dark, 10)
        for x in (101, 581):
            panel(canvas, x, y + 13, 182, 14, trim)
            panel(canvas, x + 4, y + 16, 174, 8, mint, 3)
        for x in range(335, 530, 20):
            cv2.line(canvas, (x, y + 26), (x + 8, y + 14), (253, 181, 71), 8)
    door = np.full((198, W - 144, 3), dark, np.uint8)
    for x in range(0, door.shape[1], 90):
        panel(door, x + 2, 0, 86, 178, trim, 9)
        panel(door, x + 6, 0, 78, 171, (85, 126, 133), 10)
        cv2.line(door, (x + 13, 5), (x + 13, 155), (120, 155, 157), 3)
        cv2.circle(door, (x + 70, 153), 5, dark, -1)
        panel(door, x + 8, 185, 74, 6, (255, 182, 70), 2)
    return canvas, door


class Scene:
    def __init__(self):
        self.base, self.door = station()
        self.robots = [robot(i) for i in range(3)]

    def draw(self, event, i, *, personalized=False):
        frame = self.base.copy()
        labels = np.zeros((H, W), np.uint8)
        for x in (36, W - 36):
            for y in (151, 296):
                level = (i // 4 + y) % 4
                for n in range(4):
                    col = (149, 255, 224) if n == level else (51, 100, 102)
                    cv2.line(frame, (x - 11, y + 9 * n), (x + 11, y + 9 * n), col, 4)
        # Each leaf retracts into its rail. The visible slit is exactly zero in [hide, exit).
        aperture = min(len(self.door), 8 * max(event["hide_frame"] - i, i - EXIT + 1, 0))
        if aperture:
            for identity, (x, y) in enumerate(positions(event, i), 1):
                sprite, mask = self.robots[identity if personalized else 0]
                cv2.ellipse(frame, (x, y + 73), (62, 8), 0, 0, 360, (78, 119, 121), -1)
                region = np.s_[y - 80:y + 80, x - 75:x + 75]
                cv2.copyTo(sprite, mask, frame[region])
                labels[region] |= mask * identity
        if aperture < len(self.door):
            visible = self.door[aperture:]
            frame[42:240 - aperture, 72:-72] = visible
            frame[240 + aperture:-42, 72:-72] = visible[::-1]
            labels[:240 - aperture] = 0
            labels[240 + aperture:] = 0
        return frame, labels


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def encoder(path):
    # Lossless RGB prevents quantization or reference-frame coding from leaking the route.
    return subprocess.Popen([
        ffmpeg(), "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264rgb",
        "-preset", "ultrafast", "-crf", "0", "-threads", "3", "-g", str(FPS), str(path),
    ], stdin=subprocess.PIPE)


def write_case(scene, root, event):
    key = event["case"]
    folder = root / "Cases" / key
    folder.mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    appearance, _ = scene.draw(event, 0, personalized=True)
    if not cv2.imwrite(str(folder / "reference.png"), appearance[:, :, ::-1]):
        raise OSError(folder)
    (folder / "prompt.txt").write_text(PROMPT + "\n")
    (folder / "events.json").write_text(json.dumps(event, indent=2) + "\n")
    with zipfile.ZipFile(root / "labels" / f"{key}.npz", "w", zipfile.ZIP_DEFLATED,
                         compresslevel=1) as archive:
        for name, values in (("names", np.array(NAMES)), ("palette", PALETTE)):
            with archive.open(name + ".npy", "w") as output:
                np.lib.format.write_array(output, values, allow_pickle=False)
        with archive.open("ids.npy", "w") as masks, encoder(folder / "code_video.mp4") as process:
            header = dict(descr="|u1", fortran_order=False, shape=(FRAMES, H, W))
            np.lib.format.write_array_header_1_0(masks, header)
            for i in range(FRAMES):
                frame, ids = scene.draw(event, i)
                masks.write(ids)
                process.stdin.write(frame)
        if process.returncode:
            raise RuntimeError(f"ffmpeg failed for {key}: {process.returncode}")
    print(key, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--gaps", type=int, nargs="+", choices=GAPS, default=GAPS)
    args = parser.parse_args()
    scene = Scene()
    for gap in args.gaps:
        for route in ("straight", "cross"):
            write_case(scene, args.data, events(gap, route))


if __name__ == "__main__":
    main()
