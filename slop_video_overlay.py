import argparse
import glob
import os
import re
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
from loguru import logger


def find_inputs(args, subfolder):
    """The video, .csv, .pdf plot and overlay video paths of an experiment
    subfolder (video and overlay named after the .csv), or None (with a
    message) if a file the mode needs is missing: the overlay for
    --reencode-web, else the video and the plot."""
    logger.info(f"== {subfolder}")
    folder = os.path.join(args.path, subfolder)
    csvs = sorted(glob.glob(os.path.join(folder, "*.csv")))
    plots = sorted(glob.glob(os.path.join(folder, "*.pdf")))
    stem = os.path.splitext(csvs[0])[0] if csvs else ""
    video, overlay = stem + ".mp4", stem + "_overlay.mp4"
    if args.reencode_web:
        found, needed = os.path.isfile(overlay), "a .csv and its _overlay.mp4"
    else:
        found = os.path.isfile(video) and plots
        needed = "a .csv, an .mp4 with the same name and a .pdf plot"
    if not found:
        logger.warning(f"skipped: need {needed} in {folder}")
        return None
    return video, csvs[0], plots[0] if plots else None, overlay


def video_info(video):
    """Frame rate, width, height and length [s] of a video."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    length = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    cap.release()
    return fps, width, height, length


def find_offset(tv, sv, td, sd, t_range):
    """Offset (plot time = video time + offset) maximizing the correlation
    of the video activity sv(tv) and the data activity sd(td), with the video
    inside the plot's time range t_range (if it fits)."""
    offset_step_s = 0.02
    min_video_share_with_data = 0.9

    offsets = np.arange(t_range[0], t_range[1] - tv[-1], offset_step_s)
    if not len(offsets):
        offsets = np.arange(-tv[-1], td[-1], offset_step_s)
    best = (0.0, -1.0)
    for off in offsets:
        y = np.interp(tv + off, td, sd, left=np.nan, right=np.nan)
        ok = ~np.isnan(y)
        if ok.mean() < min_video_share_with_data or np.std(y[ok]) == 0:
            continue
        r = np.corrcoef(sv[ok], y[ok])[0, 1]
        if r > best[1]:
            best = (off, r)
    return best


def resolve_offset(video, csv, offset, t_range):
    """The given offset (plot time = video time + offset), or if None, the
    one synchronized from the better of the video's sound and motion against
    the mean absolute wheel speed in the .csv. With "onset", that offset is
    refined so that the first start of the wheels coincides with the first
    rise of the video signal (for runs where the video activity ends before
    the wheels stop)."""
    if offset is not None and offset != "onset":
        return offset
    refine = offset == "onset"

    goal_column_suffix = "chassis/cmd_vel/linear/x"
    wheel_column_suffix = "_wheel_joint/velocity"
    audio_rate_hz = 8000
    sound_window_s = 0.05
    motor_band_hz = (3000, 4000)
    min_sound_windows = 20
    log_epsilon = 1e-9
    smoothing_s = 0.5
    motion_frame_step = 2
    motion_frame_size = (640, 360)
    max_tracked_points = 600
    min_point_quality = 0.01
    min_point_distance_px = 7
    flow_window_px = 21
    flow_pyramid_levels = 3
    min_tracked_points = 20
    background_fit_tolerance_px = 2.0
    moving_points_share = 0.2
    low_correlation = 0.7
    top_speed_percentile = 99
    wheel_start_share_of_top_speed = 0.1
    min_video_around_start_s = 0.3
    video_signal_range_percentiles = (5, 95)
    onset_search_s = 1.5

    # Wheel speed over plot time (zero = first goal command).
    df = pd.read_csv(
        csv,
        usecols=lambda c: (
            c == "time"
            or c.endswith(goal_column_suffix)
            or c.endswith(wheel_column_suffix)
        ),
    )
    t = df["time"].to_numpy() - df["time"].iloc[0]
    goal_col = next(c for c in df.columns if c.endswith(goal_column_suffix))
    t = t - t[df[goal_col].notna().to_numpy()][0]
    speed = df.filter(like=wheel_column_suffix).abs().mean(axis=1)
    valid = speed.notna().to_numpy()
    td, sd = t[valid], speed[valid].to_numpy()
    signals = {}

    # Sound: log energy of the motor band in short windows.
    n = round(sound_window_s * audio_rate_hz)
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            video,
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(audio_rate_hz),
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
    ).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    if len(x) >= min_sound_windows * n:
        frames = x[: len(x) // n * n].reshape(-1, n) * np.hanning(n)
        f = np.fft.rfftfreq(n, 1 / audio_rate_hz)
        band = (f >= motor_band_hz[0]) & (f < motor_band_hz[1])
        spectrum = np.abs(np.fft.rfft(frames, axis=1))
        energy = np.log(spectrum[:, band].mean(axis=1) + log_epsilon)
        k = round(smoothing_s / sound_window_s)
        signals["sound"] = (
            np.arange(len(frames)) * sound_window_s,
            np.convolve(energy, np.ones(k) / k, "same"),
        )

    # Motion: tracked points that don't follow the background homography.
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    times, score, prev, i = [], [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % motion_frame_step == 0:
            gray = cv2.cvtColor(
                cv2.resize(frame, motion_frame_size), cv2.COLOR_BGR2GRAY
            )
            if prev is not None:
                times.append(i / fps)
                score.append(0.0)
                p0 = cv2.goodFeaturesToTrack(
                    prev, max_tracked_points, min_point_quality, min_point_distance_px
                )
                if p0 is not None:
                    p1, st, _ = cv2.calcOpticalFlowPyrLK(
                        prev,
                        gray,
                        p0,
                        None,
                        winSize=(flow_window_px, flow_window_px),
                        maxLevel=flow_pyramid_levels,
                    )
                    a, b = p0[st == 1], p1[st == 1]
                    if len(a) > min_tracked_points:
                        hom, _ = cv2.findHomography(
                            a, b, cv2.RANSAC, background_fit_tolerance_px
                        )
                        if hom is not None:
                            moved = cv2.perspectiveTransform(
                                a.reshape(-1, 1, 2), hom
                            ).reshape(-1, 2)
                            res = np.sort(np.linalg.norm(moved - b, axis=1))
                            n_moving = max(1, int(len(res) * moving_points_share))
                            score[-1] = float(res[-n_moving:].mean())
            prev = gray
        i += 1
    cap.release()
    k = round(smoothing_s * fps / motion_frame_step)
    signals["motion"] = (np.array(times), np.convolve(score, np.ones(k) / k, "same"))

    candidates = {
        name: find_offset(tv, sv, td, sd, t_range) for name, (tv, sv) in signals.items()
    }
    for name, (offset, r) in candidates.items():
        logger.info(f"sync from {name}: offset {offset:.2f} s (correlation {r:.2f})")
    name = max(candidates, key=lambda c: candidates[c][1])
    offset, r = candidates[name]
    logger.info(f"using offset {offset:.2f} s")
    if r < low_correlation:
        logger.warning("low correlation, check or set the offset in the dictionary")
    if not refine:
        return offset

    # Onset refinement: the first wheel start inside the video, and the first
    # rise of the video signal through the middle of its range near where the
    # offset above places it.
    tv, sv = signals[name]
    top_speed = np.percentile(sd, top_speed_percentile)
    moving = sd > wheel_start_share_of_top_speed * top_speed
    starts = td[1:][moving[1:] & ~moving[:-1]]
    starts = starts[
        (starts - offset > min_video_around_start_s)
        & (starts - offset < tv[-1] - min_video_around_start_s)
    ]
    if len(starts):
        mid = np.mean(np.percentile(sv, video_signal_range_percentiles))
        near = np.abs(tv - (starts[0] - offset)) < onset_search_s
        tw, sw = tv[near], sv[near]
        rises = tw[:-1][(sw[1:] >= mid) & (sw[:-1] < mid)]
        if len(rises) and sw[0] < mid:
            offset = starts[0] - rises[0]
            logger.info(f"using onset-refined offset {offset:.2f} s")
            return offset
    logger.warning("no wheel start and video signal rise found, keeping the offset")
    return offset


def write_video(
    video,
    out,
    size,
    compose,
    start=0.0,
    end=None,
    video_quality_crf=20,
    encoder_preset="medium",
    audio_bitrate="128k",
):
    """Write the frames of [start, end] (video time, s) through
    compose(frame, t) as H.264, with the source audio cut accordingly."""
    fps, _, _, length = video_info(video)
    start = max(0.0, start)
    end = length if end is None else min(end, length)
    if end <= start:
        logger.error(f"empty interval {start}-{end} s (video length {length:.2f} s)")
        sys.exit(1)
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{size[0]}x{size[1]}",
            "-r",
            f"{fps}",
            "-i",
            "-",
            "-ss",
            f"{start}",
            "-t",
            f"{end - start}",
            "-i",
            video,
            "-map",
            "0:v",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-crf",
            str(video_quality_crf),
            "-preset",
            encoder_preset,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            audio_bitrate,
            "-shortest",
            "-movflags",
            "+faststart",
            out,
        ],
        stdin=subprocess.PIPE,
    )
    cap = cv2.VideoCapture(video)
    i = 0
    # Skip ahead frame by frame (seeking is unreliable).
    while i < round(start * fps) and cap.grab():
        i += 1
    while i < round(end * fps):
        ok, frame = cap.read()
        if not ok:
            break
        proc.stdin.write(compose(frame, i / fps).tobytes())
        i += 1
    cap.release()
    proc.stdin.close()
    proc.wait()
    logger.info(f"written: {out}")


def load_plot(plot_path, W):
    """The plot image rendered W pixels wide, its axes boxes, the time axis
    x = tx0 + tscale * t (image pixels) and the plot's time range."""
    page_margin_min_gray = 245
    axes_background_bgr = np.array([242, 234, 234])  # seaborn darkgrid #EAEAF2
    axes_color_tolerance = 6
    axes_gap_closing_px = 9
    min_axes_share_of_plot = 0.05

    # Plot rendered from the PDF exactly as wide as the video, white page
    # margins cropped; the second pass enlarges the rendering by the share
    # of the cropped margins.
    width = W
    stem = os.path.join("/tmp", f"overlay_plot_{os.getpid()}")
    for _ in range(2):
        subprocess.run(
            [
                "pdftoppm",
                "-png",
                "-singlefile",
                "-scale-to-x",
                str(width),
                "-scale-to-y",
                "-1",
                plot_path,
                stem,
            ],
            check=True,
        )
        plot = cv2.imread(stem + ".png")
        os.remove(stem + ".png")
        ys, xs = np.where(plot.min(axis=2) < page_margin_min_gray)
        plot = plot[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        crop_x, render_w = xs.min(), width
        if plot.shape[1] == W:
            break
        width = round(width * W / plot.shape[1])
    resize = W / plot.shape[1]
    plot = np.ascontiguousarray(
        cv2.resize(
            plot,
            (W, round(plot.shape[0] * resize)),
            interpolation=cv2.INTER_AREA,
        )
    )
    ph, pw = plot.shape[:2]

    # Axes boxes (x0, y0, x1, y1), found by their background color.
    mask = (
        np.abs(plot.astype(int) - axes_background_bgr).max(axis=2)
        < axes_color_tolerance
    )
    mask = cv2.morphologyEx(
        mask.astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((axes_gap_closing_px, axes_gap_closing_px), np.uint8),
    )
    stats = cv2.connectedComponentsWithStats(mask)[2]
    axes = [
        (x, y, x + w - 1, y + h - 1)
        for x, y, w, h, area in stats[1:]
        if area > min_axes_share_of_plot * ph * pw
    ]

    # Time axis x = tx0 + tscale * t (plot image pixels) from the time tick
    # labels: their text and positions are in the PDF; the label row is the
    # one with the most numbers.
    bbox = subprocess.run(
        ["pdftotext", "-bbox", plot_path, "-"], capture_output=True, text=True
    ).stdout
    page_w = float(re.search(r'<page width="([\d.]+)"', bbox).group(1))
    words = re.findall(
        r'<word xMin="([-\d.]+)" yMin="([-\d.]+)" '
        r'xMax="([-\d.]+)"[^>]*>([^<]*)<',
        bbox,
    )
    rows = {}
    for xa, ya, xb, text in words:
        try:
            value = abs(float(text.replace("−", "-")))
        except ValueError:
            continue
        x = (float(xa) + float(xb)) / 2 * render_w / page_w - crop_x
        rows.setdefault(round(float(ya)), []).append((x * resize, value))
    ticks = sorted(max(rows.values(), key=len, default=[]))
    if not axes or len(ticks) < 2:
        logger.error(f"{plot_path}: no plot axes or time tick labels found")
        sys.exit(1)
    # pdftotext drops minus signs. Tick values increase from left to right,
    # so the labels left of the smallest absolute value are negative (that
    # one too if all values decrease, i.e. all of them are negative).
    xs, values = map(np.array, zip(*ticks))
    k = int(np.argmin(values))
    values[:k] *= -1
    if k == len(values) - 1 and values[k] != 0:
        values[k] *= -1
    tscale, tx0 = np.polyfit(values, xs, 1)
    ax0, ax1 = min(a[0] for a in axes), max(a[2] for a in axes)
    return plot, axes, tscale, tx0, ((ax0 - tx0) / tscale, (ax1 - tx0) / tscale)


def show_figure_size(video, dpi, strip_height):
    """--figsize: print the matplotlib figsize (inches) whose saved image at
    the given dpi has the video's pixel width and either the video's height
    (same aspect ratio) or strip_height pixels."""
    _, width, height, _ = video_info(video)
    logger.info(
        f"figsize=({width / dpi:.2f}, {(strip_height or height) / dpi:.2f})"
        f"  # inches, at dpi={dpi:g}"
    )


def show_plot_times(video, csv, plot_path, video_times, offset):
    """--video-time: print the plot time for each video time (the offset is
    synchronized only once)."""
    t_range = load_plot(plot_path, video_info(video)[1])[4]
    offset = resolve_offset(video, csv, offset, t_range)
    plot_times = np.asarray(video_times) + offset
    for video_time, plot_time in zip(video_times, plot_times):
        logger.info(f"video {video_time:.2f} s -> plot {plot_time:.2f} s")


def cut_video(video, start, end):
    """--start/--end: save the original video (with audio) between two
    video times."""
    _, width, height, length = video_info(video)
    start = start or 0.0
    end = length if end is None else min(end, length)
    out = f"{os.path.splitext(video)[0]}_{start:g}-{end:.4g}s.mp4"
    write_video(video, out, (width, height), lambda frame, _t: frame, start, end)


def reencode_video(video):
    """--reencode-web: save a smaller copy of a video for the web as
    <video>_web.mp4, at most max_width_px wide and more compressed."""
    max_width_px = 1280
    web_quality_crf = 26
    web_encoder_preset = "slow"
    web_audio_bitrate = "96k"

    _, width, height, _ = video_info(video)
    scale = min(1.0, max_width_px / width)
    size = (round(width * scale / 2) * 2, round(height * scale / 2) * 2)

    def resize(frame, _video_time):
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)

    write_video(
        video,
        os.path.splitext(video)[0] + "_web.mp4",
        size,
        resize,
        video_quality_crf=web_quality_crf,
        encoder_preset=web_encoder_preset,
        audio_bitrate=web_audio_bitrate,
    )


def overlay_video(video, csv, plot_path, offset, out):
    """--overlay: write the video with the profile plot and a moving time
    cursor in a panel below it."""
    cursor_bgr = (40, 40, 220)
    min_cursor_width_px = 2
    cursor_width_share_of_plot = 1 / 400

    _, W, H, _ = video_info(video)
    plot, axes, tscale, tx0, t_range = load_plot(plot_path, W)
    offset = resolve_offset(video, csv, offset, t_range)
    ph, pw = plot.shape[:2]

    # Output canvas: the video on top, the plot directly below (one white
    # row if needed for an even height).
    canvas = np.full((H + ph + ph % 2, W, 3), 255, np.uint8)
    cursor_width = max(min_cursor_width_px, int(pw * cursor_width_share_of_plot))

    def compose(frame, video_time):
        panel = plot.copy()
        x = round(tx0 + tscale * (video_time + offset))
        for ax0, ay0, ax1, ay1 in axes:
            if ax0 <= x <= ax1:
                cv2.line(panel, (x, ay0), (x, ay1), cursor_bgr, cursor_width)
        canvas[:H] = frame
        canvas[H : H + ph] = panel
        return canvas

    write_video(video, out, canvas.shape[1::-1], compose)


if __name__ == "__main__":
    experiments = {
        "circle_inclined_video/circle_inclined_video_backward_cw": None,
        "circle_inclined_video/circle_inclined_video_cw": None,
        "difficult_hill_video/difficult_hill_video_forward": "onset",
        "gravel_video/gravel_video_cw": None,
        "hill_sideways_video/hill_sideways_video_backward": None,
        "hill_sideways_video/hill_sideways_video_forward_down": None,
        "small_grass_video/small_grass_video_ccw": None,
    }

    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--figsize", action="store_true")
    ap.add_argument("--dpi", type=float, default=100)
    ap.add_argument("--strip-height", type=int)
    ap.add_argument("--video-time", type=float, nargs="+")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--reencode-web", action="store_true")
    args = ap.parse_args()

    for subfolder, offset in experiments.items():
        inputs = find_inputs(args, subfolder)
        if inputs is None:
            continue
        video, csv, plot_path, overlay = inputs

        if args.figsize:
            show_figure_size(video, args.dpi, args.strip_height)
        elif args.video_time is not None:
            show_plot_times(video, csv, plot_path, args.video_time, offset)
        elif args.start is not None or args.end is not None:
            cut_video(video, args.start, args.end)
        elif args.reencode_web:
            reencode_video(overlay)
        elif args.overlay:
            overlay_video(video, csv, plot_path, offset, overlay)
