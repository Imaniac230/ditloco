import argparse
import glob
import itertools
import os
import re
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
from loguru import logger
from PIL import Image, ImageDraw, ImageFont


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


def start_encoder(
    out,
    size,
    fps,
    audio_video=None,
    start=0.0,
    duration=None,
    video_quality_crf=20,
    encoder_preset="medium",
    audio_bitrate="128k",
):
    """An ffmpeg process that encodes the raw BGR frames written to its stdin
    as H.264, with the audio of audio_video between start and start +
    duration (s) if given."""
    cmd = [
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
    ]
    if audio_video is not None:
        cmd += ["-ss", f"{start}", "-t", f"{duration}", "-i", audio_video]
        cmd += ["-map", "0:v", "-map", "1:a?", "-c:a", "aac", "-b:a", audio_bitrate]
        cmd += ["-shortest"]
    cmd += [
        "-c:v",
        "libx264",
        "-crf",
        str(video_quality_crf),
        "-preset",
        encoder_preset,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        out,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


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
    proc = start_encoder(
        out,
        size,
        fps,
        video,
        start,
        end - start,
        video_quality_crf,
        encoder_preset,
        audio_bitrate,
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


def render_pdf(pdf, width):
    """The first page of a PDF rendered as a BGR image width pixels wide."""
    stem = os.path.join("/tmp", f"slop_render_{os.getpid()}")
    subprocess.run(
        [
            "pdftoppm",
            "-png",
            "-singlefile",
            "-scale-to-x",
            str(width),
            "-scale-to-y",
            "-1",
            pdf,
            stem,
        ],
        check=True,
        stderr=subprocess.DEVNULL,
    )
    image = cv2.imread(stem + ".png")
    os.remove(stem + ".png")
    return image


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
    for _ in range(2):
        plot = render_pdf(plot_path, width)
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


def smooth_path(points, iterations=3):
    """Chaikin corner cutting: a smooth curve through a coarse polyline."""
    path = np.asarray(points, np.float32)
    for _ in range(iterations):
        a, b = path[:-1], path[1:]
        cut = np.empty((2 * len(a), 2), np.float32)
        cut[0::2], cut[1::2] = 0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b
        path = np.vstack([path[:1], cut, path[-1:]])
    return path


def partial_path(path, progress):
    """The leading part of a path covering a share progress of its length."""
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    lengths = np.concatenate([[0.0], np.cumsum(steps)])
    reach = progress * lengths[-1]
    k = int(np.searchsorted(lengths, reach, side="right"))
    if k >= len(path):
        return path
    share = (reach - lengths[k - 1]) / max(steps[k - 1], 1e-9)
    head = path[k - 1] + share * (path[k] - path[k - 1])
    return np.vstack([path[:k], head])


def caption_panel(size, title, text, title_bgr):
    """A white caption panel with a colored bold title and wrapped text."""
    margin_px = 48
    title_font_px = 42
    text_font_px = 31
    line_spacing = 1.3
    text_rgb = (45, 45, 45)
    regular_font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    bold_font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

    panel = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    title_font = ImageFont.truetype(bold_font, title_font_px)
    text_font = ImageFont.truetype(regular_font, text_font_px)
    draw.text((margin_px, 0), title, font=title_font, fill=title_bgr[::-1])
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=text_font) > size[0] - 2 * margin_px:
            lines.append(line)
            trial = word
        line = trial
    lines.append(line)
    y = title_font_px * line_spacing
    for line in lines:
        draw.text((margin_px, y), line, font=text_font, fill=text_rgb)
        y += text_font_px * line_spacing
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)


def flow_group(*paths, cells=(), duration_s=None):
    """One data flow group of a teaser step: paths drawn together and cells
    (x0, y0, x1, y1) filled together, over duration_s (default: the
    teaser's flow group duration)."""
    return {"paths": list(paths), "cells": list(cells), "duration_s": duration_s}


def teaser_steps():
    """The teaser steps: diagram, highlighted boxes, data flow groups (shown
    one after another), caption title and text, and color. Coordinates are
    pixels of the diagram rendered reference_width_px wide."""
    orange_bgr = (40, 90, 240)
    green_bgr = (95, 175, 60)
    blue_bgr = (220, 150, 50)
    nav_orange_bgr = (40, 140, 245)
    purple_bgr = (250, 80, 125)

    robot_to_inputs = [(195, 545), (190, 470), (215, 425), (262, 419)]
    repeat_group_s = 0.6
    history_cells = [(446, 574, 522, 650), (522, 574, 600, 650), (600, 574, 677, 650)]
    executed_cells = [(600, 865, 677, 941), (677, 865, 753, 941), (753, 865, 831, 941)]
    horizon_row_cells = [
        (x0, 327, x1, 400)
        for x0, x1 in itertools.pairwise((609, 687, 765, 842, 920, 997, 1075))
    ]

    inputs_to_history = [(540, 385), (590, 395), (630, 440), (638, 572)]
    history_to_policy = [(910, 609), (990, 612), (1045, 640), (1060, 682)]
    policy_to_actions = [(1058, 795), (1050, 860), (990, 900), (915, 905)]
    actions_to_wheels = [(628, 955), (620, 1010), (595, 1040), (562, 1048)]
    wheels_to_robot = [(235, 1050), (190, 1040), (170, 1010), (168, 985)]
    steps_to_buffer = [(713, 495), (720, 450), (770, 430), (832, 425)]
    buffer_to_batch = [(1095, 263), (1195, 263)]
    modes_to_transitions = []
    transitions_to_q = []
    q_to_targets = []
    for mode_y, q_y, (y0, y1), (t0, t1) in [
        (140, 135, (95, 185), (92, 178)),
        (357, 342, (302, 395), (300, 388)),
    ]:
        for y, t in [(y0, t0), (y1, t1)]:
            modes_to_transitions.append(
                [(1960, mode_y), (1990, (mode_y + y) / 2), (2010, y)]
            )
            transitions_to_q.append([(2262, y), (2300, (y + q_y) / 2), (2318, q_y)])
            q_to_targets.append([(2368, q_y), (2400, (q_y + t) / 2), (2430, t)])
    updates_to_reconstruction = [(1888, 492), (1888, 545)]
    chained_trajectory_edges_x = (1254, 1330, 1405, 1483, 1559, 1637, 1712, 1790, 1865)
    chained_trajectory_cells = [
        (x0, 151, x1, 227) for x0, x1 in itertools.pairwise(chained_trajectory_edges_x)
    ]
    reconstruction_edges_x = (2060, 2136, 2213, 2289, 2365, 2442, 2518)
    first_horizon_cells = [
        (x0, 712, x1, 787) for x0, x1 in itertools.pairwise(reconstruction_edges_x)
    ]
    second_horizon_cells = [
        (x0, 842, x1, 920) for x0, x1 in itertools.pairwise(reconstruction_edges_x[:3])
    ]
    padding_arrows = [
        [(2254, 597), (2479, 597)],
        [(2181, 849), (2479, 849)],
        [(2335, 1055), (2479, 1055)],
    ]
    reconstruction_to_batch = [(2030, 850), (2005, 880), (1995, 920), (1990, 950)]
    batch_to_policy = [(1583, 830), (1583, 760), (1583, 745), (1568, 745), (1130, 745)]

    goal_to_planner = [(712, 55), (585, 55)]
    planner_to_behavior = [(377, 52), (260, 52), (205, 75), (192, 125)]
    costmaps_to_planner = [(655, 208), (648, 170), (600, 158), (500, 150), (482, 120)]
    behavior_to_mppi = [(190, 440), (205, 495), (260, 514), (378, 514)]
    costmaps_to_mppi = [(657, 352), (650, 395), (560, 405), (475, 415), (462, 455)]
    pose_to_mppi = [(461, 665), (461, 575)]
    mppi_to_goals = [(545, 514), (650, 514)]
    goals_to_ditloco = [(1048, 514), (1155, 514)]
    proprioception_to_ditloco = [(1277, 665), (1277, 575)]
    ditloco_to_wheels = [(1400, 514), (1505, 514)]
    wheels_to_pids = [
        [(1945, 514), (2010, 490), (2040, 420), (2095, 378)],
        [(1945, 514), (2060, 480), (2178, 446), (2305, 395), (2380, 380)],
        [(1945, 514), (2010, 540), (2040, 610), (2095, 700)],
        [(1945, 514), (2060, 545), (2178, 573), (2305, 665), (2380, 700)],
    ]
    robot_feedback = [
        [
            (2316, 865),
            (2316, 890),
            (2316, 902),
            (2300, 902),
            (1293, 902),
            (1277, 902),
            (1277, 890),
            (1277, 796),
        ],
        [
            (2316, 865),
            (2316, 890),
            (2316, 902),
            (2300, 902),
            (476, 902),
            (460, 902),
            (460, 890),
            (460, 778),
        ],
    ]

    return [
        {
            "diagram": "training",
            "boxes": None,
            "flows": [],
            "title": "DiTLoCo",
            "text": "A diffusion transformer locomotion controller, trained online "
            "with off-policy RL from scratch, without any demonstrations.",
            "color": purple_bgr,
        },
        {
            "diagram": "training",
            "boxes": [(0, 25, 1140, 1105)],
            "flows": [
                # First prediction: the new observation is appended to the
                # history, the whole history conditions the prediction, and
                # the first F predicted actions are executed and stored.
                flow_group(robot_to_inputs),
                flow_group(inputs_to_history, cells=history_cells[-1:]),
                flow_group(cells=history_cells),
                flow_group(history_to_policy),
                flow_group(policy_to_actions),
                flow_group(cells=executed_cells),
                flow_group(actions_to_wheels),
                flow_group(wheels_to_robot),
                flow_group(steps_to_buffer, cells=horizon_row_cells[:3]),
                # Second prediction completes the horizon of P steps.
                *[
                    flow_group(path, duration_s=repeat_group_s)
                    for path in [
                        robot_to_inputs,
                        inputs_to_history,
                        history_to_policy,
                        policy_to_actions,
                        actions_to_wheels,
                        wheels_to_robot,
                    ]
                ],
                flow_group(
                    steps_to_buffer,
                    cells=horizon_row_cells[3:],
                    duration_s=repeat_group_s,
                ),
            ],
            "title": "1 · Sequence predictions",
            "text": "Each new observation is appended to the history of H "
            "observations, from which the policy predicts P actions and executes "
            "the next F. After P/F predictions, the P executed steps form one "
            "tracked horizon in the replay buffer.",
            "color": orange_bgr,
        },
        {
            "diagram": "training",
            "boxes": [(1200, 0, 2576, 487)],
            "flows": [
                flow_group(buffer_to_batch),
                flow_group(*modes_to_transitions),
                flow_group(*transitions_to_q),
                flow_group(*q_to_targets),
            ],
            "title": "2 · Mode-specific target action updates",
            "text": "Successful trajectories are clustered into behavior modes. "
            "Their Q-functions are updated on single-step transitions and "
            "improve the target actions.",
            "color": green_bgr,
        },
        {
            "diagram": "training",
            "boxes": [
                (1200, 500, 2576, 1196),
                (980, 680, 1140, 810),
                (1235, 140, 1885, 238),
            ],
            "flows": [
                flow_group(updates_to_reconstruction),
                # The trajectory chaining horizons 7 and 8 is split into two
                # independent horizons.
                flow_group(cells=chained_trajectory_cells[:6] + first_horizon_cells),
                flow_group(cells=chained_trajectory_cells[6:] + second_horizon_cells),
                flow_group(*padding_arrows),
                flow_group(reconstruction_to_batch),
                flow_group(batch_to_policy),
            ],
            "title": "3 · Horizon reconstruction",
            "text": "Causal horizons are rebuilt with the updated target actions: "
            "trajectories chaining several horizons are split by their IDs, and "
            "incomplete horizons are padded with the last value. They train the "
            "policy with a behavior cloning loss.",
            "color": blue_bgr,
        },
        {
            "diagram": "deployment",
            "boxes": [(0, 0, 990, 440), (0, 440, 600, 780)],
            "flows": [
                flow_group(goal_to_planner),
                flow_group(planner_to_behavior, costmaps_to_planner),
                flow_group(behavior_to_mppi, costmaps_to_mppi, pose_to_mppi),
            ],
            "title": "Deployment · Navigation",
            "text": "Navigation2 plans a global path to the goal pose with Theta*, "
            "and MPPI generates local base velocity goals.",
            "color": nav_orange_bgr,
        },
        {
            "diagram": "deployment",
            "boxes": [(600, 455, 1950, 790), (1950, 150, 2576, 870)],
            "flows": [
                flow_group(mppi_to_goals),
                flow_group(goals_to_ditloco, proprioception_to_ditloco),
                flow_group(ditloco_to_wheels),
                flow_group(*wheels_to_pids),
            ],
            "title": "Deployment · DiTLoCo",
            "text": "DiTLoCo turns the base velocity goals and proprioception into "
            "wheel velocity sequences for the four wheel PID speed loops.",
            "color": purple_bgr,
        },
        {
            "diagram": "deployment",
            "boxes": None,
            "flows": [flow_group(*robot_feedback)],
            "title": "Deployment · Real robot",
            "text": "Trained only in simulation and deployed zero-shot, with "
            "CPU-only inference on the robot.",
            "color": purple_bgr,
        },
    ]


def teaser_video(training_pdf, deployment_pdf, out):
    """--teaser: write a teaser video that walks through the training and
    deployment diagrams step by step. Each step highlights its part of the
    diagram, draws its data flow as growing lines with a moving dot and
    explains it in a caption below."""
    frame_size = (1920, 1080)
    fps = 30
    margin_px = 48
    caption_height_px = 200
    reference_width_px = 2576
    dimmed_share_of_white = 0.8
    box_edge_blur_px = 41
    transition_s = 0.6
    flow_group_s = 1.3
    step_hold_s = 1.8
    overview_hold_s = 3.0
    flow_width_px = 5
    flow_line_opacity = 0.85
    dot_radius_px = 12
    dot_rim_px = 4
    cell_fill_opacity = 0.45
    video_quality_crf = 22

    W, H = frame_size
    area_w, area_h = W - 2 * margin_px, H - caption_height_px - 2 * margin_px

    # Each diagram rendered to fit the area above the caption, centered.
    diagrams = {}
    for name, pdf in [("training", training_pdf), ("deployment", deployment_pdf)]:
        aspect = render_pdf(pdf, 100).shape[0] / 100
        width = min(area_w, round(area_h / aspect))
        image = render_pdf(pdf, width)
        canvas = np.full((H, W, 3), 255, np.uint8)
        x0 = (W - image.shape[1]) // 2
        y0 = margin_px + (area_h - image.shape[0]) // 2
        canvas[y0 : y0 + image.shape[0], x0 : x0 + image.shape[1]] = image
        dimmed = canvas * (1 - dimmed_share_of_white) + 255 * dimmed_share_of_white
        scale = image.shape[1] / reference_width_px
        diagrams[name] = (canvas.astype(np.float32), dimmed, x0, y0, scale)

    def to_frame(name, points):
        _, _, x0, y0, scale = diagrams[name]
        return smooth_path([(x0 + x * scale, y0 + y * scale) for x, y in points])

    def cell_to_frame(name, cell):
        _, _, x0, y0, scale = diagrams[name]
        cx0, cy0, cx1, cy1 = cell
        return [
            round(v)
            for v in (
                x0 + cx0 * scale,
                y0 + cy0 * scale,
                x0 + cx1 * scale,
                y0 + cy1 * scale,
            )
        ]

    def highlight(name, boxes):
        mask = np.zeros((H, W), np.float32)
        if boxes is None:
            mask[:] = 1
        for bx0, by0, bx1, by1 in boxes or []:
            (ax, ay), (bx, by) = (
                to_frame(name, [(bx0, by0)])[0],
                to_frame(name, [(bx1, by1)])[0],
            )
            mask[int(ay) : int(by), int(ax) : int(bx)] = 1
        mask = cv2.GaussianBlur(mask, (box_edge_blur_px, box_edge_blur_px), 0)
        return mask[..., None]

    steps = teaser_steps()
    for step in steps:
        step["mask"] = highlight(step["diagram"], step["boxes"])
        start = transition_s
        for group in step["flows"]:
            group["paths"] = [to_frame(step["diagram"], p) for p in group["paths"]]
            group["cells"] = [cell_to_frame(step["diagram"], c) for c in group["cells"]]
            group["duration_s"] = group["duration_s"] or flow_group_s
            group["start_s"], start = start, start + group["duration_s"]
        step["caption"] = caption_panel(
            (W, caption_height_px), step["title"], step["text"], step["color"]
        ).astype(np.float32)
        hold = step_hold_s if step["flows"] else overview_hold_s
        step["duration"] = start + hold

    def draw_step(step, t, mask):
        bright, dimmed = diagrams[step["diagram"]][:2]
        frame = dimmed * (1 - mask) + bright * mask
        frame[H - caption_height_px - margin_px // 2 : H - margin_px // 2] = step[
            "caption"
        ]
        progresses = [
            np.clip((t - g["start_s"]) / g["duration_s"], 0, 1) for g in step["flows"]
        ]
        for group, progress in zip(step["flows"], progresses):
            for cx0, cy0, cx1, cy1 in group["cells"]:
                opacity = cell_fill_opacity * progress
                frame[cy0:cy1, cx0:cx1] = (
                    frame[cy0:cy1, cx0:cx1] * (1 - opacity)
                    + np.array(step["color"], np.float32) * opacity
                )
        frame = frame.astype(np.uint8)
        lines, dots = frame.copy(), []
        for group, progress in zip(step["flows"], progresses):
            if progress <= 0:
                continue
            for path in group["paths"]:
                drawn = partial_path(path, progress)
                cv2.polylines(
                    lines,
                    [np.round(drawn).astype(np.int32)],
                    False,
                    step["color"],
                    flow_width_px,
                    cv2.LINE_AA,
                )
                if progress < 1:
                    dots.append(tuple(np.round(drawn[-1]).astype(int)))
        frame = cv2.addWeighted(
            lines, flow_line_opacity, frame, 1 - flow_line_opacity, 0
        )
        for dot in dots:
            cv2.circle(
                frame, dot, dot_radius_px + dot_rim_px, (255, 255, 255), -1, cv2.LINE_AA
            )
            cv2.circle(frame, dot, dot_radius_px, step["color"], -1, cv2.LINE_AA)
        return frame

    proc = start_encoder(out, frame_size, fps, video_quality_crf=video_quality_crf)
    previous = None
    for step in steps:
        for i in range(round(step["duration"] * fps)):
            t = i / fps
            fade = min(1.0, t / transition_s)
            mask = step["mask"]
            same_diagram = (
                previous is not None and previous["diagram"] == step["diagram"]
            )
            if same_diagram and fade < 1:
                mask = previous["mask"] * (1 - fade) + mask * fade
            frame = draw_step(step, t, mask)
            if previous is not None and fade < 1:
                last = draw_step(previous, previous["duration"], previous["mask"])
                frame = cv2.addWeighted(frame, fade, last, 1 - fade, 0)
            proc.stdin.write(frame.tobytes())
        previous = step
    proc.stdin.close()
    proc.wait()
    logger.info(f"written: {out}")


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
    teaser_files = {
        "training": "training_approach_cropped.pdf",
        "deployment": "deployment_integration_cropped.pdf",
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
    ap.add_argument("--teaser", action="store_true")
    args = ap.parse_args()

    if args.teaser:
        teaser_video(
            os.path.join(args.path, teaser_files["training"]),
            os.path.join(args.path, teaser_files["deployment"]),
            os.path.join(args.path, "teaser.mp4"),
        )
        sys.exit(0)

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
