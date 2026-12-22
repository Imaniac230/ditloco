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


def teaser_coordinates():
    """Diagram coordinates of the teaser flow paths (x, y), cells and
    highlighted boxes (x0, y0, x1, y1), in pixels of the diagram rendered
    reference_width_px wide."""
    # Traced from the vector shapes of the diagram PDFs (pdftocairo SVG
    # outlines; arrow paths as shortest paths along the stroke ink).
    return {
        "trajectory_rows_x": 1240,
        "robot_to_inputs": [
            (182, 546),
            (182, 512),
            (184, 494),
            (188, 474),
            (197, 450),
            (206, 436),
            (218, 424),
            (225, 421),
            (240, 422),
            (248, 416),
            (252, 416),
        ],
        "history_cells": [
            (436, 574, 513, 652),
            (513, 574, 591, 652),
            (591, 574, 669, 652),
        ],
        "executed_cells": [
            (591, 870, 669, 948),
            (669, 870, 746, 948),
            (746, 870, 824, 948),
        ],
        "horizon_row_cells": [
            (601, 324, 678, 402),
            (678, 324, 756, 402),
            (756, 324, 834, 402),
            (834, 324, 911, 402),
            (911, 324, 989, 402),
            (989, 324, 1067, 402),
        ],
        "inputs_to_history": [
            (546, 412),
            (548, 414),
            (561, 415),
            (570, 417),
            (585, 424),
            (602, 442),
            (610, 452),
            (618, 470),
            (626, 500),
            (628, 520),
            (630, 544),
            (632, 548),
            (632, 568),
        ],
        "history_to_policy": [
            (910, 610),
            (912, 612),
            (950, 614),
            (966, 617),
            (972, 617),
            (974, 618),
            (990, 622),
            (1008, 628),
            (1027, 639),
            (1044, 656),
            (1050, 666),
            (1054, 676),
            (1060, 682),
        ],
        "policy_to_actions": [
            (1058, 795),
            (1056, 820),
            (1050, 836),
            (1043, 850),
            (1038, 858),
            (1018, 876),
            (996, 891),
            (968, 902),
            (950, 904),
            (941, 906),
            (930, 906),
            (928, 904),
            (915, 905),
        ],
        "actions_to_wheels": [
            (628, 955),
            (628, 974),
            (628, 979),
            (626, 981),
            (626, 987),
            (620, 1005),
            (620, 1008),
            (612, 1022),
            (594, 1040),
            (588, 1042),
            (580, 1042),
            (577, 1044),
            (562, 1048),
        ],
        "wheels_to_robot": [
            (234, 1050),
            (217, 1046),
            (210, 1044),
            (194, 1030),
            (188, 1020),
            (182, 1002),
            (176, 995),
            (176, 982),
            (174, 982),
            (168, 982),
        ],
        "steps_to_buffer": [
            (714, 494),
            (716, 480),
            (728, 468),
            (740, 464),
            (750, 462),
            (792, 456),
            (812, 451),
            (820, 444),
            (820, 438),
            (830, 428),
            (832, 425),
        ],
        "buffer_to_batch": [
            (1095, 263),
            (1172, 263),
            (1175, 260),
            (1178, 260),
            (1180, 263),
            (1195, 263),
        ],
        "modes_to_transitions": [
            [
                (1964, 138),
                (1972, 136),
                (1978, 128),
                (1982, 123),
                (1982, 120),
                (1986, 113),
                (1990, 110),
                (1992, 110),
                (2006, 95),
            ],
            [
                (1964, 138),
                (1970, 138),
                (1980, 148),
                (1986, 164),
                (1990, 167),
                (1992, 167),
                (2000, 174),
                (2006, 183),
            ],
            [
                (1964, 357),
                (1970, 357),
                (1980, 348),
                (1987, 322),
                (2000, 310),
                (2006, 302),
            ],
            [
                (1964, 357),
                (1965, 358),
                (1972, 360),
                (1988, 377),
                (1991, 377),
                (2006, 392),
            ],
        ],
        "transitions_to_q": [
            [
                (2263, 94),
                (2271, 94),
                (2284, 106),
                (2287, 114),
                (2292, 120),
                (2295, 120),
                (2310, 134),
            ],
            [
                (2262, 185),
                (2272, 182),
                (2280, 175),
                (2284, 168),
                (2288, 157),
                (2293, 152),
                (2295, 152),
                (2305, 142),
                (2310, 134),
            ],
            [
                (2262, 302),
                (2272, 302),
                (2282, 313),
                (2287, 322),
                (2292, 327),
                (2295, 327),
                (2310, 342),
            ],
            [
                (2262, 394),
                (2272, 391),
                (2282, 381),
                (2289, 364),
                (2293, 360),
                (2295, 360),
                (2304, 351),
                (2310, 342),
            ],
        ],
        "q_to_targets": [
            [
                (2386, 135),
                (2392, 135),
                (2402, 125),
                (2406, 112),
                (2422, 98),
                (2429, 92),
            ],
            [
                (2386, 135),
                (2392, 137),
                (2402, 146),
                (2408, 162),
                (2412, 166),
                (2417, 168),
                (2428, 179),
            ],
            [(2386, 342), (2392, 342), (2402, 332), (2407, 320), (2428, 300)],
            [
                (2386, 342),
                (2388, 344),
                (2392, 344),
                (2402, 355),
                (2408, 370),
                (2428, 389),
            ],
        ],
        "updates_to_reconstruction": [
            (1888, 492),
            (1888, 521),
            (1886, 524),
            (1886, 526),
            (1888, 528),
            (1888, 545),
        ],
        "chained_trajectory_cells": [
            (1253, 147, 1331, 225),
            (1331, 147, 1408, 225),
            (1408, 147, 1486, 225),
            (1486, 147, 1564, 225),
            (1564, 147, 1641, 225),
            (1641, 147, 1719, 225),
            (1719, 147, 1797, 225),
            (1797, 147, 1875, 225),
        ],
        "first_horizon_cells": [
            (2067, 713, 2145, 791),
            (2145, 713, 2223, 791),
            (2223, 713, 2300, 791),
            (2300, 713, 2378, 791),
            (2378, 713, 2456, 791),
            (2456, 713, 2534, 791),
        ],
        "second_horizon_cells": [(2067, 849, 2145, 927), (2145, 849, 2223, 927)],
        "padding_arrows": [
            [(2260, 598), (2268, 590), (2274, 588), (2478, 588), (2479, 588)],
            [(2186, 824), (2196, 820), (2478, 820), (2479, 821)],
            [(2341, 1061), (2352, 1056), (2479, 1055)],
        ],
        "reconstruction_to_batch": [
            (2035, 875),
            (2032, 875),
            (2022, 885),
            (2016, 909),
            (2014, 936),
            (2008, 941),
            (2008, 950),
        ],
        "batch_to_policy": [
            (1583, 830),
            (1583, 758),
            (1582, 754),
            (1574, 747),
            (1571, 746),
            (1151, 746),
            (1148, 744),
            (1146, 744),
            (1144, 745),
            (1130, 745),
        ],
        "goal_to_planner": [
            (710, 55),
            (614, 55),
            (612, 58),
            (609, 58),
            (606, 55),
            (585, 55),
        ],
        "planner_to_behavior": [
            (376, 52),
            (354, 52),
            (352, 50),
            (349, 50),
            (346, 53),
            (312, 53),
            (280, 55),
            (253, 60),
            (236, 65),
            (220, 74),
            (202, 91),
            (202, 102),
            (196, 108),
            (192, 125),
        ],
        "costmaps_to_planner": [
            (655, 208),
            (654, 196),
            (651, 185),
            (638, 172),
            (625, 167),
            (613, 164),
            (588, 160),
            (544, 158),
            (530, 156),
            (514, 151),
            (504, 150),
            (496, 142),
            (496, 138),
            (489, 132),
            (482, 120),
        ],
        "behavior_to_mppi": [
            (190, 440),
            (194, 456),
            (194, 462),
            (200, 468),
            (202, 472),
            (223, 493),
            (236, 500),
            (255, 506),
            (274, 510),
            (296, 513),
            (346, 514),
            (349, 518),
            (352, 518),
            (355, 514),
            (378, 514),
        ],
        "costmaps_to_mppi": [
            (656, 353),
            (654, 374),
            (652, 378),
            (638, 392),
            (620, 398),
            (554, 406),
            (524, 408),
            (492, 413),
            (484, 417),
            (476, 425),
            (476, 430),
            (468, 438),
            (462, 454),
        ],
        "pose_to_mppi": [
            (461, 665),
            (461, 606),
            (458, 602),
            (458, 600),
            (461, 596),
            (461, 575),
        ],
        "mppi_to_goals": [
            (545, 514),
            (620, 514),
            (624, 517),
            (626, 517),
            (629, 514),
            (650, 514),
        ],
        "goals_to_ditloco": [
            (1048, 514),
            (1125, 514),
            (1128, 516),
            (1130, 516),
            (1133, 514),
            (1155, 514),
        ],
        "proprioception_to_ditloco": [
            (1277, 665),
            (1277, 604),
            (1274, 602),
            (1274, 598),
            (1277, 596),
            (1277, 575),
        ],
        "ditloco_to_wheels": [
            (1400, 514),
            (1476, 514),
            (1478, 516),
            (1482, 516),
            (1484, 514),
            (1505, 514),
        ],
        "wheels_to_pids": [
            [
                (1945, 514),
                (1952, 511),
                (1964, 510),
                (1986, 499),
                (2004, 480),
                (2012, 466),
                (2032, 428),
                (2044, 408),
                (2068, 386),
                (2084, 386),
                (2095, 378),
            ],
            [
                (1945, 514),
                (1953, 512),
                (1970, 512),
                (1971, 513),
                (2002, 513),
                (2036, 508),
                (2072, 499),
                (2092, 492),
                (2125, 478),
                (2172, 452),
                (2189, 442),
                (2206, 435),
                (2257, 409),
                (2278, 400),
                (2302, 392),
                (2332, 384),
                (2344, 382),
                (2352, 382),
                (2355, 384),
                (2361, 384),
                (2373, 382),
                (2376, 379),
                (2380, 379),
            ],
            [
                (1945, 514),
                (1960, 516),
                (1975, 522),
                (1988, 531),
                (1998, 540),
                (2014, 574),
                (2034, 638),
                (2041, 656),
                (2048, 669),
                (2068, 689),
                (2086, 689),
                (2095, 700),
            ],
            [
                (1945, 514),
                (1960, 516),
                (1966, 518),
                (1992, 518),
                (2016, 522),
                (2054, 536),
                (2057, 540),
                (2063, 540),
                (2081, 550),
                (2090, 552),
                (2123, 574),
                (2207, 639),
                (2250, 666),
                (2277, 678),
                (2310, 690),
                (2338, 695),
                (2352, 695),
                (2355, 692),
                (2363, 692),
                (2380, 700),
            ],
        ],
        "robot_feedback": [
            [
                (2316, 871),
                (2316, 889),
                (2304, 902),
                (1288, 902),
                (1279, 892),
                (1277, 886),
                (1277, 816),
                (1274, 814),
                (1274, 810),
                (1277, 808),
                (1277, 796),
            ],
            [
                (2316, 871),
                (2316, 889),
                (2304, 902),
                (472, 902),
                (462, 891),
                (460, 886),
                (460, 803),
                (458, 800),
                (458, 798),
                (460, 795),
                (460, 778),
            ],
        ],
        "sequence_boxes": [(0, 25, 1140, 1108)],
        "target_update_boxes": [(1199, 0, 2576, 489)],
        "reconstruction_boxes": [
            (1199, 495, 2576, 1196),
            (989, 700, 1127, 792),
            (1247, 141, 1881, 231),
        ],
        "navigation_boxes": [
            (0, 0, 990, 445),
            (0, 445, 543, 600),
            (320, 600, 600, 775),
        ],
        "ditloco_boxes": [
            (543, 452, 1940, 572),
            (1080, 566, 1476, 785),
            (1938, 150, 2576, 870),
        ],
    }


def teaser_steps():
    """The teaser steps: diagram, highlighted boxes, data flow groups (shown
    one after another), caption title and text, color, and whether new dots
    wait at their start (default: yes)."""
    orange_bgr = (40, 90, 240)
    green_bgr = (95, 175, 60)
    blue_bgr = (220, 150, 50)
    nav_orange_bgr = (40, 140, 245)
    purple_bgr = (250, 80, 125)

    repeat_group_s = 0.6
    xy = teaser_coordinates()

    def continued(path, via=()):
        """A flow path whose dot comes from the previous group's dot, through
        the diagram element connecting them (straight, or over the via
        points), instead of starting anew."""
        return {"continued": path, "via": list(via)}

    def flow_group(*paths, cells=(), duration_s=None):
        """One data flow group: paths drawn together (each with a new dot at
        its start, unless continued) and cells (x0, y0, x1, y1) filled
        together, over duration_s (default: the teaser's flow group
        duration)."""
        return {"paths": list(paths), "cells": list(cells), "duration_s": duration_s}

    def middle(cell):
        x0, y0, x1, y1 = cell
        return ((x0 + x1) / 2, (y0 + y1) / 2)

    history_through_window = continued(
        xy["history_to_policy"], via=[middle(xy["history_cells"][-1])]
    )
    actions_through_window = continued(
        xy["actions_to_wheels"], via=[middle(xy["executed_cells"][0])]
    )

    goals_through_ditloco = continued(
        xy["ditloco_to_wheels"], via=[xy["goals_to_ditloco"][-1]]
    )
    goal_through_planner = continued(
        xy["planner_to_behavior"], via=[xy["goal_to_planner"][-1]]
    )

    def between_trajectories(path):
        return continued(path, via=[(xy["trajectory_rows_x"], path[0][1])])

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
            "boxes": xy["sequence_boxes"],
            "flows": [
                # First prediction.
                flow_group(xy["robot_to_inputs"]),
                flow_group(
                    continued(xy["inputs_to_history"]), cells=xy["history_cells"][-1:]
                ),
                flow_group(cells=xy["history_cells"]),
                flow_group(history_through_window),
                flow_group(continued(xy["policy_to_actions"])),
                flow_group(cells=xy["executed_cells"]),
                flow_group(actions_through_window),
                flow_group(continued(xy["wheels_to_robot"])),
                flow_group(xy["steps_to_buffer"], cells=xy["horizon_row_cells"][:3]),
                # Second prediction.
                flow_group(xy["robot_to_inputs"], duration_s=repeat_group_s),
                *[
                    flow_group(path, duration_s=repeat_group_s)
                    for path in [
                        continued(xy["inputs_to_history"]),
                        history_through_window,
                        continued(xy["policy_to_actions"]),
                        actions_through_window,
                        continued(xy["wheels_to_robot"]),
                    ]
                ],
                flow_group(
                    xy["steps_to_buffer"],
                    cells=xy["horizon_row_cells"][3:],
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
            "boxes": xy["target_update_boxes"],
            "flows": [
                flow_group(xy["buffer_to_batch"]),
                flow_group(*map(between_trajectories, xy["modes_to_transitions"])),
                flow_group(*map(continued, xy["transitions_to_q"])),
                flow_group(*map(continued, xy["q_to_targets"])),
            ],
            "title": "2 · Mode-specific target action updates",
            "text": "Successful trajectories are clustered into behavior modes. "
            "Their Q-functions are updated on single-step transitions and "
            "improve the target actions.",
            "color": green_bgr,
        },
        {
            "diagram": "training",
            "boxes": xy["reconstruction_boxes"],
            "flows": [
                flow_group(xy["updates_to_reconstruction"]),
                flow_group(
                    cells=xy["chained_trajectory_cells"][:6] + xy["first_horizon_cells"]
                ),
                flow_group(
                    cells=xy["chained_trajectory_cells"][6:]
                    + xy["second_horizon_cells"]
                ),
                flow_group(*xy["padding_arrows"]),
                flow_group(xy["reconstruction_to_batch"]),
                flow_group(xy["batch_to_policy"]),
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
            "new_dots_wait": False,
            "boxes": xy["navigation_boxes"],
            "flows": [
                flow_group(xy["goal_to_planner"], xy["costmaps_to_planner"]),
                flow_group(goal_through_planner),
                flow_group(
                    continued(xy["behavior_to_mppi"]),
                    xy["costmaps_to_mppi"],
                    xy["pose_to_mppi"],
                ),
            ],
            "title": "Deployment · Navigation",
            "text": "Navigation2 plans a global path to the goal pose with Theta*, "
            "and MPPI generates local base velocity goals.",
            "color": nav_orange_bgr,
        },
        {
            "diagram": "deployment",
            "new_dots_wait": False,
            "boxes": xy["ditloco_boxes"],
            "flows": [
                flow_group(xy["mppi_to_goals"]),
                flow_group(
                    continued(xy["goals_to_ditloco"]), xy["proprioception_to_ditloco"]
                ),
                flow_group(goals_through_ditloco),
                flow_group(*map(continued, xy["wheels_to_pids"])),
            ],
            "title": "Deployment · DiTLoCo",
            "text": "DiTLoCo turns the base velocity goals and proprioception into "
            "wheel velocity sequences for the four wheel PID speed loops.",
            "color": purple_bgr,
        },
        {
            "diagram": "deployment",
            "new_dots_wait": False,
            "boxes": None,
            "flows": [flow_group(*xy["robot_feedback"])],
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
    new_dot_wait_s = 0.4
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

    def smooth_path(points, iterations=3):
        """Chaikin corner cutting: a smooth curve through a coarse polyline."""
        path = np.asarray(points, np.float32)
        for _ in range(iterations):
            a, b = path[:-1], path[1:]
            cut = np.empty((2 * len(a), 2), np.float32)
            cut[0::2], cut[1::2] = 0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b
            path = np.vstack([path[:1], cut, path[-1:]])
        return path

    def dot_track(lead, path):
        """The way of a flow dot: along the lead points (from where the previous
        dot ended; none for a new dot) to the path start, then along the path,
        which is drawn as a line."""
        full = np.vstack([*lead, path]).astype(np.float32) if lead else path
        lengths = np.linalg.norm(np.diff(full, axis=0), axis=1)
        lead_length = float(lengths[: len(lead)].sum())
        line_length = float(lengths[len(lead) :].sum())
        return {
            "path": full,
            "length": lead_length + line_length,
            "lead_length": lead_length,
            "line": path,
            "line_length": line_length,
        }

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

    def to_frame(name, points, smooth=True):
        _, _, x0, y0, scale = diagrams[name]
        points = [(x0 + x * scale, y0 + y * scale) for x, y in points]
        return smooth_path(points) if smooth else np.array(points, np.float32)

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
        # A continued path's dot comes from the nearest dot of the previous
        # group with paths; other paths start a new dot. Groups that only fill
        # cells leave the dots where they are.
        start, ends = transition_s, []
        for group in step["flows"]:
            group["cells"] = [cell_to_frame(step["diagram"], c) for c in group["cells"]]
            group["tracks"] = []
            for path in group["paths"]:
                lead = []
                if isinstance(path, dict):
                    via = to_frame(step["diagram"], path["via"], smooth=False)
                    path = to_frame(step["diagram"], path["continued"])
                    if ends:
                        first = via[0] if len(via) else path[0]
                        nearest = min(ends, key=lambda e: np.linalg.norm(e - first))
                        lead = [nearest, *via]
                else:
                    path = to_frame(step["diagram"], path)
                group["tracks"].append(dot_track(lead, path))
            if group["tracks"]:
                ends = [track["path"][-1] for track in group["tracks"]]
            # New dots wait briefly at their start before moving.
            new_dot = any(track["lead_length"] == 0 for track in group["tracks"])
            waits = new_dot and step.get("new_dots_wait", True)
            group["wait_s"] = new_dot_wait_s if waits else 0.0
            group["duration_s"] = (group["duration_s"] or flow_group_s) + group[
                "wait_s"
            ]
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
            np.clip(
                (t - g["start_s"] - g["wait_s"]) / (g["duration_s"] - g["wait_s"]), 0, 1
            )
            for g in step["flows"]
        ]
        for group, progress in zip(step["flows"], progresses):
            for cx0, cy0, cx1, cy1 in group["cells"]:
                opacity = cell_fill_opacity * progress
                frame[cy0:cy1, cx0:cx1] = (
                    frame[cy0:cy1, cx0:cx1] * (1 - opacity)
                    + np.array(step["color"], np.float32) * opacity
                )
        frame = frame.astype(np.uint8)
        lines, current = frame.copy(), None
        for group, progress in zip(step["flows"], progresses):
            if t < group["start_s"] or not group["tracks"]:
                continue
            current = (group, progress)
            for track in group["tracks"]:
                reach = progress * track["length"] - track["lead_length"]
                share = np.clip(reach / track["line_length"], 0, 1)
                if share <= 0:
                    continue
                cv2.polylines(
                    lines,
                    [np.round(partial_path(track["line"], share)).astype(np.int32)],
                    False,
                    step["color"],
                    flow_width_px,
                    cv2.LINE_AA,
                )
        # The dots of the latest started group, kept at their ends until the
        # next group moves them on.
        dots = []
        if current is not None:
            group, progress = current
            for track in group["tracks"]:
                head = partial_path(track["path"], progress)[-1]
                dots.append(tuple(np.round(head).astype(int)))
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
