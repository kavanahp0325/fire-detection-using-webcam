#!/usr/bin/env python3
"""
fire_detect_enhanced.py

Enhanced ready-to-run fire detection script with:
 - robust audio playback (simpleaudio / playsound / winsound fallbacks)
 - auto-generate alarm.wav if missing
 - motion verification to reduce false positives
 - snapshot saving on alert (default)
 - logging and CLI options

Usage examples:
  python fire_detect_enhanced.py --source 0 --alarm alarm.wav --snapshot
  python fire_detect_enhanced.py --source myvideo.mp4 --alarm alarm.wav --no-display

Author: ChatGPT (enhanced)
"""
import cv2
import numpy as np
import argparse
import threading
import time
import os
import sys
import shutil
import subprocess
import logging
from datetime import datetime
import wave
import struct

# --- Audio backend detection (simpleaudio preferred) ---
_SIMPLEAUDIO = False
_PLAYSOUND = False
_WINSOUND = False
try:
    import simpleaudio as sa
    _SIMPLEAUDIO = True
except Exception:
    _SIMPLEAUDIO = False

try:
    from playsound import playsound
    _PLAYSOUND = True
except Exception:
    _PLAYSOUND = False

if sys.platform.startswith('win'):
    try:
        import winsound
        _WINSOUND = True
    except Exception:
        _WINSOUND = False


# --- Helpers: generate a simple alarm tone if alarm file missing ---
def generate_alarm_wav(path, duration=1.0, freq=880.0, volume=0.5, sample_rate=44100):
    """Generate a mono WAV alarm tone (16-bit PCM). Overwrites only if not present."""
    if os.path.isfile(path):
        return
    logging.info("Generating alarm tone at %s", path)
    n_samples = int(sample_rate * duration)
    wav_file = wave.open(path, 'w')
    wav_file.setparams((1, 2, sample_rate, n_samples, 'NONE', 'not compressed'))
    max_amp = int(32767 * volume)
    for i in range(n_samples):
        t = float(i) / sample_rate
        sample = int(max_amp * np.sin(2 * np.pi * freq * t))
        wav_file.writeframes(struct.pack('<h', sample))
    wav_file.close()


def cleanup_old_archive(out_dir, keep_days=7, max_disk_percent=90):
    """Delete old saved files and remove oldest archive files when disk usage is too high."""
    if keep_days <= 0 and max_disk_percent <= 0:
        return
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        return
    valid_exts = {'.avi', '.mp4', '.mov', '.jpg', '.jpeg', '.png', '.log'}
    now = time.time()
    archive_files = []
    for name in os.listdir(out_dir):
        path = os.path.join(out_dir, name)
        if not os.path.isfile(path):
            continue
        if os.path.splitext(name)[1].lower() not in valid_exts:
            continue
        archive_files.append((os.path.getmtime(path), path))

    if keep_days > 0:
        cutoff = now - keep_days * 86400
        for mtime, path in list(archive_files):
            if mtime < cutoff:
                try:
                    os.remove(path)
                    logging.info("Deleted old archive file: %s", path)
                except Exception as e:
                    logging.warning("Could not delete %s: %s", path, e)

    if max_disk_percent > 0:
        try:
            usage = shutil.disk_usage(out_dir)
        except Exception as e:
            logging.warning("Disk usage check failed: %s", e)
            return
        archive_files = sorted(archive_files, key=lambda item: item[0])
        while usage.total > 0 and usage.used * 100 / usage.total > max_disk_percent and archive_files:
            _, oldest_path = archive_files.pop(0)
            try:
                os.remove(oldest_path)
                logging.info("Deleted oldest archive file to free disk space: %s", oldest_path)
            except Exception as e:
                logging.warning("Could not delete %s: %s", oldest_path, e)
            try:
                usage = shutil.disk_usage(out_dir)
            except Exception as e:
                logging.warning("Disk usage check failed after deletion: %s", e)
                break


def auto_calibrate_hsv(cap, sample_frames=100):
    """Capture sample frames and compute a warmer HSV detection range."""
    warm_samples = []
    for _ in range(sample_frames):
        ret, frame = cap.read()
        if not ret:
            break
        blurred = cv2.GaussianBlur(frame, (7, 7), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        warm_mask = (((hsv[:, :, 0] <= 35) | (hsv[:, :, 0] >= 160))
                     & (hsv[:, :, 1] >= 90)
                     & (hsv[:, :, 2] >= 100))
        coords = np.where(warm_mask)
        if coords[0].size < 30:
            continue
        warm_samples.append(hsv[coords])
    if not warm_samples:
        return (0, 120, 150), (35, 255, 255)
    warm_data = np.vstack(warm_samples)
    h_vals = warm_data[:, 0]
    s_vals = warm_data[:, 1]
    v_vals = warm_data[:, 2]
    lower_h = int(max(0, np.percentile(h_vals, 2) - 8))
    upper_h = int(min(179, np.percentile(h_vals, 98) + 8))
    lower_s = int(max(80, np.percentile(s_vals, 10) - 20))
    lower_v = int(max(90, np.percentile(v_vals, 10) - 30))
    lower = (lower_h, lower_s, lower_v)
    upper = (upper_h, 255, 255)
    logging.info("Auto-calibrated HSV lower=%s upper=%s", lower, upper)
    return lower, upper


# --- Alarm player ---
class AlarmPlayer:
    def __init__(self, alarm_path: str, prefer_backend: str = 'auto'):
        self.alarm_path = alarm_path
        self._stop_event = threading.Event()
        self._thread = None
        self.backend = None
        self._playobj = None  # for simpleaudio to stop early
        self._choose_backend(prefer_backend)

    def _choose_backend(self, prefer):
        # prefer: 'auto' | 'simpleaudio' | 'playsound' | 'winsound'
        order = []
        if prefer != 'auto':
            order = [prefer]
            order += [b for b in ('simpleaudio', 'playsound', 'winsound') if b not in order]
        else:
            order = ['simpleaudio', 'playsound', 'winsound']
        for b in order:
            if b == 'simpleaudio' and _SIMPLEAUDIO:
                self.backend = 'simpleaudio'
                return
            if b == 'playsound' and _PLAYSOUND:
                self.backend = 'playsound'
                return
            if b == 'winsound' and _WINSOUND:
                self.backend = 'winsound'
                return
        self.backend = None

    def _loop_simpleaudio(self):
        try:
            wave_obj = sa.WaveObject.from_wave_file(self.alarm_path)
        except Exception as e:
            logging.error("simpleaudio couldn't open file: %s", e)
            return
        while not self._stop_event.is_set():
            try:
                self._playobj = wave_obj.play()
                # wait while playing, but wake early if stop requested
                while self._playobj.is_playing() and not self._stop_event.is_set():
                    time.sleep(0.1)
                if self._stop_event.is_set():
                    try:
                        self._playobj.stop()
                    except Exception:
                        pass
                    break
            except Exception as e:
                logging.error("simpleaudio play error: %s", e)
                break

    def _loop_playsound(self):
        # playsound is blocking; run in loop until stop_event.
        while not self._stop_event.is_set():
            try:
                playsound(self.alarm_path)
            except Exception as e:
                logging.error("playsound error: %s", e)
                break
            # slight pause between repeats
            time.sleep(0.1)

    def _loop_winsound(self):
        # Use asynchronous loop if possible
        try:
            winsound.PlaySound(self.alarm_path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
        except Exception as e:
            logging.error("winsound play error: %s", e)
            return
        # wait until stop requested
        while not self._stop_event.is_set():
            time.sleep(0.2)
        # stop
        try:
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        if not os.path.isfile(self.alarm_path):
            logging.error("Alarm file not found: %s", self.alarm_path)
            return
        self._stop_event.clear()
        if self.backend == 'simpleaudio':
            self._thread = threading.Thread(target=self._loop_simpleaudio, daemon=True)
        elif self.backend == 'playsound':
            self._thread = threading.Thread(target=self._loop_playsound, daemon=True)
        elif self.backend == 'winsound':
            self._thread = threading.Thread(target=self._loop_winsound, daemon=True)
        else:
            # no backend, use ASCII bell fallback
            def beep_loop():
                while not self._stop_event.is_set():
                    print('\a', end='', flush=True)
                    time.sleep(0.5)
            self._thread = threading.Thread(target=beep_loop, daemon=True)
        self._thread.start()
        logging.info("Alarm started (backend=%s)", self.backend)

    def stop(self, wait: bool = False):
        if not self._thread:
            return
        self._stop_event.set()
        if self.backend == 'simpleaudio' and self._playobj:
            try:
                self._playobj.stop()
            except Exception:
                pass
        if wait:
            self._thread.join(timeout=5.0)
        logging.info("Alarm stopped")


# --- Fire detection + motion verification ---
def detect_fire_frame(frame, hsv_lower, hsv_upper, min_contour_area=80, brightness_thresh=100,
                      motion_mask=None, motion_ratio=0.02):
    """
    Return (detected_flag, mask, contours_info)
    contours_info = list of (cnt, area, mean_brightness, motion_ratio_inside)
    """
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    fire_hsv1 = cv2.inRange(hsv, np.array([0, 70, 100]), np.array([15, 255, 255]))
    fire_hsv2 = cv2.inRange(hsv, np.array([15, 70, 100]), np.array([35, 255, 255]))
    fire_hsv3 = cv2.inRange(hsv, np.array([160, 70, 100]), np.array([179, 255, 255]))
    fire_mask = cv2.bitwise_or(fire_hsv1, cv2.bitwise_or(fire_hsv2, fire_hsv3))
    mask_base = cv2.inRange(hsv, hsv_lower, hsv_upper)
    mask = cv2.bitwise_or(mask_base, fire_mask)

    b, g, r = cv2.split(blurred)
    red_diff = cv2.subtract(r, cv2.max(g, b))
    _, red_hot = cv2.threshold(red_diff, 30, 255, cv2.THRESH_BINARY)
    _, bright_r = cv2.threshold(r, 100, 255, cv2.THRESH_BINARY)
    heat_mask = cv2.bitwise_and(red_hot, bright_r)
    green_mask = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))

    mask = cv2.bitwise_or(mask, heat_mask)
    _, bright_mask = cv2.threshold(cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY), 125, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

    contours_info = []
    detected = False

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_contour_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        roi = gray[y:y+h, x:x+w]
        if roi.size == 0:
            continue

        mean_brightness = float(np.mean(roi))
        contour_mask = np.zeros_like(mask)
        cv2.drawContours(contour_mask, [cnt], -1, 255, -1)
        area_pixels = cv2.countNonZero(contour_mask)
        if area_pixels == 0:
            continue

        motion_ratio_inside = 1.0
        if motion_mask is not None:
            moving_pixels = cv2.countNonZero(cv2.bitwise_and(motion_mask, contour_mask))
            motion_ratio_inside = moving_pixels / float(area_pixels)

        red_pixels = cv2.countNonZero(cv2.bitwise_and(heat_mask, contour_mask))
        warm_pixels = cv2.countNonZero(cv2.bitwise_and(mask, contour_mask))
        bright_pixels = cv2.countNonZero(cv2.bitwise_and(bright_mask, contour_mask))
        green_pixels = cv2.countNonZero(cv2.bitwise_and(green_mask, contour_mask))

        red_ratio = red_pixels / float(area_pixels)
        warm_ratio = warm_pixels / float(area_pixels)
        bright_ratio = bright_pixels / float(area_pixels)
        green_ratio = green_pixels / float(area_pixels)

        if green_ratio > 0.20 and warm_ratio < 0.15 and red_ratio < 0.12:
            continue
        if bright_ratio < 0.10 and red_ratio < 0.08:
            continue

        hot_score = red_ratio * 1.8 + warm_ratio * 0.8 + bright_ratio * 0.5
        requires_motion = motion_mask is not None and motion_ratio_inside < max(motion_ratio, 0.02)

        fire_like = (
            mean_brightness >= brightness_thresh
            and hot_score >= 0.50
            and not requires_motion
        )
        matchstick_like = (
            mean_brightness >= brightness_thresh
            and area <= 2800
            and red_ratio >= 0.14
            and warm_ratio >= 0.12
            and bright_ratio >= 0.18
            and not requires_motion
        )
        large_fire_like = (
            mean_brightness >= max(95, brightness_thresh)
            and ((warm_ratio >= 0.12 and area >= 1800) or (red_ratio >= 0.10 and area >= 2200))
            and not requires_motion
        )
        forest_like = (
            mean_brightness >= 95
            and (warm_ratio >= 0.10 or red_ratio >= 0.10)
            and area >= 4200
            and not requires_motion
        )

        if fire_like or matchstick_like or large_fire_like or forest_like:
            detected = True
            contours_info.append((cnt, area, mean_brightness, motion_ratio_inside))

    return detected, mask, contours_info


def draw_results(frame, contours_info):
    for cnt, area, brightness, motion_r in contours_info:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
        txt = f"A:{int(area)} B:{int(brightness)} M:{motion_r:.2f}"
        cv2.putText(frame, txt, (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)


def overlay_timestamp(frame):
    overlay = frame.copy()
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    rect_h = 30
    rect_w = 360
    cv2.rectangle(overlay, (10, frame.shape[0] - rect_h - 10), (10 + rect_w, frame.shape[0] - 10), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    cv2.putText(frame, timestamp, (15, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return frame


def play_video_clip(clip_path):
    try:
        if sys.platform.startswith('win'):
            os.startfile(clip_path)
        elif sys.platform.startswith('darwin'):
            subprocess.Popen(['open', clip_path])
        else:
            subprocess.Popen(['xdg-open', clip_path])
    except Exception as e:
        logging.warning("Could not play clip %s: %s", clip_path, e)


# --- Main program ---
def parse_args():
    p = argparse.ArgumentParser(description="Enhanced real-time fire detection with alarm and snapshot saving")
    p.add_argument('--source', type=str, default='0', help='Video source: webcam index (0) or file path')
    p.add_argument('--alarm', type=str, default='alarm.wav', help='Path to alarm wav file')
    p.add_argument('--min-area', type=int, default=90, help='Minimum contour area in px')
    p.add_argument('--consec', type=int, default=3, help='Consecutive frames required to trigger alarm')
    p.add_argument('--brightness', type=int, default=95, help='Brightness threshold for ROI')
    p.add_argument('--motion-thresh', type=int, default=22, help='Motion pixel diff threshold (0-255)')
    p.add_argument('--motion-ratio', type=float, default=0.003, help='Minimum fraction of moving pixels inside contour')
    p.add_argument('--alarm-hold', type=float, default=3.0, help='Seconds to keep alarm active after the last detection')
    p.add_argument('--auto-calibrate', action='store_true', help='Capture a short camera sample to auto-tune HSV detection thresholds')
    p.add_argument('--calibrate-frames', type=int, default=100, help='Number of frames to sample when auto-calibrating')
    p.add_argument('--archive-days', type=int, default=7, help='Delete saved archive files older than this many days')
    p.add_argument('--archive-max-percent', type=int, default=90, help='Max disk usage percent before deleting oldest archive files')
    p.add_argument('--bg-history', type=int, default=500, help='Background subtraction history length')
    p.add_argument('--no-display', action='store_true', help='Disable GUI display (headless)')
    p.add_argument('--snapshot', dest='snapshot', action='store_true', help='Save snapshot image on alert (default)')
    p.add_argument('--no-snapshot', dest='snapshot', action='store_false', help='Disable snapshot image saving')
    p.add_argument('--record-clips', dest='record_clips', action='store_true', help='Record video clips when fire is detected')
    p.add_argument('--no-record-clips', dest='record_clips', action='store_false', help='Disable fire clip recording')
    p.add_argument('--play-clips', dest='play_clips', action='store_true', help='Open recorded fire clips after saving')
    p.add_argument('--clip-duration', type=float, default=5.0, help='Seconds to continue recording after fire is detected')
    p.set_defaults(snapshot=True, record_clips=False, play_clips=False)
    p.add_argument('--out-dir', type=str, default='output', help='Output directory for snapshots/logs')
    p.add_argument('--audio-backend', type=str, default='auto',
                   choices=['auto', 'simpleaudio', 'playsound', 'winsound'],
                   help='Preferred audio backend')
    p.add_argument('--log-file', type=str, default=None, help='Optional log file path')
    p.add_argument('--debug', action='store_true', help='Enable debug logging')
    return p.parse_args()


def main():
    args = parse_args()

    # logging
    level = logging.DEBUG if args.debug else logging.INFO
    handlers = [logging.StreamHandler(sys.stdout)]
    if args.log_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_file)) or '.', exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file))
    logging.basicConfig(level=level, format='[%(asctime)s] %(levelname)s: %(message)s', handlers=handlers)

    # ensure output dir exists
    os.makedirs(args.out_dir, exist_ok=True)
    cleanup_old_archive(args.out_dir, keep_days=args.archive_days, max_disk_percent=args.archive_max_percent)

    # ensure alarm file exists or generate
    alarm_path = args.alarm
    if not os.path.isabs(alarm_path):
        # try the working directory or output dir
        alt = os.path.join(args.out_dir, alarm_path)
        if os.path.isfile(alt):
            alarm_path = alt
    if not os.path.isfile(alarm_path):
        logging.warning("Alarm file not found at '%s'. Attempting to generate a simple alarm tone.", alarm_path)
        try:
            generate_alarm_wav(os.path.join(args.out_dir, os.path.basename(alarm_path)), duration=1.0)
            alarm_path = os.path.join(args.out_dir, os.path.basename(alarm_path))
            logging.info("Generated alarm tone at %s", alarm_path)
        except Exception as e:
            logging.error("Failed to generate alarm tone: %s", e)

    # create AlarmPlayer
    alarm_player = AlarmPlayer(alarm_path, prefer_backend=args.audio_backend)

    # open video source
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logging.error("Could not open video source: %s", source)
        sys.exit(1)

    # get fps & frame size
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0 or np.isnan(fps):
        fps = 20.0
        logging.debug("Could not detect FPS from source; defaulting to %.1f", fps)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    clip_writer = None
    clip_end_time = 0.0
    clip_path = None
    clip_codec = cv2.VideoWriter_fourcc(*'mp4v')
    clip_fps = fps
    clip_size = (frame_w, frame_h)

    # tuning: HSV for fire-like color (tweakable)
    hsv_lower = (0, 120, 150)
    hsv_upper = (35, 255, 255)

    prev_gray = None
    consec_counter = 0
    alarm_on = False
    last_detection_time = 0.0
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=args.bg_history, detectShadows=True)

    try:
        if args.auto_calibrate:
            logging.info("Running auto-calibration for %d frames...", args.calibrate_frames)
            hsv_lower, hsv_upper = auto_calibrate_hsv(cap, sample_frames=args.calibrate_frames)
        while True:
            ret, frame = cap.read()
            if not ret:
                logging.info("End of stream or cannot fetch frame.")
                break

            timestamp = time.time()

            # motion mask (requires prev_gray)
            blurred = cv2.GaussianBlur(frame, (7, 7), 0)
            gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
            motion_mask = None
            if prev_gray is not None:
                diff = cv2.absdiff(prev_gray, gray)
                _, motion_mask = cv2.threshold(diff, args.motion_thresh, 255, cv2.THRESH_BINARY)
                # morphological cleanup
                km = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, km, iterations=1)
                bg_mask = bg_subtractor.apply(frame)
                _, bg_mask = cv2.threshold(bg_mask, 244, 255, cv2.THRESH_BINARY)
                bg_mask = cv2.morphologyEx(bg_mask, cv2.MORPH_OPEN, km, iterations=1)
                motion_mask = cv2.bitwise_and(motion_mask, bg_mask)
            else:
                bg_subtractor.apply(frame)
            prev_gray = gray

            detected, mask, contours_info = detect_fire_frame(frame, hsv_lower, hsv_upper,
                                                               min_contour_area=args.min_area,
                                                               brightness_thresh=args.brightness,
                                                               motion_mask=motion_mask,
                                                               motion_ratio=args.motion_ratio)

            if detected:
                consec_counter += 1
                last_detection_time = timestamp
            else:
                consec_counter = max(0, consec_counter - 1)

            # Trigger alarm when enough consecutive frames
            if consec_counter >= args.consec and not alarm_on:
                event_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                logging.warning("ALERT: Fire detected at %s (consec=%d).", event_time, consec_counter)
                alarm_on = True
                if alarm_player:
                    alarm_player.start()
                if args.snapshot:
                    snap_time = datetime.now()
                    snap_name = snap_time.strftime("fire_snapshot_%Y%m%d_%H%M%S.jpg")
                    snap_path = os.path.join(args.out_dir, snap_name)
                    snapshot_frame = overlay_timestamp(frame.copy())
                    cv2.imwrite(snap_path, snapshot_frame)
                    logging.info("Saved snapshot at %s: %s", snap_time.strftime('%Y-%m-%d %H:%M:%S'), snap_path)

            if args.record_clips and consec_counter >= args.consec:
                if clip_writer is None:
                    clip_time = datetime.now()
                    clip_name = clip_time.strftime("fire_clip_%Y%m%d_%H%M%S.mp4")
                    clip_path = os.path.join(args.out_dir, clip_name)
                    clip_writer = cv2.VideoWriter(clip_path, clip_codec, clip_fps, clip_size, True)
                    if not clip_writer.isOpened():
                        logging.error("Failed to open video clip writer: %s", clip_path)
                        clip_writer = None
                        clip_path = None
                    else:
                        logging.info("Started recording clip: %s", clip_path)
                if clip_writer is not None:
                    clip_writer.write(frame)
                    clip_end_time = time.time() + args.clip_duration
            elif clip_writer is not None:
                if time.time() < clip_end_time:
                    clip_writer.write(frame)
                else:
                    clip_writer.release()
                    logging.info("Saved fire clip: %s", clip_path)
                    if args.play_clips and clip_path:
                        play_video_clip(clip_path)
                    clip_writer = None
                    clip_path = None

            # If alarm_on and no fire has been seen for a while, stop the alarm
            if alarm_on and (time.time() - last_detection_time) >= args.alarm_hold and consec_counter == 0:
                event_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                logging.info("CLEARED: Fire suspicion cleared at %s, stopping alarm.", event_time)
                if alarm_player:
                    alarm_player.stop()
                alarm_on = False

            # visualization
            if contours_info:
                draw_results(frame, contours_info)

            if not args.no_display:
                if alarm_on:
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (0, 0), (frame_w, 60), (0, 0, 255), -1)
                    alpha = 0.25
                    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
                    cv2.putText(frame, 'FIRE ALERT', (10, 40), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow('Frame', frame)
                cv2.imshow('Mask', mask)
                if motion_mask is not None:
                    cv2.imshow('Motion', motion_mask)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logging.info("User requested quit (q).")
                    break

    except KeyboardInterrupt:
        logging.info("Interrupted by user (KeyboardInterrupt).")
    finally:
        cap.release()
        if clip_writer is not None:
            clip_writer.release()
            logging.info("Saved fire clip: %s", clip_path)
            if args.play_clips and clip_path:
                play_video_clip(clip_path)
        cv2.destroyAllWindows()
        if alarm_player:
            alarm_player.stop(wait=True)
        logging.info("Exiting.")


if __name__ == '__main__':
    main() 