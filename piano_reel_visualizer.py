#!/usr/bin/env python3
"""
Dual-Ball Piano-Roll MIDI Reel Visualizer (1080x1920, 60 FPS, MP4 + Audio)
==========================================================================
Headless, 100% free standalone Python script for Google Colab or local Python 3.10+.
Generates a 9:16 vertical video with synchronized piano audio (FluidSynth .sf2
when provided & installed, or built-in NumPy polyphonic warm-piano synthesizer).
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import mido
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ==============================================================================
# CONFIGURATION (Edit these directly in Google Colab or override via CLI flags)
# ==============================================================================
MIDI_PATH: str | None = None          # Path to .mid file, or None for 15s Sample Song Mode
SOUNDFONT_PATH: str | None = None     # Optional path to .sf2 SoundFont (requires fluidsynth)
OUTPUT_PATH: str = "piano_reel.mp4"   # Output MP4 file path

HOOK_TEXT: str = "GUESS THE SONG"     # Shown for first 4 seconds with smooth fade-out
SONG_TITLE: str = "SAMPLE MELODY"     # Revealed with smooth fade-in near the end

FPS: int = 60
RESOLUTION: tuple[int, int] = (1080, 1920)  # (width, height) - 9:16 vertical Reel

# Visual & Physics Tuning
PLAYHEAD_X_RATIO: float = 0.34        # Playhead at 34% width (~367 px)
SCROLL_SPEED: float = 430.0           # Pixels per second (right-to-left)
LEAD_IN_SEC: float = 0.85             # Glide-in before first note hits playhead
TAIL_SEC: float = 1.65                # Post-last-note tail for reverb & title reveal

BALL_RADIUS: int = 20
GRAVITY_ARC_K: float = 680.0          # Controls parabolic arc steepness (~1/8 * g)
MAX_ARC_HEIGHT: float = 210.0         # Clamped max parabolic height (pixels)
MIN_ARC_HEIGHT: float = 22.0          # Minimum hop height on rapid notes (pixels)
TRAIL_DURATION: float = 0.50          # Comet trail lifetime in seconds
RIPPLE_DURATION: float = 0.35         # Impact oval ripple lifetime in seconds

BAR_HEIGHT: int = 30
BAR_CORNER_RADIUS: int = 11
BAR_GLOW_PAD: int = 18

SAMPLE_RATE: int = 44100              # Audio sample rate (Hz)
FFMPEG_PRESET: str = "medium"         # "fast", "medium", or "slow"
FFMPEG_CRF: int = 18                  # Visually lossless quality (lower = higher quality)

# Pitch-class color palette (C through B): vibrant neon tones
PITCH_CLASS_NAMES: list[str] = [
    "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"
]
PITCH_CLASS_COLORS: list[tuple[int, int, int]] = [
    (0, 229, 255),    # C  - Electric Cyan
    (99, 102, 241),   # C# - Indigo Glow
    (255, 224, 51),   # D  - Bright Yellow
    (255, 138, 43),   # Eb - Tangerine
    (74, 246, 118),   # E  - Lime Green
    (168, 85, 247),   # F  - Vivid Violet
    (255, 56, 152),   # F# - Hot Pink
    (56, 189, 248),   # G  - Sky Blue
    (244, 63, 94),    # Ab - Crimson Rose
    (163, 230, 53),   # A  - Acid Lime
    (232, 121, 249),  # Bb - Orchid Magenta
    (45, 212, 191),   # B  - Aqua Mint
]


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================
@dataclass
class NoteEvent:
    start: float      # Seconds (shifted by LEAD_IN_SEC)
    end: float        # Seconds
    pitch: int        # MIDI note 0..127
    velocity: int     # MIDI velocity 1..127
    track: int        # 0 = Melody (upper half), 1 = Bass (lower half)
    y_center: float = 0.0


@dataclass
class BounceTarget:
    time: float       # Contact time (note start)
    ball_y: float     # Ball center y at contact (bar_top_y - BALL_RADIUS)
    bar_top_y: float  # Top edge y of the struck note bar


@dataclass
class Ripple:
    x: float
    y: float
    born: float
    color: tuple[int, int, int]


# ==============================================================================
# BUILT-IN SAMPLE SONG GENERATOR (15-SECOND 2-TRACK PIANO MIDI)
# ==============================================================================
def create_sample_midi(dest_path: str) -> str:
    """
    Generates a clean, recognizable 15-second 2-track piano MIDI
    (Canon-inspired progression in C major at 128 BPM = 32 beats = 15.0s).
    Track 1: Melody (upper register)
    Track 2: Bass / Harmony (lower register)
    """
    mid = mido.MidiFile(ticks_per_beat=480)
    tpb = mid.ticks_per_beat
    bpm = 128
    tempo = mido.bpm2tempo(bpm)

    # Track 0: Conductor / Tempo
    conductor = mido.MidiTrack()
    conductor.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    conductor.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    mid.tracks.append(conductor)

    def notes_to_track(name: str, channel: int, events: list[tuple[int, float, float, int]]) -> mido.MidiTrack:
        track = mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name=name, time=0))
        track.append(mido.Message("program_change", program=0, channel=channel, time=0))

        raw_msgs: list[tuple[int, int, mido.Message]] = []
        for pitch, beat_start, beat_dur, vel in events:
            t_on = int(round(beat_start * tpb))
            t_off = int(round((beat_start + beat_dur) * tpb))
            raw_msgs.append((t_on, 1, mido.Message("note_on", note=pitch, velocity=vel, channel=channel, time=0)))
            raw_msgs.append((t_off, 0, mido.Message("note_off", note=pitch, velocity=0, channel=channel, time=0)))

        raw_msgs.sort(key=lambda item: (item[0], item[1]))
        last_tick = 0
        for abs_tick, _, msg in raw_msgs:
            delta = max(0, abs_tick - last_tick)
            track.append(msg.copy(time=delta))
            last_tick = abs_tick
        track.append(mido.MetaMessage("end_of_track", time=0))
        return track

    # Track 1: Melody (32 beats = 15.0s at 128 BPM)
    # Bars 1-2: lyrical half-note theme -> dramatic high arcs
    # Bars 3-4: quarter-note descent -> medium rhythmic arcs
    # Bars 5-8: bright eighth-note cascade -> crisp quick hops + final resolution
    melody_events: list[tuple[int, float, float, int]] = [
        # Bar 1 (C) & Bar 2 (G -> Am -> Em)
        (76, 0.0, 1.9, 98),   # E5
        (74, 2.0, 1.9, 94),   # D5
        (72, 4.0, 1.9, 96),   # C5
        (71, 6.0, 1.9, 92),   # B4
        # Bar 3 (F) & Bar 4 (C -> F -> G)
        (69, 8.0, 1.9, 94),   # A4
        (67, 10.0, 1.9, 90),  # G4
        (69, 12.0, 1.9, 95),  # A4
        (71, 14.0, 1.9, 98),  # B4
        # Bar 5-6: Flowing quarter & eighth motion
        (72, 16.0, 0.9, 102), (76, 17.0, 0.9, 96), (79, 18.0, 0.9, 104), (76, 19.0, 0.9, 95),
        (74, 20.0, 0.9, 98),  (71, 21.0, 0.9, 92), (74, 22.0, 0.9, 96),  (79, 23.0, 0.9, 104),
        # Bar 7: Fast eighth-note cascade
        (77, 24.0, 0.45, 98), (76, 24.5, 0.45, 94), (74, 25.0, 0.45, 96), (72, 25.5, 0.45, 92),
        (74, 26.0, 0.45, 98), (76, 26.5, 0.45, 96), (77, 27.0, 0.45, 100), (79, 27.5, 0.45, 104),
        # Bar 8: Peak & warm cadence on C5/C6
        (81, 28.0, 0.9, 106), (79, 29.0, 0.9, 100), (76, 30.0, 0.9, 98), (72, 31.0, 1.0, 108),
    ]

    # Track 2: Bass / Harmony (rolling arpeggiated foundation, 32 beats)
    bass_patterns = [
        # (bar_start_beat, [pitches per 0.5 beat or 1 beat])
        (0.0,  [(48, 1.0), (55, 1.0), (60, 1.0), (55, 1.0)]),  # C
        (4.0,  [(43, 1.0), (50, 1.0), (55, 1.0), (59, 1.0)]),  # G
        (8.0,  [(45, 1.0), (52, 1.0), (57, 1.0), (52, 1.0)]),  # Am
        (12.0, [(40, 1.0), (47, 1.0), (55, 1.0), (47, 1.0)]),  # Em
        (16.0, [(41, 0.5), (48, 0.5), (53, 0.5), (57, 0.5), (41, 0.5), (48, 0.5), (53, 0.5), (57, 0.5)]),  # F
        (20.0, [(43, 0.5), (50, 0.5), (55, 0.5), (59, 0.5), (43, 0.5), (50, 0.5), (55, 0.5), (59, 0.5)]),  # G
        (24.0, [(45, 0.5), (52, 0.5), (57, 0.5), (52, 0.5), (41, 0.5), (48, 0.5), (53, 0.5), (48, 0.5)]),  # Am -> F
        (28.0, [(43, 0.5), (50, 0.5), (55, 0.5), (59, 0.5), (48, 2.0)]),                                   # G -> C
    ]
    bass_events: list[tuple[int, float, float, int]] = []
    for bar_beat, steps in bass_patterns:
        cursor = bar_beat
        for pitch, dur in steps:
            vel = 84 if abs(cursor - round(cursor)) < 1e-6 else 72
            bass_events.append((pitch, cursor, dur * 0.92, vel))
            cursor += dur

    mid.tracks.append(notes_to_track("Melody", 0, melody_events))
    mid.tracks.append(notes_to_track("Bass", 1, bass_events))
    mid.save(dest_path)
    return dest_path


# ==============================================================================
# MIDI PARSING & TEMPO MAP
# ==============================================================================
def parse_midi(midi_path: str) -> tuple[list[NoteEvent], list[float], float]:
    """
    Parses any Type 0 / Type 1 MIDI file into:
      - notes: list[NoteEvent] with track=0 (Melody) and track=1 (Bass)
      - beat_times: list[float] of beat marker timestamps (shifted by LEAD_IN_SEC)
      - song_end_time: float (seconds of last note end, shifted by LEAD_IN_SEC)
    """
    mid = mido.MidiFile(midi_path)
    tpb = mid.ticks_per_beat or 480

    # 1. Build global tempo map across all tracks
    tempo_changes: list[tuple[int, int]] = [(0, 500000)]  # default 120 BPM
    for tr in mid.tracks:
        abs_tick = 0
        for msg in tr:
            abs_tick += msg.time
            if msg.type == "set_tempo":
                tempo_changes.append((abs_tick, msg.tempo))
    tempo_changes.sort(key=lambda x: x[0])

    # Deduplicate same-tick tempo messages keeping the latest
    compact_tempos: list[tuple[int, int]] = []
    for tick, tempo in tempo_changes:
        if compact_tempos and compact_tempos[-1][0] == tick:
            compact_tempos[-1] = (tick, tempo)
        else:
            compact_tempos.append((tick, tempo))

    # Precompute cumulative seconds at each tempo-change knot
    tempo_knots: list[tuple[int, float, int]] = []  # (tick, sec_at_tick, tempo_us)
    cum_sec = 0.0
    prev_tick = 0
    prev_tempo = compact_tempos[0][1]
    for tick, tempo in compact_tempos:
        cum_sec += mido.tick2second(tick - prev_tick, tpb, prev_tempo)
        tempo_knots.append((tick, cum_sec, tempo))
        prev_tick = tick
        prev_tempo = tempo

    def tick_to_sec(target_tick: int) -> float:
        # Linear scan is tiny (typically < 20 tempo changes)
        idx = 0
        for i, (k_tick, _, _) in enumerate(tempo_knots):
            if k_tick <= target_tick:
                idx = i
            else:
                break
        k_tick, k_sec, k_tempo = tempo_knots[idx]
        return k_sec + mido.tick2second(target_tick - k_tick, tpb, k_tempo)

    # 2. Extract raw notes per track
    track_notes: list[list[tuple[float, float, int, int]]] = []
    max_tick = 0
    for tr in mid.tracks:
        abs_tick = 0
        active: dict[tuple[int, int], list[tuple[float, int]]] = {}
        notes_in_tr: list[tuple[float, float, int, int]] = []

        for msg in tr:
            abs_tick += msg.time
            max_tick = max(max_tick, abs_tick)
            if msg.type == "note_on" and msg.velocity > 0:
                t_sec = tick_to_sec(abs_tick)
                active.setdefault((msg.channel, msg.note), []).append((t_sec, msg.velocity))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                t_sec = tick_to_sec(abs_tick)
                key = (msg.channel, msg.note)
                if active.get(key):
                    t_start, vel = active[key].pop(0)
                    dur = max(0.04, t_sec - t_start)
                    notes_in_tr.append((t_start, t_start + dur, msg.note, vel))

        # Close any hanging notes
        end_sec = tick_to_sec(max_tick)
        for (_, pitch), queue in active.items():
            for t_start, vel in queue:
                dur = max(0.15, end_sec - t_start)
                notes_in_tr.append((t_start, t_start + dur, pitch, vel))

        if notes_in_tr:
            track_notes.append(notes_in_tr)

    if not track_notes:
        raise ValueError("MIDI file contains no playable notes.")

    # 3. Assign tracks to Track 0 (Melody / Upper) and Track 1 (Bass / Lower)
    assigned_notes: list[NoteEvent] = []
    if len(track_notes) == 1:
        # Type 0 or single-track MIDI: split cleanly around Middle C (MIDI 60)
        for s, e, p, v in track_notes[0]:
            tr_id = 0 if p >= 60 else 1
            assigned_notes.append(NoteEvent(s + LEAD_IN_SEC, e + LEAD_IN_SEC, p, v, tr_id))
    elif len(track_notes) == 2:
        med0 = float(np.median([n[2] for n in track_notes[0]]))
        med1 = float(np.median([n[2] for n in track_notes[1]]))
        melody_idx, bass_idx = (0, 1) if med0 >= med1 else (1, 0)
        for s, e, p, v in track_notes[melody_idx]:
            assigned_notes.append(NoteEvent(s + LEAD_IN_SEC, e + LEAD_IN_SEC, p, v, 0))
        for s, e, p, v in track_notes[bass_idx]:
            assigned_notes.append(NoteEvent(s + LEAD_IN_SEC, e + LEAD_IN_SEC, p, v, 1))
    else:
        # 3+ note tracks: rank by median pitch, top half -> Melody, bottom half -> Bass
        medians = [(i, float(np.median([n[2] for n in tr]))) for i, tr in enumerate(track_notes)]
        medians.sort(key=lambda x: x[1], reverse=True)
        split = max(1, len(medians) // 2)
        melody_set = {idx for idx, _ in medians[:split]}
        for i, tr in enumerate(track_notes):
            tr_id = 0 if i in melody_set else 1
            for s, e, p, v in tr:
                assigned_notes.append(NoteEvent(s + LEAD_IN_SEC, e + LEAD_IN_SEC, p, v, tr_id))

    assigned_notes.sort(key=lambda n: (n.start, -n.pitch))
    song_end_time = max(n.end for n in assigned_notes)

    # 4. Generate beat grid timestamps (including lead-in & outro lookahead)
    beat_times: list[float] = []
    total_visual_span = song_end_time + TAIL_SEC + 3.0
    # Step forward from tick 0 using tempo map
    beat_tick = 0
    while True:
        sec = tick_to_sec(beat_tick) + LEAD_IN_SEC
        if sec > total_visual_span:
            break
        beat_times.append(sec)
        beat_tick += tpb

    # Also prepend lead-in beat lines before beat 0 so scrolling grid is seamless at t=0
    first_bpm_sec = mido.tick2second(tpb, tpb, tempo_knots[0][2])
    back_t = LEAD_IN_SEC - first_bpm_sec
    while back_t >= -2.5:
        beat_times.append(back_t)
        back_t -= first_bpm_sec
    beat_times.sort()

    return assigned_notes, beat_times, song_end_time


# ==============================================================================
# PIANO AUDIO SYNTHESIS (FLUIDSYNTH .SF2 OR BUILT-IN NUMPY POLYPHONIC PIANO)
# ==============================================================================
def write_wav_stereo(path: str, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Writes float32/float64 stereo array of shape (N, 2) in [-1, 1] to 16-bit PCM WAV."""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def read_wav_stereo(path: str) -> tuple[np.ndarray, int]:
    """Reads 16-bit PCM WAV into float32 stereo array (N, 2) and sample_rate."""
    with wave.open(path, "rb") as wf:
        channels = wf.getnchannels()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels == 1:
        data = np.stack([data, data], axis=1)
    else:
        data = data.reshape(-1, channels)[:, :2]
    return data, sr


def synthesize_with_fluidsynth(
    midi_path: str,
    soundfont_path: str,
    out_wav: str,
    total_duration: float,
) -> bool:
    """Attempts rendering MIDI via fluidsynth CLI. Returns True on success."""
    fs_bin = shutil.which("fluidsynth")
    if not fs_bin or not os.path.isfile(soundfont_path):
        return False

    raw_wav = out_wav + ".fs_raw.wav"
    cmd = [
        fs_bin,
        "-ni",
        "-F", raw_wav,
        "-r", str(SAMPLE_RATE),
        soundfont_path,
        midi_path,
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0 or not os.path.isfile(raw_wav):
            return False
        audio, sr = read_wav_stereo(raw_wav)
        if sr != SAMPLE_RATE:
            # Simple linear resample if fluidsynth ignored -r
            new_len = int(len(audio) * SAMPLE_RATE / sr)
            xp = np.linspace(0.0, 1.0, len(audio))
            x_new = np.linspace(0.0, 1.0, new_len)
            audio = np.column_stack([
                np.interp(x_new, xp, audio[:, 0]),
                np.interp(x_new, xp, audio[:, 1]),
            ]).astype(np.float32)

        lead_samples = int(round(LEAD_IN_SEC * SAMPLE_RATE))
        target_samples = int(round(total_duration * SAMPLE_RATE))
        out = np.zeros((target_samples, 2), dtype=np.float32)
        copy_len = min(len(audio), max(0, target_samples - lead_samples))
        if copy_len > 0:
            out[lead_samples:lead_samples + copy_len] = audio[:copy_len]
        peak = float(np.max(np.abs(out)))
        if peak > 0.92:
            out *= 0.90 / peak
        write_wav_stereo(out_wav, out, SAMPLE_RATE)
        return True
    finally:
        if os.path.exists(raw_wav):
            os.remove(raw_wav)


def synthesize_numpy_piano(
    notes: list[NoteEvent],
    out_wav: str,
    total_duration: float,
) -> None:
    """
    Pure Python/NumPy polyphonic warm-piano synthesizer:
      - Harmonic overtones with velocity-dependent brightness & subtle string detune
      - Fast hammer-attack transient + pitch-scaled natural sustain + smooth damper release
      - Stereo pitch panning + multi-tap damped stereo reverb
    """
    n_samples = int(round(total_duration * SAMPLE_RATE))
    mix = np.zeros((n_samples, 2), dtype=np.float32)

    for note in notes:
        start_idx = int(round(note.start * SAMPLE_RATE))
        if start_idx >= n_samples:
            continue

        note_dur = max(0.05, note.end - note.start)
        # Longer natural decay on bass notes, crisper decay on upper notes
        pitch_norm = np.clip((note.pitch - 21) / 87.0, 0.0, 1.0)
        release_tail = float(0.45 + 1.55 * (1.0 - pitch_norm))
        synth_dur = note_dur + release_tail
        seg_len = min(int(round(synth_dur * SAMPLE_RATE)), n_samples - start_idx)
        if seg_len <= 16:
            continue

        t = np.arange(seg_len, dtype=np.float32) / float(SAMPLE_RATE)
        f0 = 440.0 * (2.0 ** ((note.pitch - 69) / 12.0))
        vel_norm = float(np.clip(note.velocity / 127.0, 0.15, 1.0))

        # Envelope: crisp 3.5 ms hammer strike + warm dual exponential decay
        attack = 1.0 - np.exp(-t / 0.0035)
        tau_fast = 0.22 + 0.35 * (1.0 - pitch_norm)
        tau_slow = 1.15 + 2.10 * (1.0 - pitch_norm)
        sustain_env = 0.42 * np.exp(-t / tau_fast) + 0.58 * np.exp(-t / tau_slow)

        # Damper release after note_end
        damper = np.ones(seg_len, dtype=np.float32)
        off_idx = int(round(note_dur * SAMPLE_RATE))
        if off_idx < seg_len:
            t_rel = t[off_idx:] - note_dur
            damper[off_idx:] = np.exp(-t_rel / (0.22 + 0.18 * (1.0 - pitch_norm)))

        env = attack * sustain_env * damper

        # Additive harmonic overtones (1..7) below Nyquist
        sig = np.zeros(seg_len, dtype=np.float32)
        harmonic_weights = [1.00, 0.52, 0.26, 0.15, 0.09, 0.05, 0.025]
        brightness = 0.55 + 0.65 * vel_norm
        for k, base_w in enumerate(harmonic_weights, start=1):
            fk = f0 * k
            if fk >= 18500.0:
                break
            # Higher harmonics decay faster & scale with velocity
            h_decay = np.exp(-t * (0.65 * (k - 1)))
            weight = base_w * (brightness ** (k - 1))
            phase = 2.0 * np.pi * fk * t
            if k in (2, 3):
                # Subtle acoustic string-pair chorus warmth
                sig += weight * h_decay * 0.5 * (np.sin(phase) + np.sin(2.0 * np.pi * (fk + 0.45) * t))
            else:
                sig += weight * h_decay * np.sin(phase)

        # Subtle low-thump hammer transient (first ~12ms)
        hammer = 0.12 * vel_norm * np.sin(2.0 * np.pi * min(f0 * 1.5, 420.0) * t) * np.exp(-t / 0.006)
        voice = (sig * env + hammer) * (0.28 * vel_norm)

        # Stereo panning across keyboard (bass left-center, treble right-center)
        pan = float(0.22 + 0.56 * pitch_norm)  # 0=L, 1=R
        gain_l = math.cos(pan * math.pi * 0.5)
        gain_r = math.sin(pan * math.pi * 0.5)

        mix[start_idx:start_idx + seg_len, 0] += voice * gain_l
        mix[start_idx:start_idx + seg_len, 1] += voice * gain_r

    # Subtle stereo reverb (multi-tap diffused reflections with high-frequency damping)
    wet = np.zeros_like(mix)
    taps = [
        (0.023, 0.18, 0), (0.037, 0.15, 1),
        (0.053, 0.12, 1), (0.079, 0.10, 0),
        (0.113, 0.07, 0), (0.149, 0.05, 1),
    ]
    for delay_sec, gain, ch_flip in taps:
        d = int(round(delay_sec * SAMPLE_RATE))
        if d < n_samples:
            wet[d:, 0] += mix[:-d, ch_flip] * gain
            wet[d:, 1] += mix[:-d, 1 - ch_flip] * gain

    # Gentle 1-pole low-pass warmth on reverb tail
    for _ in range(2):
        wet[1:] = 0.62 * wet[1:] + 0.38 * wet[:-1]

    out = mix + 0.55 * wet
    # Soft saturation + peak normalization to -1 dBFS
    out = np.tanh(out * 0.95)
    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out *= 0.90 / peak

    write_wav_stereo(out_wav, out, SAMPLE_RATE)


# ==============================================================================
# VERTICAL LAYOUT & BALL BOUNCE PHYSICS
# ==============================================================================
def compute_pitch_layout(notes: list[NoteEvent], height: int) -> None:
    """
    Maps Track 0 (Melody) to the upper band and Track 1 (Bass) to the lower band,
    keeping generous top/middle/bottom padding so arcs and text never collide.
    """
    melody_pitches = [n.pitch for n in notes if n.track == 0]
    bass_pitches = [n.pitch for n in notes if n.track == 1]

    # Upper band: y = 320..850 (leaves room above for high bounce arcs)
    # Center channel: y = 870..1050 (clean stage for HOOK_TEXT & SONG_TITLE)
    # Lower band: y = 1090..1620 (leaves safe margin above bottom Reels HUD)
    bands = {
        0: (int(height * 0.175), int(height * 0.440), melody_pitches),
        1: (int(height * 0.575), int(height * 0.845), bass_pitches),
    }

    bounds: dict[int, tuple[int, int, float, float]] = {}
    for tr_id, (y_top, y_bot, pitches) in bands.items():
        if not pitches:
            bounds[tr_id] = (60, 72, float(y_top), float(y_bot))
            continue
        p_min, p_max = min(pitches), max(pitches)
        # Ensure at least 14 semitones span so narrow melodies sit centered nicely
        if p_max - p_min < 14:
            pad = (14 - (p_max - p_min)) / 2.0
            p_min = int(math.floor(p_min - pad))
            p_max = int(math.ceil(p_max + pad))
        bounds[tr_id] = (p_min, p_max, float(y_top), float(y_bot))

    for n in notes:
        p_min, p_max, y_top, y_bot = bounds[n.track]
        norm = (n.pitch - p_min) / max(1.0, float(p_max - p_min))
        # Higher pitch -> smaller y (higher on screen)
        n.y_center = y_bot - norm * (y_bot - y_top)


def build_bounce_targets(notes: list[NoteEvent], track_id: int) -> list[BounceTarget]:
    """
    Extracts bounce targets for one ball. Simultaneous chord notes (within 25ms)
    collapse to a single contact on the highest-pitched (topmost) bar of the chord.
    """
    tr_notes = [n for n in notes if n.track == track_id]
    if not tr_notes:
        return []
    tr_notes.sort(key=lambda n: (n.start, n.y_center))

    groups: list[list[NoteEvent]] = [[tr_notes[0]]]
    for n in tr_notes[1:]:
        if n.start - groups[-1][0].start <= 0.025:
            groups[-1].append(n)
        else:
            groups.append([n])

    targets: list[BounceTarget] = []
    for grp in groups:
        top_note = min(grp, key=lambda n: n.y_center)
        bar_top = top_note.y_center - BAR_HEIGHT * 0.5
        targets.append(BounceTarget(time=top_note.start, ball_y=bar_top - BALL_RADIUS, bar_top_y=bar_top))
    return targets


def evaluate_ball_y(targets: list[BounceTarget], t: float, screen_h: int) -> float | None:
    """
    Computes exact parabolic gravity-arc Y position at time t:
      - At every target.time, ball_y == target.ball_y (bottom touches bar top).
      - Between (t1, y1) and (t2, y2), arc height scales with (t2 - t1)^2,
        clamped to [MIN_ARC_HEIGHT, MAX_ARC_HEIGHT] for crisp readability.
    """
    if not targets:
        return None

    # Entry arc before first note
    first = targets[0]
    if t <= first.time:
        dt_entry = max(0.01, first.time)
        u = np.clip(t / dt_entry, 0.0, 1.0)
        start_y = max(BALL_RADIUS + 40.0, first.ball_y - 160.0)
        arc_h = 85.0
        y = start_y + (first.ball_y - start_y) * u - 4.0 * arc_h * u * (1.0 - u)
        return float(np.clip(y, BALL_RADIUS + 12.0, screen_h - BALL_RADIUS - 12.0))

    # Gentle settle bounce after final note
    last = targets[-1]
    if t >= last.time:
        tau = t - last.time
        settle_dur = 0.65
        if tau >= settle_dur:
            return last.ball_y
        u = tau / settle_dur
        y = last.ball_y - 4.0 * 48.0 * u * (1.0 - u)
        return float(np.clip(y, BALL_RADIUS + 12.0, screen_h - BALL_RADIUS - 12.0))

    # Binary search active segment [i, i+1]
    lo, hi = 0, len(targets) - 2
    while lo <= hi:
        mid = (lo + hi) // 2
        if targets[mid].time <= t <= targets[mid + 1].time:
            lo = mid
            break
        elif t < targets[mid].time:
            hi = mid - 1
        else:
            lo = mid + 1

    a = targets[lo]
    b = targets[lo + 1]
    dt_seg = max(1e-4, b.time - a.time)
    u = (t - a.time) / dt_seg

    # Gravity-scaled parabolic arc height: h = min(MAX, max(MIN, k * dt^2))
    arc_h = float(np.clip(GRAVITY_ARC_K * (dt_seg ** 2), MIN_ARC_HEIGHT, MAX_ARC_HEIGHT))
    # True constant-acceleration parabola connecting (0, y1) and (1, y2)
    y = a.ball_y + (b.ball_y - a.ball_y) * u - 4.0 * arc_h * u * (1.0 - u)
    return float(np.clip(y, BALL_RADIUS + 12.0, screen_h - BALL_RADIUS - 12.0))


# ==============================================================================
# PRE-RENDERED ASSETS & FAST NUMPY COMPOSITING
# ==============================================================================
def load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Finds a clean bold sans-serif font on Linux/Colab/macOS/Windows."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    for fp in candidates:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_static_background(width: int, height: int) -> np.ndarray:
    """
    Pre-renders:
      - Deep dark navy-slate vertical gradient (#0B1220 -> #132038)
      - Soft warm radial glow behind the center-right area
      - Subtle horizontal piano-roll pitch grid lines
    """
    top_rgb = np.array([11.0, 18.0, 32.0], dtype=np.float32)     # #0B1220
    bot_rgb = np.array([19.0, 32.0, 56.0], dtype=np.float32)     # #132038

    t_y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    bg = top_rgb[None, None, :] * (1.0 - t_y) + bot_rgb[None, None, :] * t_y
    bg = np.broadcast_to(bg, (height, width, 3)).copy()

    # Soft warm radial glow behind center-right area
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = width * 0.72, height * 0.48
    rx, ry = width * 0.62, height * 0.36
    dist2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    glow_mask = np.clip(1.0 - dist2, 0.0, 1.0) ** 2.2
    warm_rgb = np.array([255.0, 152.0, 88.0], dtype=np.float32)
    bg += glow_mask[:, :, None] * warm_rgb[None, None, :] * 0.13

    # Secondary cool deep glow behind playhead region for depth
    dist2_cool = ((xx - width * 0.25) / (width * 0.55)) ** 2 + ((yy - height * 0.50) / (height * 0.45)) ** 2
    cool_mask = np.clip(1.0 - dist2_cool, 0.0, 1.0) ** 2.4
    bg += cool_mask[:, :, None] * np.array([38.0, 110.0, 210.0], dtype=np.float32)[None, None, :] * 0.08

    # Subtle horizontal pitch grid lines in upper & lower piano-roll zones
    row_step = 34
    for zone_start, zone_end in [(int(height * 0.15), int(height * 0.46)), (int(height * 0.55), int(height * 0.87))]:
        for idx, y in enumerate(range(zone_start, zone_end, row_step)):
            boost = 11.0 if idx % 6 == 0 else 5.0
            bg[y, :] = np.clip(bg[y, :] + boost, 0.0, 255.0)

    # Tiny deterministic dither to prevent gradient banding
    rng = np.random.default_rng(42)
    bg += rng.uniform(-0.45, 0.45, size=bg.shape).astype(np.float32)
    return np.clip(bg, 0, 255).astype(np.uint8)


def build_playhead_profile(half_width: int = 44) -> tuple[np.ndarray, np.ndarray]:
    """
    Precomputes 1D horizontal glow & white core profile for the vertical playhead line.
    Returns (rgb_add, alpha_core) of shape (1, 2*half_width+1, 3) and (1, 2*half_width+1, 1).
    """
    dx = np.arange(-half_width, half_width + 1, dtype=np.float32)
    # Soft cyan/blue outer aura + tight bright inner halo
    aura = 0.42 * np.exp(-(dx ** 2) / (2.0 * 14.0 ** 2)) + 0.55 * np.exp(-(dx ** 2) / (2.0 * 4.0 ** 2))
    cyan_rgb = np.array([75.0, 210.0, 255.0], dtype=np.float32)
    rgb_add = aura[None, :, None] * cyan_rgb[None, None, :]

    core = np.clip(1.0 - np.abs(dx) / 2.2, 0.0, 1.0) ** 1.4
    alpha_core = core[None, :, None]
    return rgb_add, alpha_core


@dataclass
class BarSpritePack:
    left_rgb: np.ndarray
    left_a: np.ndarray
    mid_rgb: np.ndarray
    mid_a: np.ndarray
    right_rgb: np.ndarray
    right_a: np.ndarray


def build_bar_sprites() -> tuple[list[BarSpritePack], list[BarSpritePack], list[tuple[np.ndarray, np.ndarray]]]:
    """
    Pre-renders 9-slice horizontal capsule sprites (normal & active) + note-name labels
    for all 12 pitch classes using Pillow GaussianBlur once at startup.
    """
    normal_packs: list[BarSpritePack] = []
    active_packs: list[BarSpritePack] = []
    label_sprites: list[tuple[np.ndarray, np.ndarray]] = []

    sprite_w = 160
    sprite_h = BAR_HEIGHT + 2 * BAR_GLOW_PAD
    cap_w = BAR_GLOW_PAD + BAR_CORNER_RADIUS + 2
    font = load_bold_font(20)

    def make_pack(color: tuple[int, int, int], active: bool) -> BarSpritePack:
        r, g, b = color
        canvas = Image.new("RGBA", (sprite_w, sprite_h), (0, 0, 0, 0))

        # Outer glow layer
        glow_layer = Image.new("RGBA", (sprite_w, sprite_h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_layer)
        glow_alpha = 235 if active else 145
        gd.rounded_rectangle(
            [BAR_GLOW_PAD, BAR_GLOW_PAD, sprite_w - BAR_GLOW_PAD - 1, sprite_h - BAR_GLOW_PAD - 1],
            radius=BAR_CORNER_RADIUS,
            fill=(r, g, b, glow_alpha),
        )
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=11 if active else 8))
        canvas = Image.alpha_composite(canvas, glow_layer)

        # Crisp bar body (brightened when active)
        body = Image.new("RGBA", (sprite_w, sprite_h), (0, 0, 0, 0))
        bd = ImageDraw.Draw(body)
        if active:
            fill_col = (min(255, int(r * 0.65 + 95)), min(255, int(g * 0.65 + 95)), min(255, int(b * 0.65 + 95)), 255)
        else:
            fill_col = (r, g, b, 238)
        bd.rounded_rectangle(
            [BAR_GLOW_PAD, BAR_GLOW_PAD, sprite_w - BAR_GLOW_PAD - 1, sprite_h - BAR_GLOW_PAD - 1],
            radius=BAR_CORNER_RADIUS,
            fill=fill_col,
        )
        # Subtle glossy top highlight inside the bar
        bd.rounded_rectangle(
            [BAR_GLOW_PAD + 3, BAR_GLOW_PAD + 2, sprite_w - BAR_GLOW_PAD - 4, BAR_GLOW_PAD + 8],
            radius=4,
            fill=(255, 255, 255, 115 if active else 65),
        )
        canvas = Image.alpha_composite(canvas, body)

        arr = np.array(canvas, dtype=np.float32)
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3:4] / 255.0

        mid_idx = sprite_w // 2
        return BarSpritePack(
            left_rgb=rgb[:, :cap_w].copy(),
            left_a=alpha[:, :cap_w].copy(),
            mid_rgb=rgb[:, mid_idx:mid_idx + 1].copy(),
            mid_a=alpha[:, mid_idx:mid_idx + 1].copy(),
            right_rgb=rgb[:, sprite_w - cap_w:].copy(),
            right_a=alpha[:, sprite_w - cap_w:].copy(),
        )

    for pc in range(12):
        col = PITCH_CLASS_COLORS[pc]
        normal_packs.append(make_pack(col, active=False))
        active_packs.append(make_pack(col, active=True))

        # Pre-render crisp white note label with subtle dark drop-shadow
        lbl = Image.new("RGBA", (42, 26), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lbl)
        name = PITCH_CLASS_NAMES[pc]
        ld.text((3, 3), name, font=font, fill=(10, 14, 24, 190))
        ld.text((2, 2), name, font=font, fill=(255, 255, 255, 250))
        bbox = lbl.getbbox() or (0, 0, 28, 22)
        lbl = lbl.crop((0, 0, min(42, bbox[2] + 3), 26))
        l_arr = np.array(lbl, dtype=np.float32)
        label_sprites.append((l_arr[:, :, :3].copy(), (l_arr[:, :, 3:4] / 255.0).copy()))

    return normal_packs, active_packs, label_sprites


def build_ball_sprite(
    core_rgb: tuple[int, int, int],
    mid_rgb: tuple[int, int, int],
    glow_rgb: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-renders a glowing radial sphere sprite with GaussianBlur aura."""
    pad = 44
    size = BALL_RADIUS * 2 + pad * 2
    cx = cy = size // 2

    # Soft outer glow via GaussianBlur
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    r_glow = BALL_RADIUS + 10
    gd.ellipse([cx - r_glow, cy - r_glow, cx + r_glow, cy + r_glow], fill=(*glow_rgb, 210))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=16))

    # Crisp shaded sphere using radial distance field
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    # Offset specular highlight slightly up-left
    d_center = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    d_spec = np.sqrt((xx - (cx - BALL_RADIUS * 0.28)) ** 2 + (yy - (cy - BALL_RADIUS * 0.28)) ** 2)

    sphere_mask = np.clip((BALL_RADIUS + 0.8 - d_center) / 1.4, 0.0, 1.0)
    t_grad = np.clip(d_spec / (BALL_RADIUS * 1.15), 0.0, 1.0)[:, :, None]
    sphere_rgb = (
        np.array(core_rgb, dtype=np.float32)[None, None, :] * (1.0 - t_grad)
        + np.array(mid_rgb, dtype=np.float32)[None, None, :] * t_grad
    )
    sphere_rgba = np.zeros((size, size, 4), dtype=np.uint8)
    sphere_rgba[:, :, :3] = np.clip(sphere_rgb, 0, 255).astype(np.uint8)
    sphere_rgba[:, :, 3] = np.clip(sphere_mask * 255.0, 0, 255).astype(np.uint8)

    combined = Image.alpha_composite(glow, Image.fromarray(sphere_rgba, mode="RGBA"))
    arr = np.array(combined, dtype=np.float32)
    return arr[:, :, :3].copy(), (arr[:, :, 3:4] / 255.0).copy()


def build_trail_dot_sprite(color: tuple[int, int, int], radius: int = 16) -> np.ndarray:
    """Pre-renders a soft radial glow dot for fast additive comet-trail compositing."""
    size = radius * 2 + 1
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.sqrt((xx - radius) ** 2 + (yy - radius) ** 2) / float(radius)
    falloff = np.clip(1.0 - dist, 0.0, 1.0) ** 2.1
    return falloff[:, :, None] * np.array(color, dtype=np.float32)[None, None, :]


def build_text_overlay(
    text: str,
    subtitle: str | None,
    width: int,
    font_size: int,
    accent: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-renders centered viral text with soft drop-glow backdrop as RGBA arrays."""
    h = 210
    canvas = Image.new("RGBA", (width, h), (0, 0, 0, 0))
    font_main = load_bold_font(font_size)
    font_sub = load_bold_font(26)

    # Soft dark radial backing behind text for readability without any hard box
    backing = Image.new("RGBA", (width, h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(backing)
    bd.ellipse([width // 2 - 360, 20, width // 2 + 360, h - 20], fill=(8, 13, 24, 165))
    backing = backing.filter(ImageFilter.GaussianBlur(radius=28))
    canvas = Image.alpha_composite(canvas, backing)

    # Colored outer text glow
    glow = Image.new("RGBA", (width, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    cy = h // 2 + (14 if subtitle else 0)
    gd.text((width // 2, cy), text, font=font_main, fill=(*accent, 190), anchor="mm")
    glow = glow.filter(ImageFilter.GaussianBlur(radius=10))
    canvas = Image.alpha_composite(canvas, glow)

    # Crisp main typography
    td = ImageDraw.Draw(canvas)
    if subtitle:
        td.text((width // 2, 46), subtitle, font=font_sub, fill=(*accent, 235), anchor="mm")
    td.text((width // 2 + 2, cy + 3), text, font=font_main, fill=(5, 8, 15, 220), anchor="mm")
    td.text((width // 2, cy), text, font=font_main, fill=(255, 255, 255, 255), anchor="mm")

    arr = np.array(canvas, dtype=np.float32)
    return arr[:, :, :3].copy(), (arr[:, :, 3:4] / 255.0).copy()


# ==============================================================================
# FAST IN-PLACE BLITTING HELPERS
# ==============================================================================
def blit_alpha(
    dst: np.ndarray,
    src_rgb: np.ndarray,
    src_a: np.ndarray,
    x: int,
    y: int,
    opacity: float = 1.0,
) -> None:
    """Bounds-safe alpha-blending of src onto dst (uint8 RGB)."""
    if opacity <= 0.005:
        return
    h, w = dst.shape[:2]
    sh, sw = src_rgb.shape[:2]

    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w, x + sw)
    y1 = min(h, y + sh)
    if x0 >= x1 or y0 >= y1:
        return

    sx0, sy0 = x0 - x, y0 - y
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)

    a = src_a[sy0:sy1, sx0:sx1] * opacity
    patch_dst = dst[y0:y1, x0:x1].astype(np.float32)
    patch_src = src_rgb[sy0:sy1, sx0:sx1]
    dst[y0:y1, x0:x1] = np.clip(patch_dst * (1.0 - a) + patch_src * a, 0.0, 255.0).astype(np.uint8)


def blit_additive(dst: np.ndarray, src_rgb: np.ndarray, x: int, y: int, intensity: float = 1.0) -> None:
    """Bounds-safe additive glow blitting onto dst (uint8 RGB)."""
    if intensity <= 0.005:
        return
    h, w = dst.shape[:2]
    sh, sw = src_rgb.shape[:2]

    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w, x + sw)
    y1 = min(h, y + sh)
    if x0 >= x1 or y0 >= y1:
        return

    sx0, sy0 = x0 - x, y0 - y
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)

    added = dst[y0:y1, x0:x1].astype(np.float32) + src_rgb[sy0:sy1, sx0:sx1] * intensity
    dst[y0:y1, x0:x1] = np.clip(added, 0.0, 255.0).astype(np.uint8)


def draw_note_bar(
    frame: np.ndarray,
    pack: BarSpritePack,
    label_rgb: np.ndarray,
    label_a: np.ndarray,
    x_left: float,
    x_right: float,
    y_center: float,
    pulse_boost: float = 0.0,
) -> None:
    """Renders a 9-sliced glowing rounded bar + crisp left-aligned note label."""
    # Ensure minimum visible pill width for short staccato notes
    min_body_w = 2 * BAR_CORNER_RADIUS + 4
    body_w = max(min_body_w, int(round(x_right - x_left)))

    cap_w = pack.left_rgb.shape[1]
    cap_body_overlap = cap_w - BAR_GLOW_PAD
    mid_w = max(0, body_w - 2 * cap_body_overlap)
    total_w = 2 * cap_w + mid_w
    total_h = pack.left_rgb.shape[0]

    draw_x = int(round(x_left)) - BAR_GLOW_PAD
    draw_y = int(round(y_center - total_h * 0.5))

    h_frame, w_frame = frame.shape[:2]
    if draw_x >= w_frame or draw_x + total_w <= 0 or draw_y >= h_frame or draw_y + total_h <= 0:
        return

    # Assemble bar RGB & alpha only for the needed width
    bar_rgb = np.empty((total_h, total_w, 3), dtype=np.float32)
    bar_a = np.empty((total_h, total_w, 1), dtype=np.float32)
    bar_rgb[:, :cap_w] = pack.left_rgb
    bar_a[:, :cap_w] = pack.left_a
    if mid_w > 0:
        bar_rgb[:, cap_w:cap_w + mid_w] = pack.mid_rgb
        bar_a[:, cap_w:cap_w + mid_w] = pack.mid_a
    bar_rgb[:, cap_w + mid_w:] = pack.right_rgb
    bar_a[:, cap_w + mid_w:] = pack.right_a

    if pulse_boost > 0.0:
        bar_rgb = np.clip(bar_rgb * (1.0 + 0.25 * pulse_boost), 0.0, 255.0)

    blit_alpha(frame, bar_rgb, bar_a, draw_x, draw_y, opacity=1.0)

    # Note label on the left side of the bar
    lbl_x = int(round(x_left)) + 8
    lbl_y = int(round(y_center - label_rgb.shape[0] * 0.5))
    if body_w >= label_rgb.shape[1] + 10:
        blit_alpha(frame, label_rgb, label_a, lbl_x, lbl_y, opacity=1.0)


def draw_ripple(frame: np.ndarray, ripple: Ripple, age: float) -> None:
    """Renders an expanding glowing horizontal oval ripple ring over 0.35s."""
    p = age / RIPPLE_DURATION
    if p < 0.0 or p >= 1.0:
        return

    ease = 1.0 - (1.0 - p) ** 2.2
    rx = 16.0 + 88.0 * ease
    ry = 5.0 + 23.0 * ease
    alpha = (1.0 - p) ** 1.55

    pad = 14
    pw = int(math.ceil(rx * 2 + pad * 2))
    ph = int(math.ceil(ry * 2 + pad * 2))
    cx, cy = pw * 0.5, ph * 0.5

    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    # Normalized elliptical radius (1.0 right on the oval perimeter)
    ell = np.sqrt(((xx - cx) / max(1.0, rx)) ** 2 + ((yy - cy) / max(1.0, ry)) ** 2)
    ring_thickness = 0.14 * (1.0 - 0.35 * p)
    core_ring = np.exp(-((ell - 1.0) / max(0.03, ring_thickness)) ** 2)
    outer_glow = 0.45 * np.exp(-((ell - 1.0) / 0.30) ** 2)

    col = np.array(ripple.color, dtype=np.float32)
    white = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    patch = (
        core_ring[:, :, None] * (0.55 * white + 0.45 * col)[None, None, :]
        + outer_glow[:, :, None] * col[None, None, :]
    ) * alpha

    blit_additive(frame, patch, int(round(ripple.x - cx)), int(round(ripple.y - cy)), intensity=1.0)


# ==============================================================================
# MAIN RENDER PIPELINE (60 FPS -> FFMPEG MP4)
# ==============================================================================
def render_reel(
    midi_path: str | None,
    soundfont_path: str | None,
    output_path: str,
    hook_text: str,
    song_title: str,
) -> None:
    t0_wall = time.perf_counter()
    width, height = RESOLUTION
    playhead_x = int(round(width * PLAYHEAD_X_RATIO))

    with tempfile.TemporaryDirectory(prefix="piano_reel_") as tmpdir:
        # 1. Resolve or generate MIDI
        if midi_path is None or not str(midi_path).strip():
            active_midi = os.path.join(tmpdir, "sample_song.mid")
            create_sample_midi(active_midi)
            print("[1/4] Generated 15s built-in Sample Song MIDI (Melody + Bass).")
        else:
            active_midi = str(midi_path)
            if not os.path.isfile(active_midi):
                raise FileNotFoundError(f"MIDI file not found: {active_midi}")
            print(f"[1/4] Loaded MIDI: {active_midi}")

        # 2. Parse MIDI & layout notes
        notes, beat_times, song_end_time = parse_midi(active_midi)
        compute_pitch_layout(notes, height)
        total_duration = song_end_time + TAIL_SEC
        total_frames = int(math.ceil(total_duration * FPS))

        melody_targets = build_bounce_targets(notes, track_id=0)
        bass_targets = build_bounce_targets(notes, track_id=1)

        # 3. Synthesize synchronized piano audio
        wav_path = os.path.join(tmpdir, "audio.wav")
        used_fs = False
        if soundfont_path:
            used_fs = synthesize_with_fluidsynth(active_midi, soundfont_path, wav_path, total_duration)
            if used_fs:
                print(f"[2/4] Rendered piano audio via FluidSynth (.sf2): {soundfont_path}")
            else:
                print("[2/4] FluidSynth/.sf2 unavailable; falling back to built-in NumPy piano synth.")
        else:
            print("[2/4] Synthesizing audio with built-in NumPy polyphonic warm-piano synth...")

        if not used_fs:
            synthesize_numpy_piano(notes, wav_path, total_duration)

        # 4. Pre-render visual sprites once at startup
        print("[3/4] Pre-rendering glow sprites, piano-roll background, and typography...")
        bg_base = build_static_background(width, height)
        playhead_glow_rgb, playhead_core_a = build_playhead_profile(half_width=44)
        normal_bars, active_bars, label_sprites = build_bar_sprites()

        # Ball 1 (Melody): Vibrant glowing Red/Orange
        ball1_rgb, ball1_a = build_ball_sprite(
            core_rgb=(255, 242, 224),
            mid_rgb=(255, 78, 28),
            glow_rgb=(255, 90, 20),
        )
        trail1_dot = build_trail_dot_sprite((255, 110, 35), radius=15)

        # Ball 2 (Bass): Vibrant glowing White/Ice-Blue
        ball2_rgb, ball2_a = build_ball_sprite(
            core_rgb=(255, 255, 255),
            mid_rgb=(125, 211, 252),
            glow_rgb=(56, 189, 248),
        )
        trail2_dot = build_trail_dot_sprite((95, 205, 255), radius=15)

        hook_rgb, hook_a = build_text_overlay(
            hook_text.upper(), subtitle=None, width=width, font_size=64, accent=(56, 189, 248)
        )
        title_rgb, title_a = build_text_overlay(
            song_title.upper(), subtitle="NOW PLAYING", width=width, font_size=58, accent=(255, 158, 68)
        )

        # 5. Launch FFmpeg pipe for fast raw RGB -> H.264 MP4 encoding
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg not found in PATH. Install ffmpeg before running.")

        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        ffmpeg_cmd = [
            ffmpeg_bin, "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", str(FPS),
            "-i", "-",
            "-i", wav_path,
            "-c:v", "libx264",
            "-preset", FFMPEG_PRESET,
            "-crf", str(FFMPEG_CRF),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            output_path,
        ]
        proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        # Simulation state
        dt = 1.0 / float(FPS)
        trail1: list[list[float]] = []  # [[world_x, y], ...]
        trail2: list[list[float]] = []
        ripples: list[Ripple] = []
        next_m_idx = 0
        next_b_idx = 0
        max_trail_pts = int(round(TRAIL_DURATION * FPS))

        title_fade_in_start = max(4.3, total_duration - 3.8)
        title_fade_in_end = title_fade_in_start + 0.85
        playhead_x0 = playhead_x - 44
        playhead_x1 = playhead_x + 45

        print(f"[4/4] Rendering {total_frames} frames ({total_duration:.2f}s @ {FPS} FPS) -> {output_path}")
        try:
            for frame_idx in range(total_frames):
                t = frame_idx * dt
                frame = bg_base.copy()

                # A. Faint vertical beat lines scrolling right-to-left
                for bt in beat_times:
                    bx = int(round(playhead_x + (bt - t) * SCROLL_SPEED))
                    if 0 <= bx < width:
                        frame[:, bx] = np.clip(frame[:, bx].astype(np.int16) + 12, 0, 255).astype(np.uint8)

                # B. Vertical playhead line at x = 34% (bright core + cyan glow aura)
                ph_slice = frame[:, playhead_x0:playhead_x1].astype(np.float32)
                ph_slice += playhead_glow_rgb
                ph_slice = ph_slice * (1.0 - playhead_core_a) + 255.0 * playhead_core_a
                frame[:, playhead_x0:playhead_x1] = np.clip(ph_slice, 0.0, 255.0).astype(np.uint8)

                # C. Scrolling note bars (drawn before balls so balls bounce cleanly on top)
                for n in notes:
                    x_left = playhead_x + (n.start - t) * SCROLL_SPEED
                    x_right = playhead_x + (n.end - t) * SCROLL_SPEED
                    if x_right < -40 or x_left > width + 40:
                        continue

                    pc = n.pitch % 12
                    is_active = (n.start <= t <= n.end)
                    pack = active_bars[pc] if is_active else normal_bars[pc]
                    pulse = (0.55 + 0.45 * math.sin(2.0 * math.pi * 6.0 * (t - n.start))) if is_active else 0.0
                    lbl_rgb, lbl_a = label_sprites[pc]
                    draw_note_bar(frame, pack, lbl_rgb, lbl_a, x_left, x_right, n.y_center, pulse_boost=pulse)

                # D. Check impact events for expanding oval ripples
                while next_m_idx < len(melody_targets) and t >= melody_targets[next_m_idx].time:
                    tgt = melody_targets[next_m_idx]
                    if t - tgt.time < 0.1:
                        ripples.append(Ripple(x=playhead_x, y=tgt.bar_top_y, born=tgt.time, color=(255, 115, 45)))
                    next_m_idx += 1

                while next_b_idx < len(bass_targets) and t >= bass_targets[next_b_idx].time:
                    tgt = bass_targets[next_b_idx]
                    if t - tgt.time < 0.1:
                        ripples.append(Ripple(x=playhead_x, y=tgt.bar_top_y, born=tgt.time, color=(125, 220, 255)))
                    next_b_idx += 1

                ripples = [rp for rp in ripples if (t - rp.born) < RIPPLE_DURATION]
                for rp in ripples:
                    draw_ripple(frame, rp, t - rp.born)

                # E. Evaluate ball physics & update world-anchored comet trails
                y1 = evaluate_ball_y(melody_targets, t, height)
                y2 = evaluate_ball_y(bass_targets, t, height)

                shift_dx = SCROLL_SPEED * dt
                for tr, y_val in ((trail1, y1), (trail2, y2)):
                    for pt in tr:
                        pt[0] -= shift_dx
                    if y_val is not None:
                        tr.append([float(playhead_x), y_val])
                    while len(tr) > max_trail_pts or (tr and tr[0][0] < -60.0):
                        tr.pop(0)

                # Draw comet trails (tapered & interpolated for silky-smooth curves)
                for tr, dot_sprite in ((trail1, trail1_dot), (trail2, trail2_dot)):
                    n_pts = len(tr)
                    if n_pts < 2:
                        continue
                    dot_half = dot_sprite.shape[0] // 2
                    for i in range(n_pts - 1):
                        x_a, y_a = tr[i]
                        x_b, y_b = tr[i + 1]
                        age_frac = (i + 1) / float(n_pts)  # 0 (oldest) -> 1 (newest)
                        intensity = (age_frac ** 2.2) * 0.42
                        dist = math.hypot(x_b - x_a, y_b - y_a)
                        substeps = max(1, min(6, int(dist // 5) + 1))
                        for s in range(substeps):
                            f = s / float(substeps)
                            px = int(round(x_a + (x_b - x_a) * f)) - dot_half
                            py = int(round(y_a + (y_b - y_a) * f)) - dot_half
                            blit_additive(frame, dot_sprite, px, py, intensity=intensity / max(1.0, substeps * 0.45))

                # Draw bouncing balls on top
                if y1 is not None:
                    b1_half = ball1_rgb.shape[0] // 2
                    blit_alpha(frame, ball1_rgb, ball1_a, playhead_x - b1_half, int(round(y1)) - b1_half)
                if y2 is not None:
                    b2_half = ball2_rgb.shape[0] // 2
                    blit_alpha(frame, ball2_rgb, ball2_a, playhead_x - b2_half, int(round(y2)) - b2_half)

                # F. Viral text overlays centered in the clean middle channel
                text_y = int(height * 0.50 - hook_rgb.shape[0] * 0.5)
                if hook_text and t < 4.0:
                    if t < 0.35:
                        op = t / 0.35
                    elif t < 3.2:
                        op = 1.0
                    else:
                        op = max(0.0, 1.0 - (t - 3.2) / 0.8)
                    blit_alpha(frame, hook_rgb, hook_a, 0, text_y, opacity=op)

                if song_title and t >= title_fade_in_start:
                    op = min(1.0, (t - title_fade_in_start) / max(0.01, title_fade_in_end - title_fade_in_start))
                    blit_alpha(frame, title_rgb, title_a, 0, text_y, opacity=op)

                if proc.stdin is not None:
                    proc.stdin.write(frame.tobytes())

                if frame_idx > 0 and frame_idx % (FPS * 3) == 0:
                    pct = 100.0 * frame_idx / total_frames
                    print(f"    Progress: {frame_idx}/{total_frames} frames ({pct:.0f}%)")
        finally:
            if proc.stdin:
                proc.stdin.close()

        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait()
        if ret != 0:
            err_msg = stderr_bytes.decode("utf-8", errors="replace")
            raise RuntimeError(f"FFmpeg encoding failed (code {ret}):\n{err_msg}")

    elapsed = time.perf_counter() - t0_wall
    print(f"Done! Saved {output_path} in {elapsed:.1f}s.")


# ==============================================================================
# CLI ENTRYPOINT
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a 9:16 60 FPS Dual-Ball Piano-Roll MIDI Reel MP4."
    )
    parser.add_argument("--midi", default=MIDI_PATH, help="Path to .mid file (omit for 15s Sample Song Mode)")
    parser.add_argument("--sf2", default=SOUNDFONT_PATH, help="Optional path to .sf2 SoundFont")
    parser.add_argument("--out", default=OUTPUT_PATH, help="Output MP4 file path")
    parser.add_argument("--hook", default=HOOK_TEXT, help="Hook text shown for first 4 seconds")
    parser.add_argument("--title", default=SONG_TITLE, help="Song title revealed near the end")
    args = parser.parse_args()

    render_reel(
        midi_path=args.midi,
        soundfont_path=args.sf2,
        output_path=args.out,
        hook_text=args.hook,
        song_title=args.title,
    )


if __name__ == "__main__":
    main()
