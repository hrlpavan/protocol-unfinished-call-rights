#!/usr/bin/env python3
"""
build_duet_project.py
Builds "Unfinished Call" (94 BPM, F# Minor, 48 bars = 122.55s):
1. Type 1 multitrack MIDI (SIMPLE_DROP/1_Beat_94BPM.mid) with CC11 sidechain ducking.
2. Natural-flow Pedalboard vocal + atmosphere stem (SIMPLE_DROP/2_Vocals_And_Atmosphere_Bar1.wav)
   placing each 2-bar phrase cleanly on downbeats with zero time_stretch or double-vocoding.
3. Mastered preview mix (Unfinished_Call_Master_Preview.wav) for instant listening.
"""

import os
import random
from math import gcd
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from pedalboard import Chorus, Compressor, HighpassFilter, LowpassFilter, Pedalboard, Reverb
import mido
from mido import Message, MetaMessage, MidiFile, MidiTrack

BPM = 94
PPQ = 480
BAR_TICKS = PPQ * 4
BEAT_TICKS = PPQ
TOTAL_BARS = 48
SR = 44100
BEAT_SEC = 60.0 / BPM
BAR_SEC = 4.0 * BEAT_SEC  # ~2.5532s

random.seed(7)
np.random.seed(7)

# F#m9 - Dmaj9 - Bm9 - C#7sus4
CHORDS_MAIN = [
    [54, 61, 64, 68, 69],  # F#m9
    [50, 57, 61, 64, 66],  # Dmaj9
    [47, 54, 57, 61, 62],  # Bm9
    [49, 56, 59, 61, 66],  # C#7sus4
]
# Key Moment twist (Bars 33-40): Bm6 borrowed color
CHORDS_KEY = [
    [54, 61, 64, 68, 69],  # F#m9
    [50, 57, 61, 64, 66],  # Dmaj9
    [47, 54, 56, 62, 66],  # Bm6
    [49, 56, 59, 61, 68],  # C#7sus4 -> C#7 color
]
BASS_ROOTS = [42, 38, 35, 37]  # F#2, D2, B1, C#2


def events_to_track(name: str, events: list, program: int | None = None, channel: int = 0) -> MidiTrack:
    track = MidiTrack()
    track.append(MetaMessage("track_name", name=name, time=0))
    if program is not None and channel != 9:
        track.append(Message("program_change", program=program, channel=channel, time=0))
    events.sort(key=lambda e: (e[0], 0 if e[1].type == "note_off" else 1))
    last_t = 0
    for t, msg in events:
        msg.time = max(0, int(t) - last_t)
        track.append(msg)
        last_t = int(t)
    track.append(MetaMessage("end_of_track", time=0))
    return track


def add_note(events: list, ch: int, note: int, vel: int, start: int, dur: int, hum: int = 7) -> None:
    s = max(0, start + random.randint(-hum, hum))
    v = max(20, min(127, vel + random.randint(-4, 4)))
    events.append((s, Message("note_on", channel=ch, note=note, velocity=v)))
    events.append((s + max(20, dur), Message("note_off", channel=ch, note=note, velocity=0)))


def build_midi(out_ducked: str) -> None:
    mid = MidiFile(type=1, ticks_per_beat=PPQ)
    t0 = MidiTrack()
    t0.append(MetaMessage("track_name", name="Conductor_Tempo", time=0))
    t0.append(MetaMessage("set_tempo", tempo=mido.bpm2tempo(BPM), time=0))
    t0.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    t0.append(MetaMessage("key_signature", key="F#m", time=0))
    t0.append(MetaMessage("end_of_track", time=TOTAL_BARS * BAR_TICKS))
    mid.tracks.append(t0)

    rhodes_ev, cello_ev, pluck_ev, brass_ev, bass_ev, drum_ev = [], [], [], [], [], []
    motif = [69, 66, 64, 61]  # A4 - F#4 - E4 - C#4

    for bar in range(TOTAL_BARS):
        bt = bar * BAR_TICKS
        ci = bar % 4
        chord = CHORDS_KEY[ci] if 32 <= bar < 40 else CHORDS_MAIN[ci]
        root = BASS_ROOTS[ci]
        is_breath = bar in (15, 31)
        is_drop = (16 <= bar < 24) or (32 <= bar < 40)

        # 1. Warm Rhodes Chords (Ch 0, Electric Piano 1 = 4)
        if bar < 47:
            vel = 62 if bar < 12 else (76 if is_drop else 68)
            dur = int(BEAT_TICKS * 2.2) if is_breath else BAR_TICKS - 40
            rhodes_ev.append((bt, Message("control_change", channel=0, control=64, value=127)))
            for idx, n in enumerate(chord):
                add_note(rhodes_ev, 0, n, vel - idx * 2, bt + idx * 14, dur, hum=9)
            rhodes_ev.append((bt + dur, Message("control_change", channel=0, control=64, value=0)))

        # 2. Cello / Strings Swell (Ch 1, String Ensemble = 48)
        if 4 <= bar < 44 and not is_breath:
            cello_ev.append((bt, Message("control_change", channel=1, control=11, value=58)))
            cello_ev.append((bt + BEAT_TICKS, Message("control_change", channel=1, control=11, value=115)))
            cello_ev.append((bt + BEAT_TICKS * 3, Message("control_change", channel=1, control=11, value=72)))
            add_note(cello_ev, 1, root + 12, 70 if not is_drop else 88, bt, BAR_TICKS - 30)
            add_note(cello_ev, 1, chord[1] + 12, 62 if not is_drop else 82, bt, BAR_TICKS - 30)

        # 3. Mitraz Guitar Pluck (Ch 2, Clean Guitar = 27)
        if (4 <= bar < 12) or (24 <= bar < 31) or (32 <= bar < 40):
            oct_up = 12 if 32 <= bar < 40 else 0
            for i, mn in enumerate(motif):
                add_note(pluck_ev, 2, mn + oct_up, 76 if oct_up else 66, bt + i * BEAT_TICKS, BEAT_TICKS - 25)

        # 4. Synth Brass Hook (Ch 3, SynthBrass 1 = 62)
        if is_drop:
            for i, mn in enumerate(motif):
                off = BEAT_TICKS // 2 if i % 2 else 0
                add_note(brass_ev, 3, mn + 12, 88, bt + i * BEAT_TICKS + off, BEAT_TICKS - 20, hum=5)

        # 5. Deep Sub Bass (Ch 4, Synth Bass 1 = 38)
        if 12 <= bar < 15:
            add_note(bass_ev, 4, root, 82, bt, BEAT_TICKS // 2)
            add_note(bass_ev, 4, root, 68, bt + BEAT_TICKS // 2, BEAT_TICKS // 2)
            add_note(bass_ev, 4, root, 85, bt + 2 * BEAT_TICKS, BEAT_TICKS // 2)
        elif is_drop or (24 <= bar < 31):
            add_note(bass_ev, 4, root, 100 if is_drop else 78, bt, BAR_TICKS - 30, hum=3)

        # 6. Afro-R&B Drums (Ch 9)
        if 12 <= bar < 15:
            for b in range(4):
                add_note(drum_ev, 9, 36, 72 + b * 6, bt + b * BEAT_TICKS, 120, hum=3)
        elif is_breath:
            add_note(drum_ev, 9, 36, 92, bt, 120, hum=2)
        elif is_drop or (24 <= bar < 31):
            # Afro-bounce kick + rimshot (2, 4, & of 3) + 16th shaker
            add_note(drum_ev, 9, 36, 108 if is_drop else 86, bt, 140, hum=2)
            add_note(drum_ev, 9, 36, 94 if is_drop else 74, bt + int(2.5 * BEAT_TICKS), 140, hum=2)
            add_note(drum_ev, 9, 37, 92 if is_drop else 76, bt + BEAT_TICKS, 120, hum=2)      # Rimshot beat 2
            add_note(drum_ev, 9, 37, 84 if is_drop else 68, bt + int(2.5 * BEAT_TICKS), 120, hum=2)  # & of 3
            add_note(drum_ev, 9, 37, 96 if is_drop else 78, bt + 3 * BEAT_TICKS, 120, hum=2)  # Rimshot beat 4
            if is_drop:
                add_note(drum_ev, 9, 39, 86, bt + 2 * BEAT_TICKS, 140, hum=2)
            for s in range(16):
                add_note(drum_ev, 9, 70, 52 if s % 4 == 0 else 36, bt + s * (BEAT_TICKS // 4), 60, hum=4)

    mid.tracks.append(events_to_track("Warm_Rhodes_Chords", rhodes_ev, program=4, channel=0))
    mid.tracks.append(events_to_track("Cello_Strings_Swell", cello_ev, program=48, channel=1))
    mid.tracks.append(events_to_track("Mitraz_Guitar_Pluck", pluck_ev, program=27, channel=2))
    mid.tracks.append(events_to_track("Synth_Brass_Hook", brass_ev, program=62, channel=3))
    mid.tracks.append(events_to_track("Deep_Sub_Bass", bass_ev, program=38, channel=4))
    mid.tracks.append(events_to_track("Afro_RnB_Drums", drum_ev, program=None, channel=9))

    # Inject CC11 sidechain ducking on drops (Bars 16-24 & 32-40)
    duck_channels = {0, 1, 2, 3, 4}
    duck_bars = list(range(16, 24)) + list(range(32, 40))
    for track in mid.tracks:
        ch = next((m.channel for m in track if hasattr(m, "channel") and m.channel in duck_channels), None)
        if ch is None:
            continue
        abs_ev = []
        t = 0
        for m in track:
            t += m.time
            if m.type != "end_of_track":
                abs_ev.append((t, m.copy(time=0)))
        for b in duck_bars:
            b_t = b * BAR_TICKS
            for koff in (0, int(2.5 * BEAT_TICKS)):
                kt = b_t + koff
                for dt, val in ((0, 52), (int(0.18 * PPQ), 74), (int(0.40 * PPQ), 104), (int(0.65 * PPQ), 127)):
                    abs_ev.append((kt + dt, Message("control_change", channel=ch, control=11, value=val)))
        abs_ev.sort(key=lambda x: x[0])
        nt = MidiTrack()
        lt = 0
        for et, m in abs_ev:
            m.time = max(0, et - lt)
            nt.append(m)
            lt = et
        nt.append(MetaMessage("end_of_track", time=0))
        track[:] = nt

    mid.save(out_ducked)
    print(f"[+] Saved CC11 sidechain-ducked MIDI: {out_ducked}")


def load_phrase(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    # Trim dead silence only, keep natural breath
    idx = np.where(np.abs(x) > 0.004)[0]
    if len(idx) > 0:
        s = max(0, idx[0] - int(0.03 * SR))
        e = min(len(x), idx[-1] + int(0.06 * SR))
        x = x[s:e]
    fi, fo = min(int(0.02 * SR), len(x) // 4), min(int(0.05 * SR), len(x) // 4)
    if fi > 0:
        x[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
    if fo > 0:
        x[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
    return x


def build_audio(proj: str) -> None:
    total_dur = TOTAL_BARS * BAR_SEC
    n = int(total_dur * SR)

    # 1. Soft rain & vinyl room-tone bed with swells into Bar 16 & Bar 32 breaths
    noise = np.random.randn(n).astype(np.float32)
    rain = np.convolve(noise, np.ones(18, dtype=np.float32) / 18.0, mode="same")
    rain = (rain / (np.max(np.abs(rain)) + 1e-8)) * 0.035
    env = np.ones(n, dtype=np.float32)
    for bbar in (15, 31):
        c = int((bbar + 0.7) * BAR_SEC * SR)
        w = int(1.8 * SR)
        s, e = max(0, c - w // 2), min(n, c + w // 2)
        env[s:e] += 0.85 * np.hanning(e - s).astype(np.float32)
    rain_stereo = np.column_stack([rain * env, np.roll(rain * env, 220)])

    # 2. Place natural phrases cleanly on downbeats (zero time_stretch!)
    her_bus = np.zeros((n, 2), dtype=np.float32)
    him_bus = np.zeros((n, 2), dtype=np.float32)

    def place_stereo(bus: np.ndarray, wav_name: str, bar_idx: int, pan: float = 0.0, gain: float = 1.0) -> None:
        p = load_phrase(f"{proj}/phrases/{wav_name}.wav") * gain
        s = int(bar_idx * BAR_SEC * SR)
        e = min(n, s + len(p))
        if e > s:
            chunk = p[: e - s]
            gl = np.cos((pan + 1.0) * np.pi / 4.0)
            gr = np.sin((pan + 1.0) * np.pi / 4.0)
            bus[s:e, 0] += chunk * gl
            bus[s:e, 1] += chunk * gr

    # Verse 1 (Her - Bars 5, 7, 9, 11 -> 0-indexed 4, 6, 8, 10)
    for idx, bar_i in enumerate((4, 6, 8, 10), 1):
        place_stereo(her_bus, f"v1_{idx}", bar_i, pan=-0.10, gain=0.88)

    # Chorus 1 (Her lead + subtle Him harmony - Bars 17, 19, 21, 23 -> 16, 18, 20, 22)
    for idx, bar_i in enumerate((16, 18, 20, 22), 1):
        place_stereo(her_bus, f"ch_f{idx}", bar_i, pan=-0.12, gain=0.92)
        place_stereo(him_bus, f"ch_m{idx}", bar_i, pan=0.18, gain=0.45)

    # Verse 2 (Him - Bars 25, 27, 29, 31 -> 24, 26, 28, 30)
    for idx, bar_i in enumerate((24, 26, 28, 30), 1):
        place_stereo(him_bus, f"v2_{idx}", bar_i, pan=0.10, gain=0.88)

    # Key Moment Final Chorus (Full Duet - Bars 33, 35, 37, 39 -> 32, 34, 36, 38)
    for idx, bar_i in enumerate((32, 34, 36, 38), 1):
        place_stereo(her_bus, f"ch_f{idx}", bar_i, pan=-0.20, gain=0.95)
        place_stereo(him_bus, f"ch_m{idx}", bar_i, pan=0.20, gain=0.85)

    # Studio Pedalboard Vocal Chain (warmth + gentle compression + reverb)
    vocal_board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=90.0),
        LowpassFilter(cutoff_frequency_hz=11500.0),
        Compressor(threshold_db=-16.0, ratio=3.0, attack_ms=12.0, release_ms=80.0),
        Chorus(rate_hz=0.6, depth=0.12, mix=0.12),
        Reverb(room_size=0.48, damping=0.55, wet_level=0.24, dry_level=0.82),
    ])

    vocals_sum = (her_bus + him_bus).T
    vocals_wet = vocal_board(vocals_sum, SR).T

    # Dotted 1/8 echo throw (479ms @ 94 BPM)
    echo_tap = int(0.479 * SR)
    if echo_tap < n:
        vocals_wet[echo_tap:, 0] += vocals_wet[:-echo_tap, 1] * 0.16
        vocals_wet[echo_tap:, 1] += vocals_wet[:-echo_tap, 0] * 0.16

    stem_out = rain_stereo + vocals_wet
    peak = float(np.max(np.abs(stem_out))) + 1e-8
    if peak > 0.89:
        stem_out = (stem_out / peak) * 0.89

    bar1_path = f"{proj}/SIMPLE_DROP/2_Vocals_And_Atmosphere_Bar1.wav"
    sf.write(bar1_path, stem_out, SR, subtype="PCM_24")
    print(f"[+] Saved Bar-1 aligned duet+atmosphere stem: {bar1_path}")

    # 3. Render warm Rhodes + Sub preview mix so user can listen immediately
    t = np.arange(n, dtype=np.float32) / SR
    bed = np.zeros((n, 2), dtype=np.float32)
    for bar in range(TOTAL_BARS):
        if bar in (15, 31) or bar == 47:
            continue
        ci = bar % 4
        chord = CHORDS_KEY[ci] if 32 <= bar < 40 else CHORDS_MAIN[ci]
        s = int(bar * BAR_SEC * SR)
        e = min(n, int((bar + 1) * BAR_SEC * SR))
        tt = np.arange(e - s, dtype=np.float32) / SR
        env_b = np.exp(-tt * 0.85) * np.minimum(1.0, tt / 0.025)
        sig = np.zeros(e - s, dtype=np.float32)
        for m in chord:
            f = 440.0 * (2.0 ** ((m - 69) / 12.0))
            sig += np.sin(2.0 * np.pi * f * tt) * 0.11
        if 12 <= bar < 40:
            rf = 440.0 * (2.0 ** ((BASS_ROOTS[ci] - 69) / 12.0))
            sig += np.sin(2.0 * np.pi * rf * tt) * 0.18
        bed[s:e, 0] += sig * env_b
        bed[s:e, 1] += sig * env_b * 0.96

    preview = bed * 0.65 + stem_out
    p_peak = float(np.max(np.abs(preview))) + 1e-8
    preview = (preview / p_peak) * 0.89
    prev_path = f"{proj}/Unfinished_Call_Master_Preview.wav"
    sf.write(prev_path, preview, SR, subtype="PCM_24")
    print(f"[+] Saved instant preview mix: {prev_path}")


if __name__ == "__main__":
    proj = os.path.expanduser("~/.gemini/antigravity/scratch/unfinished-call-94bpm")
    os.makedirs(f"{proj}/SIMPLE_DROP", exist_ok=True)
    build_midi(f"{proj}/SIMPLE_DROP/1_Beat_94BPM.mid")
    build_audio(proj)
