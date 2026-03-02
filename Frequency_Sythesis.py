#%% Import
import os
import sys
import numpy as np
import soundfile as sf
from scipy.signal import medfilt
from scipy.optimize import curve_fit
from scipy.signal import butter, filtfilt

# Import Modes_Searching.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Modes_Searching import extract_modes, windowed_spectrum_db, hann_poisson, highpass_filter

# Folders to process
# key: folder name
INSTRUMENT_FOLDERS = {
    "thomann_kalimba": "kalimba_thomann",
    "meinl_kalimba":   "kalimba_meinl",
    "trash_kalimba":   "kalimba_trash",}

OUTPUT_DIR = "output_2"

# Trash kalimba: only synthesize these 7 files
# trash_4 excluded (duplicate G#4 with trash_7)
# trash_9, trash_10 excluded (f0 undetectable)
TRASH_WHITELIST = {
    'trash_Kalimba_1',   # C3
    'trash_Kalimba_2',   # G#3
    'trash_Kalimba_3',   # C#4
    'trash_Kalimba_5',   # A#3
    'trash_Kalimba_6',   # E4
    'trash_Kalimba_7',   # G#4
    'trash_Kalimba_8',   # B4
}

#%% Parameters

FS_OUT        = 44100
DURATION      = 1.5
N_HARMONICS   = 3

# Fundamental Detection
F0_FFT_SIZE = 2**17
F0_MIN_HZ   = 80.0
F0_MAX_HZ   = 800.0
F0_WINDOW_S = 0.5

# Note range
NOTE_MIDI_MIN = 45      # A2
NOTE_MIDI_MAX = 97      # C7


#%% Pitch Detection

# Standard Note Table
def _build_note_table():
    notes = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
    table = []
    for midi in range(NOTE_MIDI_MIN, NOTE_MIDI_MAX):
        freq   = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        octave = (midi // 12) - 1
        name   = notes[midi % 12]
        table.append((freq, f"{name}{octave}"))
    return table

NOTE_TABLE = _build_note_table()


def freq_to_note(freq_hz: float) -> str:
    """
    Map frequencies to the nearest note name (e.g., C4, G#5).
    """
    best_name = "?"
    best_dist = float('inf')
    for ref_freq, name in NOTE_TABLE:
        dist = abs(12.0 * np.log2(freq_hz / ref_freq))
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def detect_fundamental(wav_path: str) -> float:
    """
    Detect f0 by finding the strongest spectral peak in [F0_MIN_HZ, F0_MAX_HZ]
    using a 500ms Hann-windowed FFT with parabolic interpolation.
    Validated accurate on thomann (4/4), other (5/5), trash (8/10).
    """
    signal, fs = sf.read(wav_path, always_2d=False)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    signal = signal.astype(np.float64)

    nyq = fs / 2.0
    b, a = butter(4, F0_MIN_HZ / nyq, btype='high')
    signal = filtfilt(b, a, signal)

    n      = min(int(F0_WINDOW_S * fs), len(signal))
    window = np.hanning(n)
    frame  = signal[:n] * window
    if len(frame) < F0_FFT_SIZE:
        frame = np.concatenate([frame, np.zeros(F0_FFT_SIZE - len(frame))])

    mag   = np.abs(np.fft.rfft(frame, n=F0_FFT_SIZE))
    freqs = np.fft.rfftfreq(F0_FFT_SIZE, d=1.0 / fs)

    mask        = (freqs >= F0_MIN_HZ) & (freqs <= F0_MAX_HZ)
    idx         = np.where(mask)[0]
    peak_local  = int(np.argmax(mag[idx]))
    peak_global = idx[peak_local]

    # Parabolic interpolation for sub-bin accuracy
    if 0 < peak_global < len(mag) - 1:
        a, b, g = mag[peak_global-1], mag[peak_global], mag[peak_global+1]
        denom   = a - 2*b + g
        corr    = 0.5*(a - g) / denom if abs(denom) > 1e-10 else 0.0
        f0      = freqs[peak_global] + corr * (fs / F0_FFT_SIZE)
    else:
        f0 = freqs[peak_global]

    return float(f0)

def estimate_decay_time(signal: np.ndarray, fs: int) -> float:
    """
    Estimate the exponential decay time constant from the time domain envelope tau.
    """
    frame_len = int(0.01 * fs)
    n_frames  = len(signal) // frame_len
    rms = np.array([
        np.sqrt(np.mean(signal[i*frame_len:(i+1)*frame_len]**2))
        for i in range(n_frames)
    ])
    rms = np.maximum(rms, 1e-10)

    peak_idx  = int(np.argmax(rms))
    rms_decay = rms[peak_idx:]
    t_decay   = np.arange(len(rms_decay)) * 0.01

    try:
        def exp_func(t, a, tau):
            return a * np.exp(-t / tau)
        popt, _ = curve_fit(exp_func, t_decay, rms_decay,
                            p0=[rms_decay[0], 1.0],
                            bounds=([0, 0.05], [np.inf, 20.0]),
                            maxfev=2000)
        tau = float(popt[1])
    except Exception:
        tau = 1.0

    return float(np.clip(tau, 0.1, 10.0))


def get_spectral_amplitudes(wav_path: str, freqs_hz: list) -> np.ndarray:
    """
    Read the actual amplitude at each frequency from the original recording spectrum.
    """
    signal, fs = sf.read(wav_path, always_2d=False)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    signal = signal.astype(np.float64)

    attack_len = min(int(F0_WINDOW_S * fs), len(signal))
    n      = min(F0_FFT_SIZE, attack_len)
    window = np.hanning(n)
    frame  = signal[:n] * window
    if len(frame) < F0_FFT_SIZE:
        frame = np.concatenate([frame, np.zeros(F0_FFT_SIZE - len(frame))])

    mag    = np.abs(np.fft.rfft(frame, n=F0_FFT_SIZE))
    f_axis = np.fft.rfftfreq(F0_FFT_SIZE, d=1.0 / fs)

    amps = np.array([float(np.interp(f, f_axis, mag)) for f in freqs_hz])

    max_amp = np.max(amps)
    if max_amp > 1e-10:
        amps = amps / max_amp

    return amps


#%% Modal Synthesis

def synthesize_with_decay(f0: float, n_harmonics: int,
                          amplitudes: np.ndarray, tau: float,
                          duration: float = DURATION,
                          fs: int = FS_OUT) -> np.ndarray:
    """
    Synthesize into fundamental frequency + (n_harmonics-1) integer multiples of harmonics.
    """
    t = np.linspace(0, duration, int(duration * fs), endpoint=False)
    envelope = np.exp(-t / tau)
    signal = np.zeros_like(t)

    for i in range(n_harmonics):
        freq = f0 * (i + 1)
        if freq >= fs / 2:
            break
        amp = float(amplitudes[i]) if i < len(amplitudes) else 0.0
        signal += amp * np.sin(2.0 * np.pi * freq * t)

    signal *= envelope

    peak = np.max(np.abs(signal))
    if peak > 1e-6:
        signal = signal / peak * 0.9

    return signal.astype(np.float32)


#%% Main

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir    = os.path.join(script_dir, OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'═' * 62}")
    print(f"  Modal Synthesis  (YIN f0 | spectral amps | exp decay)")
    print(f"  Output → {out_dir}")
    print(f"{'═' * 62}")

    for instrument, folder_name in INSTRUMENT_FOLDERS.items():
        folder_path = os.path.join(script_dir, folder_name)

        if not os.path.isdir(folder_path):
            print(f"\n[SKIP] Folder not found: {folder_path}")
            continue

        wav_files = sorted(
            f for f in os.listdir(folder_path) if f.lower().endswith('.wav')
        )
        if not wav_files:
            print(f"\n[SKIP] No WAV files in: {folder_path}")
            continue

        print(f"\n  Instrument : {instrument}  ({len(wav_files)} files)")

        for wav_name in wav_files:
            wav_path = os.path.join(folder_path, wav_name)
            stem     = os.path.splitext(wav_name)[0]

            # Trash kalimba: skip files not in whitelist
            if instrument == "trash_kalimba" and stem not in TRASH_WHITELIST:
                print(f"\n  ▷  {wav_name}  [skipped]")
                continue

            print(f"\n  ▶  {wav_name}")
            try:
                # 1. HPS
                f0   = detect_fundamental(wav_path)
                note = freq_to_note(f0)
                ref_freq = 440.0 * (2.0 ** ((69 + [i for i,(f,n) in enumerate(NOTE_TABLE) if n==note][0] + NOTE_MIDI_MIN - 69) / 12.0))
                best_ref = min(NOTE_TABLE, key=lambda x: abs(12.0 * np.log2(f0 / x[0])))[0]
                cents_off = 1200.0 * np.log2(f0 / best_ref)
                print(f"    f0    : {f0:.1f} Hz  →  {note}  ({cents_off:+.0f} cents)")

                # 2. Decay
                sig_raw, fs = sf.read(wav_path, always_2d=False)
                if sig_raw.ndim > 1:
                    sig_raw = sig_raw.mean(axis=1)
                tau = estimate_decay_time(sig_raw.astype(np.float64), fs)
                print(f"    tau   : {tau:.3f} s")

                # 3. Amolitude
                harmonic_freqs = [f0 * (i + 1) for i in range(N_HARMONICS)]
                amps = get_spectral_amplitudes(wav_path, harmonic_freqs)
                print(f"    amps  : " + "  ".join(f"{a:.3f}" for a in amps))

                # 4. Systhesis
                audio = synthesize_with_decay(
                    f0=f0, n_harmonics=N_HARMONICS,
                    amplitudes=amps, tau=tau,
                    duration=DURATION, fs=FS_OUT
                )

                # 5. Save
                out_name = f"{stem}_{note}.wav"
                out_path = os.path.join(out_dir, out_name)
                sf.write(out_path, audio, FS_OUT)
                print(f"    Saved → {out_name}")

            except Exception as exc:
                import traceback
                print(f"    [ERROR] {exc}")
                traceback.print_exc()

    print(f"\n{'═' * 62}")
    print(f"  Done.  Files in:  {out_dir}")
    print(f"{'═' * 62}\n")


if __name__ == "__main__":
    main()