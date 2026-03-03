#%% Import
import os
import numpy as np
import soundfile as sf
import matplotlib

from decay_rate_estimation import estimate_modal_decay

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, medfilt
import pandas as pd

# Folders to process
# key: folder name
INSTRUMENT_FOLDERS = {
    "thomann_kalimba": "kalimba_thomann",
    "meinl_kalimba":   "kalimba_meinl",
    "trash_kalimba":   "kalimba_trash",}

# Plots saving
OUTPUT_PLOT_DIR = "output_1"

#%% Parameters

# FFT parameters
FFT_LOW_SIZE  = 2**15      # large FFT for low-freq range  (resolves close doublets)
FFT_HIGH_SIZE = 2**13      # small FFT for high-freq range (better SNR for fast-decaying modes)
SPLIT_FREQ_HZ = 3000       # Hz: boundary between the two FFT regions

# Hann-Poisson window gamma
HP_GAMMA_LOW  = 7          # for low-freq window
HP_GAMMA_HIGH = 3          # for high-freq window

# Adaptive threshold
MEDIAN_FILTER_BINS  = 101  # must be odd; smoothing window for envelope estimate
THRESHOLD_OFFSET_DB_LOW = 8    # dB above the fitted envelope
                           # raise  => fewer modes picked (stricter)
                           # lower  => more  modes picked (looser)
THRESHOLD_OFFSET_DB_HIGH = 8.0

#  Peak picking constraints
MIN_PEAK_DIST_HZ = 20.0    # minimum Hz spacing between two accepted peaks
MIN_FREQ_HZ      = 150.0    # ignore peaks below this frequency
MAX_FREQ_HZ      = 16000.0 # ignore peaks above this frequency


#%% Signal Processing Functions

def hann_poisson(N: int, gamma: float) -> np.ndarray:
    """
    Hann-Poisson window of length N with parameter gamma.
    To eliminate the side lobes.
    """
    n = np.arange(N)
    hann    = 0.5 * (1.0 - np.cos(2.0 * np.pi * n / (N - 1)))
    poisson = np.exp(-gamma * np.abs(N - 1 - 2 * n) / (N - 1))
    return hann * poisson


def highpass_filter(signal: np.ndarray, cutoff_hz: float, fs: int) -> np.ndarray:
    """
    4th-order zero-phase Butterworth high-pass filter.
    To filter out low-frequency noise half an octave below the fundamental frequency.
    """
    nyq = fs / 2.0
    cutoff_hz = float(np.clip(cutoff_hz, 10.0, nyq * 0.99))
    b, a = butter(4, cutoff_hz / nyq, btype='high')
    return filtfilt(b, a, signal)


def estimate_f0(signal: np.ndarray, fs: int) -> float:
    """
    Rough fundamental estimate via autocorrelation on first 100 ms.
    To provide a cutoff frequency reference for the high-pass filter.
    """
    seg = signal[:int(0.1 * fs)]
    corr = np.correlate(seg, seg, mode='full')[len(seg) - 1:]
    lo = int(fs / 2000)
    hi = min(int(fs / 50), len(corr) - 1)
    if lo >= hi:
        return 200.0
    f0 = fs / float(lo + int(np.argmax(corr[lo:hi])))
    return float(np.clip(f0, 50.0, 2000.0))


def windowed_spectrum_db(signal: np.ndarray, fft_size: int,
                         window: np.ndarray, fs: int):
    """
    Apply window to signal, zero-pad to fft_size, compute magnitude spectrum.
    To do the double FFT
    """
    n = min(len(signal), len(window))
    frame = signal[:n] * window[:n]
    if len(frame) < fft_size:
        frame = np.concatenate([frame, np.zeros(fft_size - len(frame))])
    mag = np.abs(np.fft.rfft(frame, n=fft_size))
    mag = np.maximum(mag, 1e-12)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / fs)
    return freqs, 20.0 * np.log10(mag)


def build_adaptive_threshold_low(spec_db, freqs,
                              med_bins=MEDIAN_FILTER_BINS,
                              offset_db=THRESHOLD_OFFSET_DB_LOW):
    """
    Adaptive low frequency threshold = linear fit to median-filtered spectral envelope + offset_db.
    """
    if med_bins % 2 == 0:
        med_bins += 1
    envelope = medfilt(spec_db, kernel_size=med_bins)
    x = np.arange(len(envelope), dtype=float)
    coeffs = np.polyfit(x, envelope, deg=1)
    trend = np.polyval(coeffs, x)
    return trend + offset_db, envelope

def build_adaptive_threshold_high(spec_db, freqs,
                                   med_bins=MEDIAN_FILTER_BINS,
                                   offset_db=THRESHOLD_OFFSET_DB_HIGH):
    """
        Adaptive low frequency threshold = linear fit in the logarithmic frequency domain + offset_db.
        """
    if med_bins % 2 == 0:
        med_bins += 1
    envelope = medfilt(spec_db, kernel_size=med_bins)
    x = np.log10(freqs)
    coeffs = np.polyfit(x, envelope, deg=1)
    trend = np.polyval(coeffs, x)
    return trend + offset_db, envelope

def pick_peaks(spec_db: np.ndarray, threshold: np.ndarray,
               freqs: np.ndarray) -> np.ndarray:
    """
    The modals picked up in three steps
    To return modal frequencies at local maxima that are:
      - strictly above the adaptive threshold
      - within [MIN_FREQ_HZ, MAX_FREQ_HZ]
      - at least MIN_PEAK_DIST_HZ apart
    """
    local_max = np.zeros(len(spec_db), dtype=bool)
    local_max[1:-1] = ((spec_db[1:-1] > spec_db[:-2]) &
                       (spec_db[1:-1] > spec_db[2:]))

    valid_mask = (local_max &
                  (spec_db > threshold) &
                  (freqs >= MIN_FREQ_HZ) &
                  (freqs <= MAX_FREQ_HZ))
    candidates = np.where(valid_mask)[0]

    if len(candidates) == 0:
        return np.array([])

    # Greedy minimum-distance enforcement: process strongest peaks first
    order = candidates[np.argsort(spec_db[candidates])[::-1]]
    kept  = []
    for idx in order:
        f = freqs[idx]
        if all(abs(f - freqs[k]) >= MIN_PEAK_DIST_HZ for k in kept):
            kept.append(idx)

    return np.sort(freqs[kept])


#%% Main Modes Extraction

def extract_modes(wav_path: str, plot_save_path: str = None) -> list:
    """
    Full pipeline for a single pre-segmented single-note WAV.
    """
    # 1. Load audio
    signal, fs = sf.read(wav_path, always_2d=False)

    # 2. High-pass filter half an octave below estimated fundamental
    #    Reduces spurious low-freq noise peaks
    signal = highpass_filter(signal, 60.0, fs)

    # 3a. Low-frequency range  (≤ SPLIT_FREQ_HZ)
    win_lo = hann_poisson(min(FFT_LOW_SIZE, len(signal)), HP_GAMMA_LOW)
    freqs_lo, spec_lo = windowed_spectrum_db(signal, FFT_LOW_SIZE, win_lo, fs)
    mask_lo   = freqs_lo <= SPLIT_FREQ_HZ
    f_lo, s_lo = freqs_lo[mask_lo], spec_lo[mask_lo]
    thr_lo, _ = build_adaptive_threshold_low(s_lo, f_lo)
    peaks_lo  = pick_peaks(s_lo, thr_lo, f_lo)

    # 3b. High-frequency range (> SPLIT_FREQ_HZ)
    win_hi = hann_poisson(min(FFT_HIGH_SIZE, len(signal)), HP_GAMMA_HIGH)
    freqs_hi, spec_hi = windowed_spectrum_db(signal, FFT_HIGH_SIZE, win_hi, fs)
    mask_hi = freqs_hi > SPLIT_FREQ_HZ
    f_hi, s_hi = freqs_hi[mask_hi], spec_hi[mask_hi]
    thr_hi, _ = build_adaptive_threshold_high(s_hi, f_hi)

    # 4. Merge
    peaks_hi = pick_peaks(s_hi, thr_hi, f_hi)
    all_peaks = np.sort(np.concatenate([peaks_lo, peaks_hi]))

    if plot_save_path:
        audio_save_path = plot_save_path.replace('.png', '_filtered.wav')
        sf.write(audio_save_path, signal, fs)

    # 5. Plot
    if plot_save_path:
        _make_plot(f_lo, s_lo, thr_lo,
                   f_hi, s_hi, thr_hi,
                   all_peaks, wav_path, plot_save_path)

    return [round(float(f), 2) for f in all_peaks]


#%% Main Modes Plots

def _make_plot(f_lo, s_lo, thr_lo,
               f_hi, s_hi, thr_hi,
               peaks, wav_path, save_path):

    fig, ax = plt.subplots(figsize=(11, 5))

    freqs_all = np.concatenate([f_lo, f_hi])
    spec_all  = np.concatenate([s_lo, s_hi])
    thr_all   = np.concatenate([thr_lo, thr_hi])

    # Spectrum
    ax.semilogx(freqs_all, spec_all,
                color='black', linewidth=0.6, label='Spectrum')

    # Adaptive threshold
    ax.semilogx(freqs_all, thr_all,
                color='red', linewidth=1.8,
                label=f'Adaptive threshold  (low+{THRESHOLD_OFFSET_DB_LOW:.0f} / high+{THRESHOLD_OFFSET_DB_HIGH:.0f} dB)')

    # Detected modes
    if len(peaks) > 0:
        peak_db     = np.interp(peaks, freqs_all, spec_all)

        ax.scatter(peaks, peak_db,
                   color='dodgerblue', s=18, zorder=5,
                   label=f'Detected modes  (n = {len(peaks)})')

    ax.set_xlim(MIN_FREQ_HZ, MAX_FREQ_HZ)
    ax.set_ylim(-90, 90)
    ax.set_xlabel('Frequency (Hz)', fontsize=12)
    ax.set_ylabel('Magnitude (dB)', fontsize=12)
    ax.set_title(os.path.basename(wav_path), fontsize=11)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, which='both', linestyle=':', linewidth=0.4, alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"    Plot  →  {save_path}")


#%% Entry Point

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_dir   = os.path.join(script_dir, OUTPUT_PLOT_DIR)
    os.makedirs(plot_dir, exist_ok=True)

    decay_output_dir = os.path.join(script_dir, "decay_results")
    os.makedirs(decay_output_dir, exist_ok=True)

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

        print(f"\n{'═' * 62}")
        print(f"  Instrument : {instrument}")
        print(f"  Folder     : {folder_path}")
        print(f"  Files      : {len(wav_files)}")
        print(f"{'═' * 62}")

        for wav_name in wav_files:
            wav_path  = os.path.join(folder_path, wav_name)
            plot_name = f"{instrument}__{os.path.splitext(wav_name)[0]}.png"
            plot_path = os.path.join(plot_dir, plot_name)

            print(f"\n  ▶  {wav_name}")

            try:
                # --------------------------------------------------
                # 1) Detect modes
                # --------------------------------------------------
                modes = extract_modes(wav_path, plot_save_path=plot_path)
                print(f"    Modes detected : {len(modes)}")

                # Load signal once
                signal, fs = sf.read(wav_path)

                rows = []

                # --------------------------------------------------
                # 2) Estimate decay for each mode
                # --------------------------------------------------
                for f in modes:

                    decay = estimate_modal_decay(
                        signal=signal,
                        fs=fs,
                        f_mode=f,
                        max_fit_seconds=3.0,
                        bandwidth_hz=80.0,
                        debug=False
                    )

                    if decay is None:
                        print(f"    {f:8.1f} Hz  →  fit failed")
                        continue

                    if decay["r2"] < 0.4:
                        print(f"    {f:8.1f} Hz  →  rejected (R²={decay['r2']:.2f})")
                        continue

                    print(
                        f"    {f:8.1f} Hz  | "
                        f"λ={decay['lambda']:.3f} 1/s | "
                        f"τ={decay['tau']:.3f} s | "
                        f"T60={decay['T60']:.3f} s | "
                        f"Q={decay['Q']:.1f}"
                    )

                    rows.append({
                        "instrument": instrument,
                        "file": wav_name,
                        "frequency_Hz": f,
                        **decay
                    })

                # --------------------------------------------------
                # 3) Save decay results file
                # --------------------------------------------------
                if rows:
                    df = pd.DataFrame(rows)

                    csv_name = (
                        f"{instrument}__"
                        f"{os.path.splitext(wav_name)[0]}__decay.csv"
                    )
                    csv_path = os.path.join(decay_output_dir, csv_name)

                    df.to_csv(csv_path, index=False)

                    print(f"    Decay file saved → {csv_path}")

            except Exception as exc:
                print(f"    [ERROR] {exc}")

    print(f"\n{'═' * 62}")
    print(f"  Done.")
    print(f"  Spectrum plots  →  {plot_dir}")
    print(f"  Decay CSV files →  {decay_output_dir}")
    print(f"{'═' * 62}\n")


if __name__ == "__main__":
    main()