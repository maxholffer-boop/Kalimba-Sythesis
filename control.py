#%% Entry Point
import os

import numpy as np
import soundfile as sf
import pandas as pd

from Modes_Searching import extract_modes
from decay_rate_estimation import estimate_modal_decay
from synthesize_modal_signal import (
    synthesize_modal_signal,
    plot_original_spectrogram,
    plot_estimated_spectrogram,
    estimate_complex_amplitudes   # <-- NEW
)

# Folders to process
INSTRUMENT_FOLDERS = {
    "thomann_kalimba": "kalimba_thomann",
    "meinl_kalimba":   "kalimba_meinl",
    "trash_kalimba":   "kalimba_trash",
}

OUTPUT_PLOT_DIR = "output_sys"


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
            f for f in os.listdir(folder_path)
            if f.lower().endswith('.wav')
        )

        if not wav_files:
            print(f"\n[SKIP] No WAV files in: {folder_path}")
            continue

        print(f"\n{'═'*60}")
        print(f"Instrument: {instrument}")
        print(f"{'═'*60}")

        for wav_name in wav_files:

            wav_path = os.path.join(folder_path, wav_name)
            print(f"\n▶ Processing: {wav_name}")

            try:
                # --------------------------------------------------
                # 1) Detect modal frequencies
                # --------------------------------------------------
                modes = extract_modes(wav_path)
                print(f"  Modes detected: {len(modes)}")

                signal, fs = sf.read(wav_path)

                rows = []

                # --------------------------------------------------
                # 2) Estimate decay parameters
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
                        continue

                    if decay["r2"] < 0.2:
                        print(f" {f:8.1f} Hz → rejected (R²={decay['r2']:.2f})")
                        continue

                    print(
                        f"  {f:8.1f} Hz | "
                        f"λ={decay['lambda']:.3f} | "
                        f"T60={decay['T60']:.2f}s | "
                        f"Q={decay['Q']:.1f}"
                    )

                    rows.append({
                        "frequency_Hz": f,
                        "lambda": decay["lambda"],
                        "tau": decay["tau"],
                        "T60": decay["T60"],
                        "Q": decay["Q"],
                        "r2": decay["r2"]
                    })

                if not rows:
                    print("  No valid modes.")
                    continue

                # --------------------------------------------------
                # 3) Estimate complex amplitudes (paper Eq. 3–4)
                # --------------------------------------------------
                freqs = [r["frequency_Hz"] for r in rows]
                lambdas = [r["lambda"] for r in rows]

                alphas = estimate_complex_amplitudes(
                    signal,
                    fs,
                    freqs,
                    lambdas,
                    fit_seconds=1.0,
                    attack_skip_ms=30
                )

                if alphas is None:
                    print("  Amplitude estimation failed.")
                    continue

                for r, a in zip(rows, alphas):
                    r["alpha"] = a

                # --------------------------------------------------
                # 4) Synthesize using complex amplitudes
                # --------------------------------------------------
                duration = len(signal) / fs
                signal_est = synthesize_modal_signal(rows, fs, duration)

                # --------------------------------------------------
                # 5) Save plots and save sound
                # --------------------------------------------------
                # Make sure it's mono float
                signal_est = np.asarray(signal_est, dtype=np.float32)

                # Optional: prevent clipping (recommended)
                peak = np.max(np.abs(signal_est))
                if peak > 0:
                    signal_est = 0.99 * signal_est / peak

                # Save WAV next to your CSV results
                wav_out_dir = os.path.join(script_dir, "synth_results")
                os.makedirs(wav_out_dir, exist_ok=True)

                out_wav_path = os.path.join(
                    OUTPUT_PLOT_DIR,
                    f"{instrument}__{os.path.splitext(wav_name)[0]}__synth.wav"
                )

                sf.write(out_wav_path, signal_est, fs, subtype="PCM_16")
                print(f"    Synth WAV saved → {OUTPUT_PLOT_DIR}")

                fig_out_path = os.path.join(
                    OUTPUT_PLOT_DIR,
                    f"{instrument}__{os.path.splitext(wav_name)[0]}__original.png"
                )
                plot_original_spectrogram(signal, fs,fig_out_path)
                fig_out_path_est = os.path.join(
                    OUTPUT_PLOT_DIR,
                    f"{instrument}__{os.path.splitext(wav_name)[0]}__estimated.png"
                )
                plot_estimated_spectrogram(signal_est, fs,fig_out_path_est)

                print("  Synthesis complete.")


            except Exception as exc:
                print(f"  [ERROR] {exc}")

    print("\nDone.")


if __name__ == "__main__":
    main()