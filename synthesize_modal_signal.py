import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Paper-style amplitude estimation (Eq. 3–4)
# ============================================================
def estimate_complex_amplitudes(audio, fs, freqs_hz, lambdas,
                                fit_seconds=1.0,
                                attack_skip_ms=30):
    """
    Estimate complex modal amplitudes alpha_m using least squares.

    Model:
        g(t) ≈ Σ Re{ alpha_m * exp(-lambda_m t) * exp(j*omega_m t) }

    Returns:
        array of complex alpha_m
    """

    audio = np.asarray(audio)

    # --- Skip attack ---
    skip = int((attack_skip_ms / 1000.0) * fs)
    n_samples = min(len(audio) - skip, int(fit_seconds * fs))

    if n_samples < 200:
        return None

    y = audio[skip:skip + n_samples]
    t = np.arange(n_samples) / fs

    # --- Build real-valued matrix ---
    cols = []
    for f, lam in zip(freqs_hz, lambdas):
        omega = 2 * np.pi * f
        decay = np.exp(-lam * t)

        cols.append(decay * np.cos(omega * t))
        cols.append(decay * np.sin(omega * t))

    M = np.column_stack(cols)

    # --- Least squares ---
    coeffs, _, _, _ = np.linalg.lstsq(M, y, rcond=None)

    # --- Convert real+imag to complex ---
    alphas = np.empty(len(freqs_hz), dtype=np.complex128)
    for i in range(len(freqs_hz)):
        alphas[i] = coeffs[2*i] + 1j * coeffs[2*i + 1]

    return alphas


# ============================================================
# Paper-style modal synthesis (Eq. 1)
# ============================================================
def synthesize_modal_signal(modes, fs, duration):
    """
    modes: list of dicts with keys:
        frequency_Hz
        lambda
        alpha (complex)
    """

    t = np.arange(int(duration * fs)) / fs
    y = np.zeros_like(t, dtype=np.float64)

    for m in modes:
        f = m["frequency_Hz"]
        lam = m["lambda"]
        alpha = m["alpha"]

        y += np.real(
            alpha *
            np.exp(-lam * t) *
            np.exp(1j * 2 * np.pi * f * t)
        )

    # Optional normalization (for listening only)
    if np.max(np.abs(y)) > 0:
        y /= np.max(np.abs(y))

    return y


# ============================================================
# Spectrogram plotting (with proper dB range)
# ============================================================
def plot_original_spectrogram(signal, fs, path):
    plt.figure(figsize=(8, 5))
    plt.specgram(signal, NFFT=2048, Fs=fs, noverlap=1024,
                 vmin=-100, vmax=0)
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.title("Original Signal Spectrogram")
    plt.colorbar()
    plt.tight_layout()

    plt.savefig(path, dpi=150)
    plt.close()

def plot_estimated_spectrogram(signal_est, fs,path):
    plt.figure(figsize=(8, 5))
    plt.specgram(signal_est, NFFT=2048, Fs=fs, noverlap=1024,
                 vmin=-100, vmax=0)
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.title("Estimated Modal Signal Spectrogram")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()