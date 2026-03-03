import numpy as np
from scipy.signal import butter, filtfilt, hilbert, stft
from scipy.optimize import least_squares
import soundfile as sf



# ------------------------------------------------------------
# Utility: narrow bandpass around modal frequency
# ------------------------------------------------------------
def bandpass_mode(signal, fs, f0, bandwidth_hz=80.0, order=4):
    nyq = fs / 2
    low = max((f0 - bandwidth_hz/2) / nyq, 1e-5)
    high = min((f0 + bandwidth_hz/2) / nyq, 0.9999)
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)

def detect_onset_from_envelope(env, fs, frac_of_peak=0.1, smooth_ms=5):
    env = np.asarray(env)
    # smooth
    L = max(3, int(smooth_ms/1000*fs))
    kernel = np.ones(L)/L
    env_s = np.convolve(env, kernel, mode="same")

    peak = np.max(env_s)
    thr = frac_of_peak * peak

    idx = np.argmax(env_s >= thr)  # first crossing
    return int(idx)

# ------------------------------------------------------------
# Robust Modal Decay Estimation
# ------------------------------------------------------------
def estimate_modal_decay(signal, fs, f_mode,
                         bandwidth_hz=50.0,
                         attack_skip_ms=180,
                         max_fit_seconds=2.5,
                         debug=False):

    # 1) Bandpass (narrower for kalimba)
    x = bandpass_mode(signal, fs, f_mode, bandwidth_hz)

    # 2) Envelope
    env = np.abs(hilbert(x))
    env = np.maximum(env, 1e-12)

    # 3) Remove attack
    #attack_samples = int((attack_skip_ms / 1000.0) * fs)
    # do this automatically
    attack_samples=detect_onset_from_envelope(env, fs, frac_of_peak=0.1)


    env = env[attack_samples:]
    t = np.arange(len(env)) / fs

    # 4) Restrict max fit window
    n_max = min(len(env), int(max_fit_seconds * fs))
    env = env[:n_max]
    t = t[:n_max]

    if len(env) < 50:
        return None

    # Reject flat / near-silent envelopes
    if np.max(env) < 1e-8 or np.std(env) < 1e-10:
        return None

    # ------------------------------------------------------------
    # Nonlinear model from paper:
    # y(t) = sqrt(A^2 * exp(-2*lambda*t) + A_noise^2)
    # ------------------------------------------------------------
    def model(params):
        A, lam, An = params
        return np.sqrt(A ** 2 * np.exp(-2.0 * lam * t) + An ** 2)

    def residuals(params):
        return model(params) - env

    # -------------------------
    # Initial guesses (important)
    # -------------------------
    A0 = float(np.max(env))
    An0 = float(np.percentile(env, 20))  # noise floor estimate

    # Better lambda initial guess from early log-slope (ignore very early transient)
    early_len = max(30, int(0.25 * len(env)))
    early_len = min(early_len, len(env))

    # Avoid log(0)
    early_env = np.maximum(env[:early_len], 1e-12)

    # crude slope in log-domain just for initialization
    slope, intercept = np.polyfit(t[:early_len], np.log(early_env), 1)
    lam0 = float(max(-slope, 0.5))  # clamp to reasonable positive start

    bounds = (
        [0.0, 0.01, 0.0],  # A >= 0, lambda >= 0.01 1/s, An >= 0
        [np.inf, 200.0, np.inf]
    )

    try:
        result = least_squares(
            residuals,
            x0=[A0, lam0, An0],
            bounds=bounds,
            max_nfev=10000
        )

        if (not result.success) or (not np.all(np.isfinite(result.x))):
            return None

        A_est, lam_est, An_est = result.x

        if lam_est <= 0 or not np.isfinite(lam_est):
            return None

        tau = 1.0 / lam_est
        T60 = 6.91 / lam_est
        Q = np.pi * f_mode / lam_est

        # R² in amplitude domain (since we fit amplitude model directly)
        y_pred = model(result.x)
        ss_res = np.sum((env - y_pred) ** 2)
        ss_tot = np.sum((env - np.mean(env)) ** 2)
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        if debug:
            import matplotlib.pyplot as plt
            plt.figure()
            plt.plot(t, env, label="envelope")
            plt.plot(t, y_pred, "--", label="fit")
            plt.yscale("log")
            plt.legend()
            plt.title(f"{f_mode:.1f} Hz  λ={lam_est:.3f}  R²={r2:.2f}")
            plt.show()

        return {
            "lambda": float(lam_est),
            "tau": float(tau),
            "T60": float(T60),
            "Q": float(Q),
            "A0": float(A_est),
            "A_noise": float(An_est),
            "r2": float(r2),
        }

    except Exception:
        return None