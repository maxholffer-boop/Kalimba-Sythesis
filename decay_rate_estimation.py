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


# ------------------------------------------------------------
# Robust Modal Decay Estimation
# ------------------------------------------------------------
def estimate_modal_decay(signal, fs, f_mode,
                         bandwidth_hz=50.0,
                         attack_skip_ms=30,
                         max_fit_seconds=2.5,
                         debug=False):

    # 1) Bandpass (narrower for kalimba)
    x = bandpass_mode(signal, fs, f_mode, bandwidth_hz)

    # 2) Envelope
    env = np.abs(hilbert(x))
    env = np.maximum(env, 1e-12)

    # 3) Remove attack
    attack_samples = int((attack_skip_ms / 1000.0) * fs)
    env = env[attack_samples:]
    t = np.arange(len(env)) / fs

    # 4) Restrict max fit window
    n_max = min(len(env), int(max_fit_seconds * fs))
    env = env[:n_max]
    t = t[:n_max]

    if len(env) < 50:
        return None

    # 5) Use log-linear fit (robust and stable)
    log_env = np.log(env)

    # Fit only region where envelope is decreasing
    diff = np.diff(log_env)
    valid = diff < 0

    if np.sum(valid) < 20:
        return None

    t_fit = t[:-1][valid]
    y_fit = log_env[:-1][valid]

    coef = np.polyfit(t_fit, y_fit, 1)
    slope = coef[0]

    if slope >= 0:
        return None

    lam = -slope
    tau = 1.0 / lam
    T60 = 6.91 / lam
    Q = np.pi * f_mode / lam

    # R² in log domain (much more meaningful)
    y_pred = np.polyval(coef, t_fit)
    ss_res = np.sum((y_fit - y_pred)**2)
    ss_tot = np.sum((y_fit - np.mean(y_fit))**2)
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0

    if debug:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(t, log_env, label="log envelope")
        plt.plot(t_fit, y_pred, '--', label="fit")
        plt.legend()
        plt.title(f"{f_mode:.1f} Hz  λ={lam:.3f}  R²={r2:.2f}")
        plt.show()

    return {
        "lambda": float(lam),
        "tau": float(tau),
        "T60": float(T60),
        "Q": float(Q),
        "A0": float(np.exp(coef[1])),
        "A_noise": 0.0,
        "r2": float(r2),
    }