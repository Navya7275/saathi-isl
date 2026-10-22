"""
Landmark smoothing, written by hand: One Euro filter + a Kalman filter to compare.

THE PROBLEM
MediaPipe's points shake by a pixel or two every frame even when the hand is
perfectly still ("jitter"). A plain moving average removes jitter but makes
fast movements lag behind. Signs are made of fast movements, so lag is bad.

ONE EURO FILTER (Casiez, Roussel & Vogel, CHI 2012)
An exponential low-pass filter whose cutoff frequency changes with speed:

    x_hat = a * x + (1 - a) * x_hat_prev          (exponential smoothing)
    a     = r / (r + 1),  r = 2*pi*fc*dt          (a small -> heavy smoothing)
    fc    = min_cutoff + beta * |speed|           (the key idea)

- Hand still -> speed ~ 0 -> fc = min_cutoff (low) -> heavy smoothing -> no jitter.
- Hand moving fast -> fc grows -> light smoothing -> little lag.
The speed itself is noisy, so it is smoothed too, with a fixed cutoff d_cutoff.

KALMAN FILTER (constant-velocity model), for comparison
Assumes each coordinate moves at a roughly constant speed and the measurement
has noise. Each frame it PREDICTS where the point should be (pos + vel*dt),
then CORRECTS towards the measurement, trusting it more or less depending on
two knobs: r (how noisy MediaPipe is) and q (how much speed can change).

MISSING DATA
Both filters run on all 159 numbers at once (vectorized with NumPy), and take
a `valid` mask. Missing numbers output 0. If a part comes back within
`reset_after_s` seconds we continue from the old state (a flicker); if it was
gone longer, we start fresh (otherwise we'd "drag" in from an old position).

Units: filters run on RAW MediaPipe coordinates (x, y in 0..1 of the image),
before normalization, so beta / q / r are in those units.
"""

import numpy as np

from src.preprocess.masks import element_mask, part_presence


class _StreamingFilter:
    """Shared bookkeeping: per-number 'last seen' time, reset logic, masking."""

    def __init__(self, dim, reset_after_s):
        self.dim = dim
        self.reset_after_s = reset_after_s
        self.reset()

    def reset(self):
        self.t_last = np.full(self.dim, np.nan)  # NaN = never seen / reset
        self.estimate = np.zeros(self.dim)

    def __call__(self, x, t, valid=None):
        """
        x:     (dim,) new measurement
        t:     time of this measurement in seconds
        valid: (dim,) bool, False where the measurement is missing
        returns (dim,) smoothed values (0 where missing)
        """
        x = np.asarray(x, dtype=np.float64)
        valid = np.ones(self.dim, bool) if valid is None else np.asarray(valid, bool)

        gap = t - self.t_last  # NaN where never seen
        # Start fresh where: never seen, or gone longer than reset_after_s.
        fresh = valid & ~(gap <= self.reset_after_s)  # ~(NaN <= k) is True
        cont = valid & ~fresh

        if fresh.any():
            self._init(fresh, x)
        if cont.any():
            # Guard against duplicate/backwards timestamps.
            dt = np.maximum(gap, 1e-3)
            self._step(cont, x, dt)

        self.t_last[valid] = t
        return np.where(valid, self.estimate, 0.0).astype(np.float32)

    def _init(self, m, x):
        raise NotImplementedError

    def _step(self, m, x, dt):
        raise NotImplementedError


def _alpha(dt, cutoff):
    """Smoothing factor for an exponential filter with this cutoff frequency (Hz)."""
    r = 2 * np.pi * cutoff * dt
    return r / (r + 1)


class OneEuroFilter(_StreamingFilter):
    def __init__(self, dim, min_cutoff=1.0, beta=10.0, d_cutoff=1.0, reset_after_s=0.3):
        self.min_cutoff = min_cutoff  # Hz. Lower = smoother when still, but more lag.
        self.beta = beta              # How fast the cutoff rises with speed.
        self.d_cutoff = d_cutoff      # Hz. Smoothing of the speed estimate.
        super().__init__(dim, reset_after_s)

    def reset(self):
        super().reset()
        self.speed = np.zeros(self.dim)  # smoothed speed (units per second)

    def _init(self, m, x):
        self.estimate[m] = x[m]
        self.speed[m] = 0.0

    def _step(self, m, x, dt):
        dt = dt[m]
        prev = self.estimate[m]

        # 1. Raw speed, then smooth it (it's very noisy on its own).
        raw_speed = (x[m] - prev) / dt
        a_d = _alpha(dt, self.d_cutoff)
        speed = a_d * raw_speed + (1 - a_d) * self.speed[m]

        # 2. Cutoff grows with speed -> less smoothing when moving fast.
        cutoff = self.min_cutoff + self.beta * np.abs(speed)

        # 3. Ordinary exponential smoothing with that cutoff.
        a = _alpha(dt, cutoff)
        self.estimate[m] = a * x[m] + (1 - a) * prev
        self.speed[m] = speed


class KalmanFilterCV(_StreamingFilter):
    """
    1-D constant-velocity Kalman filter, run independently on every number.
    State per number: position p, velocity v, and a 2x2 covariance
    P = [[P00, P01], [P01, P11]] (how unsure we are). Written out with plain
    arrays instead of matrices so all 159 filters run in one NumPy step.
    """

    def __init__(self, dim, q=1.0, r=1e-5, reset_after_s=0.3):
        self.q = q  # process noise: how much the velocity may change (bigger = follows faster)
        self.r = r  # measurement noise variance: how much MediaPipe jitters
        super().__init__(dim, reset_after_s)

    def reset(self):
        super().reset()
        self.vel = np.zeros(self.dim)
        self.P00 = np.zeros(self.dim)
        self.P01 = np.zeros(self.dim)
        self.P11 = np.zeros(self.dim)

    def _init(self, m, x):
        self.estimate[m] = x[m]   # trust the first measurement for position
        self.vel[m] = 0.0         # no idea about velocity yet...
        self.P00[m] = self.r
        self.P01[m] = 0.0
        self.P11[m] = 1.0         # ...so velocity uncertainty starts large

    def _step(self, m, x, dt):
        dt, q, r = dt[m], self.q, self.r
        p, v = self.estimate[m], self.vel[m]
        P00, P01, P11 = self.P00[m], self.P01[m], self.P11[m]

        # PREDICT: move by velocity; uncertainty grows (F P F^T + Q).
        p = p + v * dt
        P00 = P00 + 2 * dt * P01 + dt * dt * P11 + q * dt**4 / 4
        P01 = P01 + dt * P11 + q * dt**3 / 2
        P11 = P11 + q * dt**2

        # UPDATE: blend prediction with measurement using the Kalman gain K.
        S = P00 + r              # total uncertainty of the predicted measurement
        K0, K1 = P00 / S, P01 / S
        innovation = x[m] - p    # how far the measurement is from the prediction
        p = p + K0 * innovation
        v = v + K1 * innovation
        P11 = P11 - K1 * P01     # (uses the OLD P01, so compute before P01 changes)
        P01 = P01 - K0 * P01
        P00 = P00 - K0 * P00

        self.estimate[m], self.vel[m] = p, v
        self.P00[m], self.P01[m], self.P11[m] = P00, P01, P11


def smooth_sequence(frames, t, method="one_euro", **params):
    """
    Run a filter over a whole clip, frame by frame, exactly like live use.
    frames: (N, 159) raw keypoints; t: (N,) seconds. Returns (N, 159) float32.
    """
    frames = np.asarray(frames)
    cls = {"one_euro": OneEuroFilter, "kalman": KalmanFilterCV}[method]
    filt = cls(frames.shape[1], **params)
    valid = element_mask(part_presence(frames))
    return np.stack([filt(frames[i], t[i], valid[i]) for i in range(len(frames))])


def jitter_score(x):
    """
    How shaky a signal is: RMS of the second difference (x[i+1] - 2x[i] + x[i-1]).
    The second difference ignores steady movement (constant speed gives 0),
    so mostly what's left is frame-to-frame shaking.
    x: (N,) or (N, D). Lower is smoother.
    """
    x = np.asarray(x, dtype=np.float64)
    d2 = x[2:] - 2 * x[1:-1] + x[:-2]
    return float(np.sqrt(np.mean(d2**2)))
