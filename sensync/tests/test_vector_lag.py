import numpy as np
from scipy.spatial.transform import Rotation
from sensync.align.vector import estimate_pair_vec

DT = 0.01

def _vec(n, seed):
    rng = np.random.default_rng(seed)
    k = np.exp(-np.arange(-60, 61) ** 2 / (2 * 15.0 ** 2)); k /= k.sum()
    return np.stack([np.convolve(rng.standard_normal(n), k, "same") for _ in range(3)], 1)

def test_recovers_lag_through_unknown_rotation_and_scale():
    A = _vec(6000, 1); R = Rotation.random(random_state=3).as_matrix()
    B = 2.5 * np.roll(A, 41, axis=0) @ R.T + 0.03 * np.random.default_rng(4).standard_normal(A.shape)
    e = estimate_pair_vec(A, B, DT)
    assert abs(e["lag_s"] - 0.41) < 0.005 and e["peak_r"] > 0.95 and not e["at_boundary"]

def test_sign_flipped_channels_do_not_confuse_it():
    A = _vec(6000, 5); B = -np.roll(A, 20, axis=0)
    e = estimate_pair_vec(A, B, DT)
    assert abs(e["lag_s"] - 0.20) < 0.005

def test_unrelated_vectors_have_low_r2():
    e = estimate_pair_vec(_vec(6000, 6), _vec(6000, 7), DT)
    assert e is None or e["peak_r"] < 0.5 or e["block_std_s"] > 0.05 or np.isnan(e["block_std_s"])


def test_vector_sigma_is_calibrated_on_clean_synthetic_signals():
    z = []
    for s in range(16):
        A = _vec(6000, 10 + s); R = Rotation.random(random_state=s).as_matrix(); lag = 30 + 3 * s
        B = 2.0 * np.roll(A, lag, axis=0) @ R.T + 0.2 * np.random.default_rng(200 + s).standard_normal(A.shape)
        e = estimate_pair_vec(A, B, DT)
        z.append((e["lag_s"] - lag * DT) / e["sigma_s"])
    assert 0.6 < np.std(z) < 1.5
