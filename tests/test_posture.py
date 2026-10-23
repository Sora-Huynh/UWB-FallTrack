import numpy as np

from uwb_falltrack.features.posture import names, posture_curves


def two_postures(n=3000, switch=1500, gain=1.0):
    rng = np.random.default_rng(0)
    p1, p2 = rng.uniform(1, 2, 88), rng.uniform(1, 2, 88)
    amp = np.empty((3, n, 88), np.float32)
    amp[:, :switch] = p1
    amp[:, switch:] = p2
    return amp * gain


def test_change_peaks_at_the_posture_switch_and_is_zero_far_away():
    c = posture_curves(two_postures())
    assert c.shape == (3000, len(names()))
    for k in range(c.shape[1]):
        assert c[1500, k] >= c[:, k].max() - 1e-6               # the switch is on the plateau of full change
        assert c[200, k] < 1e-5 and c[2800, k] < 1e-5      # same posture on both sides


def test_curves_do_not_depend_on_radar_gain():
    assert np.allclose(posture_curves(two_postures()), posture_curves(two_postures(gain=7.0)), atol=1e-5)
