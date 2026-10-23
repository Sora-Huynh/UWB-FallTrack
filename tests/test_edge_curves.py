import numpy as np

from uwb_falltrack.features.edge_curves import NAMES, centroid_speed, edge_curves


def test_onset_and_offset_mark_a_burst():
    n = 3000
    e = np.full(n, -8.0)
    e[1000:1100] = -5.0                                  # 2 s burst of motion
    c = edge_curves(e, np.zeros((3, n, 88), np.float32))
    assert c.shape == (n, len(NAMES))
    onset, offset, slope = c[:, 0], c[:, 1], c[:, 2]
    assert abs(int(np.argmax(onset[900:1200])) + 900 - 1000) <= 2      # jumps at the start
    assert offset[1099] >= offset.max() - 1e-6 and offset[1110] < 1  # high up to the end, low after it
    assert slope[1000] > 0 and slope[1099] < 0


def test_centroid_speed_follows_a_moving_target_not_its_position():
    n = 500
    def moving(start):
        d = np.zeros((3, n, 88), np.float32)
        for t in range(n):
            d[:, t, start + t // 25] = 5.0                # moves 1 bin every 0.5 s
        return d
    s1, s2 = centroid_speed(moving(5)), centroid_speed(moving(50))
    assert np.allclose(s1, s2)                            # same motion farther away: same speed
    assert abs(np.median(s1[50:450]) - 2.0) < 0.3         # 2 bins per second
    still = np.zeros((3, n, 88), np.float32); still[:, :, 30] = 5.0
    assert centroid_speed(still).max() < 1e-9
