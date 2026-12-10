import numpy as np
import pytest

from src.physics.analysis import sound_arrivals


def test_sound_speed_from_shifted_velocity_profiles():
    time = np.linspace(-0.6, 2.4, 301)
    distances = np.array([0.4, 0.8, 1.2, 1.6])
    expected_speed = 2.0
    centers = 0.3 + distances / expected_speed
    signals = -np.exp(-0.5 * ((time[:, None] - centers) / 0.14) ** 2)

    speed, arrivals, _, _ = sound_arrivals(time, distances, signals, limit=2.0)

    assert speed == pytest.approx(expected_speed, rel=1e-3)
    np.testing.assert_allclose(np.diff(arrivals), np.diff(centers), atol=1e-4)
