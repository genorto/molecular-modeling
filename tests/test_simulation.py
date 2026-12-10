import numpy as np
import pytest

from src.physics.integrator import Simulation
from src.physics.state import Vessel, initial_gas


def test_particle_bounces_at_exact_wall_times():
    vessel = Vessel(2, 1, 1, radius=0.1, mass=2)
    simulation = Simulation(vessel, [[0.5, 0.5, 0.5]], [[2, 0, 0]])

    simulation.advance(0.7)
    np.testing.assert_allclose(simulation.positions, [[1.9, 0.5, 0.5]])
    np.testing.assert_allclose(simulation.velocities, [[-2, 0, 0]])
    np.testing.assert_allclose(simulation.impulses, [0, 8, 0, 0, 0, 0])

    simulation.advance(1.7)
    np.testing.assert_allclose(simulation.positions, [[0.3, 0.5, 0.5]])
    np.testing.assert_allclose(simulation.velocities, [[2, 0, 0]])
    np.testing.assert_allclose(simulation.impulses, [8, 8, 0, 0, 0, 0])


def test_oblique_collision_after_cell_crossings():
    vessel = Vessel(10, 4, 4, radius=0.5)
    simulation = Simulation(vessel, [[1, 1, 1], [6, 1.6, 1]], [[2, 0, 0], [0, 0, 0]])

    simulation.advance(2.2)
    assert simulation.collisions == 1
    velocities = simulation.velocities
    np.testing.assert_allclose(velocities, [[0.72, -0.96, 0], [1.28, 0.96, 0]], atol=1e-12)
    np.testing.assert_allclose(velocities.sum(axis=0), [2, 0, 0], atol=1e-12)
    assert 0.5 * (velocities**2).sum() == pytest.approx(2)


def test_simultaneous_corner_reflections():
    simulation = Simulation(Vessel(1, 1, 1, 0.125), [[0.375] * 3], [[1] * 3])
    simulation.advance(0.5)
    np.testing.assert_allclose(simulation.positions, [[0.875] * 3])
    np.testing.assert_allclose(simulation.velocities, [[-1] * 3])
    np.testing.assert_allclose(simulation.impulses, [0, 2, 0, 2, 0, 2])


def test_piston_collision_and_external_work():
    vessel = Vessel(3, 1, 1, radius=0.125)
    simulation = Simulation(
        vessel, [[1.375, 0.5, 0.5]], [[1, 0, 0]], piston_mass=4, pressure=4,
    )

    simulation.advance(1.25)
    length, speed = simulation.piston
    assert length == pytest.approx(2.5 - 0.2 * 0.25 - 0.5 * 0.25**2)
    assert speed == pytest.approx(-0.45)
    assert simulation.positions[0, 0] == pytest.approx(2.375 - 2.2 * 0.25)
    assert simulation.velocities[0, 0] == pytest.approx(-2.2)
    assert simulation.impulses[1] == pytest.approx(3.2)
    assert simulation.work == pytest.approx(4 * (3 - length))
    assert 0.5 * (simulation.velocities**2).sum() + simulation.piston_energy == pytest.approx(
        0.5 + simulation.work
    )

    simulation.set_pressure(2)
    assert simulation.piston == pytest.approx((length, speed))
    simulation.advance(1.5)
    assert simulation.work == pytest.approx(4 * (3 - length) + 2 * (length - simulation.piston[0]))


def test_energy_and_containment_for_many_particles():
    vessel = Vessel(1, 0.6, 0.6, radius=0.008)
    positions, velocities = initial_gas(vessel, 1024, 1.0, seed=10)
    simulation = Simulation(vessel, positions, velocities)
    simulation.advance(1)

    assert simulation.collisions > 1024
    np.testing.assert_allclose((simulation.velocities**2).sum(), (velocities**2).sum(), rtol=1e-12)
    assert np.all(simulation.positions >= vessel.radius - 1e-12)
    assert np.all(simulation.positions <= vessel.sides - vessel.radius + 1e-12)
    i, j = np.triu_indices(len(positions), 1)
    centers = simulation.positions
    assert np.min(np.linalg.norm(centers[i] - centers[j], axis=1)) >= 2 * vessel.radius - 1e-12


def test_initial_overlap_is_rejected():
    with pytest.raises(ValueError, match="перекрываются"):
        Simulation(Vessel(1, 1, 1, 0.08), [[0.2, 0.2, 0.2], [0.3, 0.2, 0.2]], np.zeros((2, 3)))
