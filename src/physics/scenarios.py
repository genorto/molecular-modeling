from dataclasses import dataclass

import numpy as np

from .analysis import GAMMA, layer_velocities, sudden_equilibrium, temperature, wall_pressure
from .integrator import Simulation
from .state import Vessel, initial_gas


@dataclass
class Trace:
    volume: np.ndarray
    temperature: np.ndarray
    piston_speed: np.ndarray
    energy_residual: np.ndarray
    frames: list


def stationary(radius=0.007, seed=7, animate=False):
    vessel = Vessel(1, 0.65, 0.65, radius)
    count = 2048
    position, velocity = initial_gas(vessel, count, 1.0, seed, (1.55, 0.8, 0.4))
    simulation = Simulation(vessel, position, velocity)
    trace, spreads, impulses = [], [], []
    frames = []
    interval = 0.1
    for time in np.linspace(0, 12, 121):
        simulation.advance(time)
        velocity = simulation.velocities
        spreads.append(velocity.std(axis=0))
        trace.append(temperature(velocity, vessel.mass))
        impulses.append(simulation.impulses)
        if animate:
            frames.append((simulation.positions, vessel.length))

    time = np.linspace(0, 12, 121)
    thermal = np.array(trace)
    impulses = np.array(impulses)
    volume = vessel.length * vessel.S
    window = 6
    end = np.arange(window, len(time))
    pressure = np.array([
        wall_pressure(delta, vessel.sides, window * interval)
        for delta in impulses[end] - impulses[end - window]
    ])
    late_pressure = wall_pressure(impulses[-1] - impulses[60], vessel.sides, 6)
    return {
        "vessel": vessel,
        "time": time,
        "spreads": np.array(spreads),
        "energy_error": np.max(np.abs(thermal / thermal[0] - 1)),
        "pressure_time": time[end] - window * interval / 2,
        "ratio": pressure * volume / (count * thermal[end]),
        "late_ratio": late_pressure * volume / (count * thermal[60:].mean()),
        "collisions": simulation.collisions,
        "frames": frames,
    }


def equilibrated_piston(vessel, count, mass_ratio, seed):
    positions, velocities = initial_gas(vessel, count, 1.0, seed)
    fixed = Simulation(vessel, positions, velocities)
    fixed.advance(2)
    impulses = fixed.impulses
    fixed.advance(5)
    pressure = wall_pressure(fixed.impulses - impulses, vessel.sides, 3)
    moving = Simulation(
        vessel, fixed.positions, fixed.velocities,
        piston_mass=mass_ratio * vessel.mass * count, pressure=pressure,
    )
    moving.advance(4)
    return moving, pressure


def sample_trace(simulation, times, animate=False, on_sample=None):
    rows, frames = [], []
    for time in times:
        simulation.advance(time)
        velocity = simulation.velocities
        thermal = temperature(velocity, simulation.vessel.mass)
        gas_energy = 1.5 * len(velocity) * thermal
        length, speed = simulation.piston
        rows.append((
            length * simulation.vessel.S, thermal, speed,
            gas_energy + simulation.piston_energy - simulation.work,
        ))
        if animate or on_sample is not None:
            position = simulation.positions
            if on_sample is not None:
                on_sample(position, velocity)
            if animate:
                frames.append((position, length))

    volume, thermal, speed, energy = np.array(rows).T
    return Trace(volume, thermal, speed, energy, frames)


def quasistatic(steps=18, seed=7, animate=False):
    vessel = Vessel(1.2, 0.55, 0.55, 0.007)
    count = 4096
    simulation, base_pressure = equilibrated_piston(vessel, count, 0.12, seed)
    ratios = np.linspace(1, 1.8, steps + 1)
    points, frames = [], []
    dwell = 3.0
    relative_times = np.linspace(0.075, dwell, 40)
    for ratio in ratios:
        simulation.set_pressure(ratio * base_pressure)
        trace = sample_trace(simulation, simulation.time + relative_times, animate)
        final = slice(-15, None)
        points.append((trace.volume[final].mean(), trace.temperature[final].mean()))
        if animate:
            frames.extend(trace.frames)

    volume, thermal = np.array(points).T
    return {
        "vessel": vessel,
        "steps": steps,
        "pressure_ratio": ratios,
        "volume_ratio": volume / volume[0],
        "temperature_ratio": thermal / thermal[0],
        "invariant": thermal / thermal[0] * (volume / volume[0]) ** (GAMMA - 1),
        "frames": frames,
    }


def sudden(seed=7, animate=False, *, follow_relaxation=True):
    vessel = Vessel(2.6, 0.42, 0.42, 0.005)
    count = 10_240
    simulation, base_pressure = equilibrated_piston(vessel, count, 0.015, seed)
    simulation.advance(4.5)
    start = simulation.time + 0.6
    before_profiles = []
    pre_times = start + np.linspace(-0.6, 0, 31)
    before = sample_trace(
        simulation, pre_times,
        on_sample=lambda position, velocity: before_profiles.append((position[:, 0], velocity[:, 0])),
    )
    length = before.volume[-1] / vessel.S
    edges = length * np.arange(0.24, 0.84, 0.12)
    distances = length - (edges[1:] + edges[:-1]) / 2
    signals = [layer_velocities(x, vx, edges) for x, vx in before_profiles]

    def measure(position, velocity):
        signals.append(layer_velocities(position[:, 0], velocity[:, 0], edges))

    pressure = 1.25 * base_pressure
    simulation.set_pressure(pressure)
    early_times = np.linspace(0.02, 2.4, 120)
    early = sample_trace(simulation, start + early_times, animate, on_sample=measure)
    result = {
        "vessel": vessel,
        "sound_time": np.concatenate((pre_times - start, early_times)),
        "sound_distances": distances[::-1],
        "sound_signals": np.array(signals)[:, ::-1],
        "ideal_speed": np.sqrt(GAMMA * before.temperature[-1] / vessel.mass),
    }
    if not follow_relaxation:
        return result

    averaging_start = 60.0
    late_times = np.linspace(2.6, 72.0, 348)
    late = sample_trace(simulation, start + late_times, animate)
    theory_volume, theory_temperature = sudden_equilibrium(
        count, before.volume[-1], before.temperature[-1], pressure
    )
    equilibrium = late_times >= averaging_start
    energy = np.concatenate((early.energy_residual, late.energy_residual))
    volume = np.concatenate((before.volume[-1:], early.volume, late.volume))
    thermal = np.concatenate((before.temperature[-1:], early.temperature, late.temperature))
    result.update({
        "time": np.concatenate(([0.0], early_times, late_times)),
        "volume": volume,
        "temperature": thermal,
        "piston_speed": np.concatenate((before.piston_speed[-1:], early.piston_speed, late.piston_speed)),
        "eq_volume": late.volume[equilibrium].mean(),
        "eq_temperature": late.temperature[equilibrium].mean(),
        "eq_volume_std": late.volume[equilibrium].std(),
        "eq_temperature_std": late.temperature[equilibrium].std(),
        "ideal_volume": theory_volume,
        "ideal_temperature": theory_temperature,
        "energy_error": np.max(np.abs(energy / before.energy_residual[-1] - 1)),
        "averaging_start": averaging_start,
        "frames": early.frames[9::10] + late.frames,
    })
    return result
