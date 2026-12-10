from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Vessel:
    length: float
    width: float
    height: float
    radius: float
    mass: float = 1.0

    def __post_init__(self):
        values = (self.length, self.width, self.height, self.radius, self.mass)
        if not all(np.isfinite(value) and value > 0 for value in values):
            raise ValueError("Размеры, радиус и масса должны быть положительными")
        if min(self.length, self.width, self.height) <= 2 * self.radius:
            raise ValueError("Диаметр шарика должен быть меньше каждого размера сосуда")

    @property
    def sides(self):
        return np.array([self.length, self.width, self.height], dtype=float)

    @property
    def S(self):
        return self.width * self.height


def initial_gas(vessel, count, temperature, seed, spreads=(1.0, 1.0, 1.0)):
    if count < 2 or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Для приготовления газа нужны N >= 2 и T > 0")
    spreads = np.asarray(spreads, dtype=float)
    if spreads.shape != (3,) or not np.isfinite(spreads).all() or np.any(spreads <= 0):
        raise ValueError("Нужны три положительных разброса скоростей")

    rng = np.random.default_rng(seed)
    sides = vessel.sides
    spacing = (np.prod(sides) / count) ** (1 / 3)
    cells = np.ceil(sides / spacing).astype(int)
    if np.min(sides / cells) <= 2 * vessel.radius:
        raise ValueError("Начальная решётка слишком плотная для заданного радиуса")

    axes = [(np.arange(n) + 0.5) * side / n for side, n in zip(sides, cells, strict=True)]
    lattice = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    positions = lattice[rng.choice(len(lattice), count, replace=False)]
    velocities = rng.normal(size=(count, 3)) * spreads
    velocities -= velocities.mean(axis=0)
    velocities *= np.sqrt(3 * temperature / (vessel.mass * np.mean((velocities**2).sum(axis=1))))
    return positions, velocities
