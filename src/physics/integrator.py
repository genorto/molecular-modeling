import heapq
import math

import numpy as np
from numba import types, typed
from numba.experimental import jitclass

from .collisions import collide_piston, collide_spheres, piston_contact, sphere_contact

CELL, WALL, PAIR = 0, 1, 2
EVENT = types.Tuple((types.float64, types.int64, types.int64,
                     types.int64, types.int64, types.int64))
FLOATS = types.float64[::1]
INTS = types.int64[::1]


@jitclass({
    "sides": FLOATS, "radius": types.float64, "mass": types.float64,
    "S": types.float64, "positions": types.float64[:, ::1],
    "velocities": types.float64[:, ::1], "position_times": FLOATS,
    "cell_width": types.float64, "cells": types.int64[:, ::1],
    "heads": INTS, "previous": INTS, "following": INTS, "grid_y": types.int64,
    "grid_z": types.int64, "generation": INTS, "events": types.ListType(EVENT),
    "time": types.float64, "impulses": FLOATS, "pair_count": types.int64,
    "piston_mass": types.float64, "pressure": types.float64, "length": types.float64,
    "piston_velocity": types.float64, "piston_time": types.float64,
    "piston_hit_time": types.float64, "piston_particle": types.int64,
    "external_work": types.float64, "max_x_speed": types.float64,
})
class _Engine:
    def __init__(self, sides, radius, mass, positions, velocities, piston_mass, pressure):
        count = len(positions)
        self.sides = sides
        self.radius = radius
        self.mass = mass
        self.S = sides[1] * sides[2]
        self.positions = positions
        self.velocities = velocities
        self.position_times = np.zeros(count)
        self.generation = np.zeros(count, dtype=np.int64)
        self.events = typed.List.empty_list(EVENT)
        self.time = 0.0
        self.impulses = np.zeros(6)
        self.pair_count = 0
        self.piston_mass = piston_mass
        self.pressure = pressure
        self.length = sides[0]
        self.piston_velocity = 0.0
        self.piston_time = 0.0
        self.piston_hit_time = math.inf
        self.piston_particle = -1
        self.external_work = 0.0
        self.max_x_speed = np.max(np.abs(velocities[:, 0]))

        spacing = (sides[0] * self.S / count) ** (1 / 3)
        self.cell_width = max(2 * radius, min(spacing, sides[0], sides[1], sides[2]))
        self.cells = (positions / self.cell_width).astype(np.int64)
        self.grid_y = int(sides[1] / self.cell_width) + 1
        self.grid_z = int(sides[2] / self.cell_width) + 1
        grid_x = int(sides[0] / self.cell_width) + 2
        self.heads = np.full(grid_x * self.grid_y * self.grid_z, -1, dtype=np.int64)
        self.previous = np.full(count, -1, dtype=np.int64)
        self.following = np.full(count, -1, dtype=np.int64)

        for i in range(count):
            self.insert(i)
        for i in range(count):
            self.schedule(i, True)
        if piston_mass > 0:
            self.find_piston_hit()

    def flat_cell(self, x, y, z):
        return (x * self.grid_y + y) * self.grid_z + z

    def insert(self, i):
        x, y, z = self.cells[i]
        cell = self.flat_cell(x, y, z)
        if cell >= len(self.heads):
            heads = np.full(2 * len(self.heads), -1, dtype=np.int64)
            heads[:len(self.heads)] = self.heads
            self.heads = heads
        head = self.heads[cell]
        self.previous[i] = -1
        self.following[i] = head
        if head >= 0:
            self.previous[head] = i
        self.heads[cell] = i

    def remove(self, i):
        previous = self.previous[i]
        following = self.following[i]
        if previous >= 0:
            self.following[previous] = following
        else:
            x, y, z = self.cells[i]
            self.heads[self.flat_cell(x, y, z)] = following
        if following >= 0:
            self.previous[following] = previous

    def move(self, i):
        self.positions[i] += (self.time - self.position_times[i]) * self.velocities[i]
        self.position_times[i] = self.time

    def schedule(self, i, initial=False):
        self.schedule_neighbors(i, self.schedule_boundary(i), initial)

    def schedule_boundary(self, i):
        soonest = math.inf
        kind = CELL
        face = 0
        for axis in range(3):
            velocity = self.velocities[i, axis]
            if velocity == 0:
                continue
            positive = int(velocity > 0)
            wall = self.sides[axis] - self.radius if positive else self.radius
            edge = (self.cells[i, axis] + positive) * self.cell_width
            moving_wall = axis == 0 and positive and self.piston_mass > 0
            crosses_first = edge < wall if positive else edge > wall
            if moving_wall or crosses_first:
                boundary = edge
                event = CELL
            else:
                boundary = wall
                event = WALL

            delay = (boundary - self.positions[i, axis]) / velocity
            if delay < soonest:
                soonest = delay
                kind = event
                face = 2 * axis + positive

        if math.isfinite(soonest):
            heapq.heappush(self.events, (
                self.time + max(0.0, soonest), kind, i, face, self.generation[i], -1
            ))
        return soonest

    def schedule_neighbors(self, i, until_boundary, initial):
        x, y, z = self.cells[i]
        grid_x = len(self.heads) // (self.grid_y * self.grid_z)
        px, py, pz = self.positions[i]
        vx, vy, vz = self.velocities[i]
        diameter = 2 * self.radius
        for cx in range(max(x - 1, 0), min(x + 2, grid_x)):
            for cy in range(max(y - 1, 0), min(y + 2, self.grid_y)):
                for cz in range(max(z - 1, 0), min(z + 2, self.grid_z)):
                    j = self.heads[self.flat_cell(cx, cy, cz)]
                    while j >= 0:
                        if j != i and (not initial or j > i):
                            elapsed = self.time - self.position_times[j]
                            qx, qy, qz = self.positions[j]
                            wx, wy, wz = self.velocities[j]
                            dx = px - qx - elapsed * wx
                            dy = py - qy - elapsed * wy
                            dz = pz - qz - elapsed * wz
                            if initial and dx * dx + dy * dy + dz * dz < diameter**2:
                                raise ValueError("Начальные положения шариков перекрываются")
                            delay = sphere_contact(dx, dy, dz, vx - wx, vy - wy, vz - wz, diameter)
                            if math.isfinite(delay) and (initial or delay <= max(0.0, until_boundary)):
                                heapq.heappush(self.events, (
                                    self.time + delay, PAIR, i, j,
                                    self.generation[i], self.generation[j]
                                ))
                        j = self.following[j]

    def acceleration(self):
        return -self.pressure * self.S / self.piston_mass

    def piston_state(self):
        if self.piston_mass == 0:
            return self.length, 0.0
        elapsed = self.time - self.piston_time
        acceleration = self.acceleration()
        length = self.length + elapsed * (self.piston_velocity + 0.5 * acceleration * elapsed)
        return length, self.piston_velocity + acceleration * elapsed

    def move_piston(self):
        length, velocity = self.piston_state()
        self.external_work += self.pressure * self.S * (self.length - length)
        self.length = length
        self.piston_velocity = velocity
        self.piston_time = self.time

    def check_piston_hit(self, i, length, velocity, acceleration):
        vx = self.velocities[i, 0]
        x = self.positions[i, 0] + (self.time - self.position_times[i]) * vx
        gap = max(0.0, length - self.radius - x)
        hit = self.time + piston_contact(gap, vx - velocity, acceleration)
        if hit < self.piston_hit_time:
            self.piston_hit_time = hit
            self.piston_particle = i

    def find_piston_hit(self):
        self.piston_hit_time = math.inf
        self.piston_particle = -1
        length, velocity = self.piston_state()
        acceleration = self.acceleration()
        plane_size = self.grid_y * self.grid_z
        last_plane = min(int(length / self.cell_width), len(self.heads) // plane_size - 1)
        for plane in range(last_plane, -1, -1):
            if math.isfinite(self.piston_hit_time):
                duration = self.piston_hit_time - self.time
                max_closure = duration * (self.max_x_speed - velocity - 0.5 * acceleration * duration)
                gap = length - self.radius - (plane + 1) * self.cell_width
                if gap > max_closure + 1e-12 * max(length, 1.0):
                    break
            for cell in range(plane * plane_size, (plane + 1) * plane_size):
                i = self.heads[cell]
                while i >= 0:
                    self.check_piston_hit(i, length, velocity, acceleration)
                    i = self.following[i]

    def update_piston_hit(self, i, j):
        if self.piston_mass == 0:
            return
        if i == self.piston_particle or j == self.piston_particle:
            self.find_piston_hit()
        else:
            length, velocity = self.piston_state()
            acceleration = self.acceleration()
            self.check_piston_hit(i, length, velocity, acceleration)
            if j >= 0:
                self.check_piston_hit(j, length, velocity, acceleration)

    def hit_piston(self):
        i = self.piston_particle
        self.move_piston()
        self.move(i)
        self.positions[i, 0] = self.length - self.radius
        vx, u, impulse = collide_piston(
            self.velocities[i, 0], self.piston_velocity, self.mass, self.piston_mass
        )
        self.velocities[i, 0] = vx
        self.max_x_speed = max(self.max_x_speed, abs(vx))
        self.piston_velocity = u
        self.impulses[1] += impulse
        self.generation[i] += 1
        self.schedule(i)
        self.find_piston_hit()

    def change_pressure(self, pressure):
        self.move_piston()
        self.pressure = pressure
        self.find_piston_hit()

    def advance(self, target):
        while True:
            next_event = self.events[0][0] if self.events else math.inf
            if self.piston_hit_time <= min(next_event, target):
                self.time = self.piston_hit_time
                self.hit_piston()
                continue
            if next_event > target:
                self.time = target
                break

            at, kind, i, argument, version_i, version_j = heapq.heappop(self.events)
            if version_i != self.generation[i]:
                continue
            if kind == PAIR and version_j != self.generation[argument]:
                continue

            self.time = at
            self.move(i)
            self.generation[i] += 1
            if kind == PAIR:
                j = argument
                self.move(j)
                self.generation[j] += 1
                collide_spheres(self.positions, self.velocities, i, j)
                self.max_x_speed = max(
                    self.max_x_speed, abs(self.velocities[i, 0]), abs(self.velocities[j, 0])
                )
                self.pair_count += 1
                self.schedule(j)
                self.update_piston_hit(i, j)
            else:
                axis, positive = divmod(argument, 2)
                if kind == CELL:
                    self.remove(i)
                    self.cells[i, axis] += 1 if positive else -1
                    self.insert(i)
                else:
                    self.velocities[i, axis] *= -1
                    self.impulses[argument] += 2 * self.mass * abs(self.velocities[i, axis])
                    if axis == 0:
                        self.update_piston_hit(i, -1)
            self.schedule(i)

    def current_positions(self):
        elapsed = self.time - self.position_times
        return self.positions + elapsed.reshape((-1, 1)) * self.velocities


class Simulation:
    def __init__(self, vessel, positions, velocities, *, piston_mass=0.0, pressure=0.0):
        positions = np.array(positions, dtype=float, order="C", copy=True)
        velocities = np.array(velocities, dtype=float, order="C", copy=True)
        if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) == 0:
            raise ValueError("Координаты должны иметь размер (N, 3), N > 0")
        if not np.isfinite(positions).all() or np.any(positions < vessel.radius) or np.any(
            positions > vessel.sides - vessel.radius
        ):
            raise ValueError("Начальные положения шариков должны быть внутри сосуда")
        if velocities.shape != positions.shape or not np.isfinite(velocities).all():
            raise ValueError("Для каждого шарика нужна конечная трёхмерная скорость")
        if not np.isfinite(piston_mass) or piston_mass < 0:
            raise ValueError("Масса поршня должна быть неотрицательной")
        if piston_mass > 0:
            self.validate_pressure(pressure)
        elif pressure != 0:
            raise ValueError("Внешнее давление задаётся только для сосуда с поршнем")
        self.vessel = vessel
        self._engine = _Engine(vessel.sides, vessel.radius, vessel.mass, positions, velocities,
                               float(piston_mass), float(pressure))

    @staticmethod
    def validate_pressure(pressure):
        if not np.isfinite(pressure) or pressure <= 0:
            raise ValueError("Внешнее давление должно быть положительным")

    def set_pressure(self, pressure):
        if self._engine.piston_mass == 0:
            raise ValueError("В этом сосуде поршень неподвижен")
        self.validate_pressure(pressure)
        self._engine.change_pressure(float(pressure))

    def advance(self, time):
        if not np.isfinite(time) or time < self.time:
            raise ValueError("Время должно быть конечным и не убывать")
        self._engine.advance(float(time))

    @property
    def time(self):
        return self._engine.time

    @property
    def positions(self):
        return self._engine.current_positions()

    @property
    def velocities(self):
        return self._engine.velocities.copy()

    @property
    def impulses(self):
        return self._engine.impulses.copy()

    @property
    def collisions(self):
        return self._engine.pair_count

    @property
    def piston(self):
        return self._engine.piston_state()

    @property
    def piston_energy(self):
        return 0.5 * self._engine.piston_mass * self.piston[1] ** 2

    @property
    def work(self):
        return self._engine.external_work + self._engine.pressure * self.vessel.S * (
            self._engine.length - self.piston[0]
        )
