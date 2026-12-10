import math

from numba import njit


@njit(cache=True)
def sphere_contact(dx, dy, dz, vx, vy, vz, diameter):
    projection = dx * vx + dy * vy + dz * vz
    if projection >= 0:
        return math.inf

    distance_squared = dx * dx + dy * dy + dz * dz
    speed_squared = vx * vx + vy * vy + vz * vz
    gap = max(0.0, distance_squared - diameter * diameter)
    discriminant = projection * projection - speed_squared * gap
    if discriminant <= 0:
        return math.inf

    return gap / (-projection + math.sqrt(discriminant))


@njit(cache=True)
def piston_contact(gap, approach_speed, acceleration):
    if acceleration == 0:
        if approach_speed > 0:
            return gap / approach_speed
        return math.inf

    speed_at_contact = math.sqrt(approach_speed**2 - 2 * acceleration * gap)
    if approach_speed > 0:
        return 2 * gap / (approach_speed + speed_at_contact)
    return (approach_speed - speed_at_contact) / acceleration


@njit(cache=True)
def collide_spheres(positions, velocities, i, j):
    normal = positions[i] - positions[j]
    normal /= math.sqrt((normal * normal).sum())
    change = ((velocities[i] - velocities[j]) * normal).sum()
    velocities[i] -= change * normal
    velocities[j] += change * normal


@njit(cache=True)
def collide_piston(v, u, mass, piston_mass):
    impulse = 2 * (v - u) / (1 / mass + 1 / piston_mass)
    return v - impulse / mass, u + impulse / piston_mass, impulse
