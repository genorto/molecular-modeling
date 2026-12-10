import numpy as np


GAMMA = 5 / 3


def kinetic_energy(velocities, mass):
    return 0.5 * mass * np.sum(velocities**2)


def temperature(velocities, mass):
    return 2 * kinetic_energy(velocities, mass) / (3 * len(velocities))


def wall_pressure(impulses, sides, duration):
    length, width, height = sides
    wall_areas = np.repeat([width * height, length * height, length * width], 2)
    return np.sum(impulses) / (duration * wall_areas.sum())


def sudden_equilibrium(count, volume, temp, pressure):
    final_volume = (1.5 * count * temp + pressure * volume) / (2.5 * pressure)
    return final_volume, pressure * final_volume / count


def layer_velocities(x, vx, edges):
    counts, _ = np.histogram(x, bins=edges)
    sums, _ = np.histogram(x, bins=edges, weights=vx)
    return np.divide(sums, counts, out=np.full(len(counts), np.nan), where=counts > 0)


def sound_arrivals(time, distances, signals, limit, fraction=0.5):
    window = max(1, round(0.16 / (time[1] - time[0])))
    kernel = np.ones(window) / window
    smoothed = np.stack([np.convolve(series, kernel, mode="same") for series in signals.T], axis=1)
    baseline = smoothed[(time >= -0.5) & (time <= -0.2)].mean(axis=0)
    compression = baseline - smoothed
    arrivals = []
    for series in compression.T:
        first_pass = np.flatnonzero((time >= 0) & (time <= limit))
        peak = first_pass[np.argmax(series[first_pass])]
        threshold = fraction * series[peak]
        crossings = first_pass[(first_pass <= peak) & (series[first_pass] >= threshold)]
        if threshold <= 0 or len(crossings) == 0:
            raise ValueError("На первом проходе не найден фронт сжатия")
        index = crossings[0]
        if index == first_pass[0]:
            raise ValueError("Начало волны не отделилось от фона")
        arrivals.append(np.interp(threshold, series[index - 1:index + 1], time[index - 1:index + 1]))

    slope, intercept = np.polyfit(distances, arrivals, 1)
    if slope <= 0:
        raise ValueError("Фронт должен приходить сначала в ближние слои")
    return 1 / slope, np.array(arrivals), intercept, smoothed
