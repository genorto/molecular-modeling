from pathlib import Path

import numpy as np

from src.physics.analysis import sound_arrivals
from src.physics.scenarios import quasistatic, stationary, sudden


def fixed_experiment(seed, animate):
    results = [stationary(0.007, seed, animate), stationary(0.010, seed)]
    for run in results:
        spreads = run["spreads"][-30:].mean(axis=0)
        print(f'r = {run["vessel"].radius:g}   PV/(NT) = {run["late_ratio"]:.5f}'
              f'   ΔE/E = {run["energy_error"]:.2e}   σ = {spreads.round(4)}'
              f'   столкновений = {run["collisions"]}')
    return results


def slow_experiment(seed, animate):
    results = [quasistatic(6, seed, animate), quasistatic(18, seed)]
    for run in results:
        invariant = run["invariant"]
        print(f'Ступеней {run["steps"]}   V_f/V_0 = {run["volume_ratio"][-1]:.5f}'
              f'   T_f/T_0 = {run["temperature_ratio"][-1]:.5f}'
              f'   отклонение инварианта в конце = {100 * (invariant[-1] - 1):+.2f}%'
              f'   максимальный модуль = {100 * np.max(np.abs(invariant - 1)):.2f}%')
    return results


def sudden_experiment(seed, animate):
    first = sudden(seed, animate)
    ensemble = [first] + [sudden(seed + index, follow_relaxation=False) for index in range(1, 6)]
    time = first["sound_time"]
    signals = np.mean([run["sound_signals"] for run in ensemble], axis=0)
    distances = np.mean([run["sound_distances"] for run in ensemble], axis=0)
    speed, arrivals, intercept, profiles = sound_arrivals(time, distances, signals, limit=2.0)
    ideal_speed = np.mean([run["ideal_speed"] for run in ensemble])
    print(f'Скорость волны   модель = {speed:.4f}   теория = {ideal_speed:.4f}'
          f'   расхождение = {100 * (speed / ideal_speed - 1):+.2f}%')
    for threshold in (0.4, 0.6):
        estimate, *_ = sound_arrivals(time, distances, signals, limit=2.0, fraction=threshold)
        print(f'Скорость при пороге {threshold:.0%}   {estimate:.4f}')
    print(f'Расстояния {distances.round(3)}   время прихода {arrivals.round(3)}')
    for field, label in (("volume", "Объём"), ("temperature", "Температура")):
        measured = first[f"eq_{field}"]
        expected = first[f"ideal_{field}"]
        spread = first[f"eq_{field}_std"]
        print(f'{label}   модель = {measured:.5f}   теория = {expected:.5f}'
              f'   расхождение = {100 * (measured / expected - 1):+.2f}%'
              f'   разброс в конце = {spread:.5f}')
    print(f'Максимальная ошибка баланса энергии {first["energy_error"]:.2e}')
    return first, {
        "time": time, "distances": distances, "speed": speed, "arrivals": arrivals,
        "intercept": intercept, "profiles": profiles,
    }


def save_plot(fig, output):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=145)
