import matplotlib.pyplot as plt
import numpy as np


def plot_stationary(results):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    run = results[0]
    for axis, spread in zip("xyz", run["spreads"].T, strict=True):
        left.plot(run["time"], spread, label=axis)
    left.set(title="Выравнивание разбросов скорости", xlabel="Время", ylabel="Разброс скорости")
    left.legend()

    for run in results:
        right.plot(run["pressure_time"], run["ratio"], label=f'r = {run["vessel"].radius:g}')
    right.axhline(1, color="0.35", ls="--", label="Идеальный газ")
    right.set(title="Уравнение состояния", xlabel="Время", ylabel=r"$PV/(NT)$")
    right.legend()
    return fig


def plot_quasistatic(results):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    volumes = np.linspace(min(min(run["volume_ratio"]) for run in results), 1)
    left.plot(volumes, volumes ** (-2 / 3), "--", color="0.35", label="Адиабата Пуассона")
    for run in results:
        label = f'Ступеней: {run["steps"]}'
        left.plot(run["volume_ratio"], run["temperature_ratio"], ".-", label=label)
        right.plot(run["pressure_ratio"], run["invariant"], ".-", label=label)
    left.set(xlabel=r"$V/V_0$", ylabel=r"$T/T_0$")
    right.axhline(1, color="0.35", ls="--")
    right.set(xlabel=r"$P/P_0$", ylabel=r"$(T/T_0)(V/V_0)^{2/3}$")
    left.legend()
    right.legend()
    return fig


def plot_sudden(run, sound):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    time = run["time"]
    for axis, name, label in zip(axes[:, 0], ("volume", "temperature"), ("Объём", "Температура"),
                                 strict=True):
        axis.plot(time, run[name], label="Модель")
        axis.axhline(run[f"ideal_{name}"], color="0.35", ls="--", label="Конечное по теории")
        axis.axvspan(run["averaging_start"], time[-1], color="0.85", alpha=0.35)
        axis.set(xlabel="Время после скачка", ylabel=label)
        axis.legend()

    profiles, front = axes[:, 1]
    arrival_time = sound["arrivals"]
    distances = sound["distances"]
    for distance, series, arrival in zip(distances, sound["profiles"].T, arrival_time, strict=True):
        line, = profiles.plot(sound["time"], series, label=f"{distance:.2f}")
        profiles.plot(arrival, np.interp(arrival, sound["time"], series), "o", color=line.get_color())
    profiles.set(xlim=(-0.2, 2.2), xlabel="Время после скачка", ylabel="Средняя скорость слоя")
    profiles.legend(title="Расстояние от поршня", fontsize=8)

    front.plot(distances, arrival_time, "o", label="Измерение")
    front.plot(distances, sound["intercept"] + distances / sound["speed"], label="Линейная оценка")
    front.set(xlabel="Расстояние от поршня", ylabel="Время прихода волны")
    front.legend()
    return fig
