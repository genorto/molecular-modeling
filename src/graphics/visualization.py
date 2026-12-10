import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def animate_gas(vessel, frames):
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    length = max(length for _, length in frames)
    axis.set(xlim=(0, length * 1.02), ylim=(0, vessel.width), xlabel="x", ylabel="y",
             title="Движение молекул, проекция на плоскость xy", aspect="equal")
    first = frames[0][0]
    stride = max(1, len(first) // 650)
    particles = axis.scatter(first[::stride, 0], first[::stride, 1], s=3)
    piston = axis.axvline(frames[0][1], color="tab:red", lw=2)

    def update(index):
        position, length = frames[index]
        particles.set_offsets(position[::stride, :2])
        piston.set_xdata([length, length])
        return particles, piston

    return FuncAnimation(fig, update, frames=len(frames), interval=45, blit=True, repeat=False)
