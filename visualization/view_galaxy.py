
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider

# Locate the simulation data
ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = ROOT / "results" / "galaxy_frames.csv"

print("GPU Galaxy Collision Viewer")
print("---------------------------")
print("Loading simulation data...")

data = pd.read_csv(
    CSV_FILE,
    dtype={
        "step": np.int32,
        "id": np.int32,
        "galaxy": np.int8,
        "x": np.float32,
        "y": np.float32,
        "z": np.float32
    }
)

steps = np.sort(data["step"].unique())

frames = []

for step, group in data.groupby("step", sort=True):
    group = group.sort_values("id")

    xyz = group[["x", "y", "z"]].to_numpy()
    galaxy = group["galaxy"].to_numpy()

    frames.append((
        xyz[galaxy == 0],
        xyz[galaxy == 1]
    ))

del data

N = len(frames[0][0]) + len(frames[0][1])

print(f"Particles: {N:,}")
print(f"Frames: {len(frames)}")
print(f"Final timestep: {steps[-1]}")
print("Data loaded successfully!")

plt.style.use("dark_background")

fig = plt.figure(figsize=(13, 8))
fig.patch.set_facecolor("#030610")

ax = fig.add_subplot(111, projection="3d")
ax.set_facecolor("#030610")

fig.subplots_adjust(
    left=0.02,
    right=0.98,
    bottom=0.17,
    top=0.90
)

fig.suptitle(
    "GPU GALAXY COLLISION SIMULATOR",
    fontsize=20,
    fontweight="bold",
    color="white"
)

a, b = frames[0]

stars_a = ax.scatter(
    a[:, 0], a[:, 1], a[:, 2],
    s=1.2,
    c="#69aaff",
    alpha=0.8,
    depthshade=False,
    linewidths=0
)

stars_b = ax.scatter(
    b[:, 0], b[:, 1], b[:, 2],
    s=1.2,
    c="#ffb060",
    alpha=0.8,
    depthshade=False,
    linewidths=0
)

core_a = ax.scatter(
    [a[0, 0]], [a[0, 1]], [a[0, 2]],
    s=65,
    c="#dbeaff",
    depthshade=False
)

core_b = ax.scatter(
    [b[0, 0]], [b[0, 1]], [b[0, 2]],
    s=65,
    c="#ffe1bb",
    depthshade=False
)

ax.set_xlim(-3, 3)
ax.set_ylim(-3, 3)
ax.set_zlim(-3, 3)

ax.set_box_aspect((1, 1, 1))
ax.set_axis_off()
ax.view_init(elev=35, azim=45)

info = fig.text(
    0.025, 0.92, "",
    fontsize=10,
    color="#cbd5e1"
)

fig.text(
    0.72, 0.92,
    "Physics: NVIDIA RTX 5050 / CUDA",
    fontsize=10,
    color="#a0e080"
)

fig.text(
    0.025, 0.025,
    "Blue: Galaxy A    Orange: Galaxy B"
    "    |    Drag mouse to rotate",
    fontsize=10,
    color="#cbd5e1"
)

state = {
    "frame": 0,
    "playing": True,
    "updating_slider": False
}

slider_ax = fig.add_axes(
    [0.15, 0.10, 0.70, 0.025]
)

timeline = Slider(
    slider_ax,
    "Frame",
    0,
    len(frames) - 1,
    valinit=0,
    valstep=1,
    color="#528cff"
)

zoom_ax = fig.add_axes(
    [0.15, 0.065, 0.70, 0.025]
)

zoom = Slider(
    zoom_ax,
    "View range",
    1.0,
    12.0,
    valinit=3.0,
    color="#528cff"
)

def draw_frame(index):
    a, b = frames[index]

    stars_a._offsets3d = (
        a[:, 0], a[:, 1], a[:, 2]
    )

    stars_b._offsets3d = (
        b[:, 0], b[:, 1], b[:, 2]
    )

    core_a._offsets3d = (
        [a[0, 0]], [a[0, 1]], [a[0, 2]]
    )

    core_b._offsets3d = (
        [b[0, 0]], [b[0, 1]], [b[0, 2]]
    )

    separation = np.linalg.norm(a[0] - b[0])

    info.set_text(
        f"Stars: {N:,}   |   "
        f"Step: {steps[index]:,}   |   "
        f"Time: {steps[index] * 0.001:.3f}   |   "
        f"Core separation: {separation:.3f}"
    )

def update(frame):
    if state["playing"]:
        state["frame"] = (
            state["frame"] + 1
        ) % len(frames)

        draw_frame(state["frame"])

        state["updating_slider"] = True
        timeline.set_val(state["frame"])
        state["updating_slider"] = False

def seek(value):
    if state["updating_slider"]:
        return

    state["frame"] = int(value)
    draw_frame(state["frame"])
    fig.canvas.draw_idle()

def change_zoom(value):
    ax.set_xlim(-value, value)
    ax.set_ylim(-value, value)
    ax.set_zlim(-value, value)
    fig.canvas.draw_idle()

def toggle_play(event):
    state["playing"] = not state["playing"]

    play_button.label.set_text(
        "Pause" if state["playing"] else "Play"
    )

    fig.canvas.draw_idle()

def reset(event):
    state["frame"] = 0
    timeline.set_val(0)
    draw_frame(0)
    fig.canvas.draw_idle()

timeline.on_changed(seek)
zoom.on_changed(change_zoom)

play_ax = fig.add_axes([0.025, 0.13, 0.09, 0.04])
reset_ax = fig.add_axes([0.885, 0.13, 0.09, 0.04])

play_button = Button(
    play_ax, "Pause",
    color="#17243d",
    hovercolor="#29436b"
)

reset_button = Button(
    reset_ax, "Reset",
    color="#17243d",
    hovercolor="#29436b"
)

play_button.on_clicked(toggle_play)
reset_button.on_clicked(reset)

draw_frame(0)

animation = FuncAnimation(
    fig,
    update,
    interval=50,
    blit=False,
    cache_frame_data=False
)

print("Opening interactive galaxy viewer...")

plt.show()
