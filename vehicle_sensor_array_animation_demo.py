from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from main import SensorArraySimulator, WavePropagationModel
from vehicle_speed_sweep_demo import build_reference_vehicle


def make_uniform_array(n_sensors, spacing_m, x_center=40.0, y=8.0):
    aperture = (n_sensors - 1) * spacing_m
    x_start = x_center - 0.5 * aperture
    xs = x_start + spacing_m * np.arange(n_sensors, dtype=float)
    ys = np.full(n_sensors, y, dtype=float)
    return np.column_stack([xs, ys])


def simulate_vehicle_array_scene(
    speed_kmh=60.0,
    road_length=80.0,
    duration=10.0,
    fs=200.0,
    n_sensors=24,
    sensor_spacing_m=0.5,
    sensor_x_center=40.0,
):
    lane_positions = np.array([-3.5, 0.0, 3.5], dtype=float)
    sensors_xy = make_uniform_array(
        n_sensors=n_sensors,
        spacing_m=sensor_spacing_m,
        x_center=sensor_x_center,
        y=8.0,
    )
    vehicle = build_reference_vehicle(
        speed_mps=speed_kmh / 3.6,
        lane_y=0.0,
        spawn_time=1.0,
    )

    prop_model = WavePropagationModel(
        c_r=160.0,
        attenuation=0.018,
        spread_exponent=0.55,
        z0=0.35,
        gain=7e-6,
        reference_force=1e5,
        edge_smooth=1.2,
    )

    simulator = SensorArraySimulator(
        sensors_xy=sensors_xy,
        fs=fs,
        duration=duration,
        road_length=road_length,
        propagation_model=prop_model,
        rng=np.random.default_rng(20260413),
    )

    result = simulator.simulate(
        vehicles=[vehicle],
        snr_db=None,
        common_noise_ratio=0.0,
    )

    return {
        "t": result["t"],
        "lane_positions": lane_positions,
        "sensors_xy": sensors_xy,
        "road_length": road_length,
        "fs": fs,
        "velocity": result["velocity_clean"],
        "acceleration": result["acceleration_noisy"],
        "displacement": result["displacement_noisy"],
        "speed_kmh": float(speed_kmh),
        "speed_mps": float(vehicle.speed),
        "spawn_time": float(vehicle.spawn_time),
        "vehicle_lane_y": float(vehicle.lane_y),
        "vehicle_name": vehicle.name,
        "axle_offsets": vehicle.axle_offsets.copy(),
        "axle_loads_n": vehicle.axle_loads_n.copy(),
        "sensor_spacing_m": float(sensor_spacing_m),
        "selected_sensor_idx": int(n_sensors // 2),
    }


def current_axle_positions(speed_mps, spawn_time, axle_offsets, current_t):
    return speed_mps * (current_t - spawn_time) + axle_offsets


def save_vehicle_sensor_animation(dataset, out_gif, fps=16, n_frames=180):
    t = dataset["t"]
    lane_positions = dataset["lane_positions"]
    sensors_xy = dataset["sensors_xy"]
    road_length = float(dataset["road_length"])
    velocity = dataset["velocity"]
    speed_kmh = float(dataset["speed_kmh"])
    speed_mps = float(dataset["speed_mps"])
    spawn_time = float(dataset["spawn_time"])
    vehicle_lane_y = float(dataset["vehicle_lane_y"])
    axle_offsets = dataset["axle_offsets"]
    sensor_spacing_m = float(dataset["sensor_spacing_m"])

    n_sensors = sensors_xy.shape[0]
    selected_sensor_idx = int(dataset["selected_sensor_idx"])
    selected_signal = velocity[selected_sensor_idx]
    frame_indices = np.linspace(0, len(t) - 1, n_frames, dtype=int)

    amp_lim = 1.08 * np.max(np.abs(velocity))
    norm = Normalize(vmin=-amp_lim, vmax=amp_lim)
    cmap = plt.get_cmap("coolwarm")

    fig = plt.figure(figsize=(12, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.0], hspace=0.32, wspace=0.24)

    ax_scene = fig.add_subplot(gs[0, :])
    ax_signal = fig.add_subplot(gs[1, 0])
    ax_array = fig.add_subplot(gs[1, 1])

    road_patch = Rectangle(
        (0.0, -5.0),
        road_length,
        10.0,
        facecolor="#d9d9d9",
        edgecolor="#9a9a9a",
        linewidth=1.2,
        zorder=0,
    )
    ax_scene.add_patch(road_patch)
    ax_scene.plot([0.0, road_length], [5.0, 5.0], color="white", lw=1.0)
    ax_scene.plot([0.0, road_length], [-5.0, -5.0], color="white", lw=1.0)
    for lane_y in lane_positions:
        ax_scene.plot([0.0, road_length], [lane_y, lane_y], "--", color="white", lw=1.2, alpha=0.9)

    scene_values = velocity[:, 0]
    sensor_scatter = ax_scene.scatter(
        sensors_xy[:, 0],
        sensors_xy[:, 1],
        c=scene_values,
        cmap=cmap,
        norm=norm,
        marker="^",
        s=180,
        edgecolors="black",
        linewidths=0.8,
        zorder=3,
    )
    ax_scene.scatter(
        [sensors_xy[selected_sensor_idx, 0]],
        [sensors_xy[selected_sensor_idx, 1]],
        marker="^",
        s=260,
        facecolors="none",
        edgecolors="#ffb703",
        linewidths=2.0,
        zorder=4,
    )

    vehicle_body = Rectangle(
        (-6.5, vehicle_lane_y - 1.0),
        7.2,
        2.0,
        facecolor="#264653",
        edgecolor="black",
        linewidth=1.2,
        zorder=5,
    )
    ax_scene.add_patch(vehicle_body)
    axle_scatter = ax_scene.scatter(
        [],
        [],
        s=48,
        c="#ffb703",
        edgecolors="black",
        linewidths=0.8,
        zorder=6,
    )

    info_text = ax_scene.text(
        0.015,
        0.96,
        "",
        transform=ax_scene.transAxes,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.92, edgecolor="0.7"),
    )

    ax_scene.set_xlim(-10.0, road_length + 10.0)
    ax_scene.set_ylim(-7.5, 11.0)
    ax_scene.set_aspect("equal", adjustable="box")
    ax_scene.set_xlabel("Road x (m)")
    ax_scene.set_ylabel("Roadside y (m)")
    ax_scene.set_title("Vehicle passing a roadside sensor array")
    ax_scene.grid(True, alpha=0.16)

    ax_signal.plot(t, selected_signal, color="0.85", lw=1.0)
    signal_line, = ax_signal.plot([], [], color="#0b6e4f", lw=1.8)
    signal_cursor, = ax_signal.plot([], [], "o", ms=6, color="#d90429")
    time_marker_signal = ax_signal.axvline(t[0], color="black", lw=1.2, alpha=0.85)
    ax_signal.set_xlim(t[0], t[-1])
    ax_signal.set_ylim(-amp_lim, amp_lim)
    ax_signal.set_xlabel("Time (s)")
    ax_signal.set_ylabel("Velocity")
    ax_signal.set_title(f"Selected sensor waveform (channel {selected_sensor_idx})")
    ax_signal.grid(True, alpha=0.25)

    array_image = ax_array.imshow(
        velocity,
        aspect="auto",
        origin="lower",
        extent=[t[0], t[-1], 0, n_sensors - 1],
        cmap="RdBu_r",
        vmin=-amp_lim,
        vmax=amp_lim,
    )
    time_marker_array = ax_array.axvline(t[0], color="black", lw=1.4, alpha=0.9)
    ax_array.axhline(selected_sensor_idx, color="#ffb703", lw=1.0, alpha=0.9)
    ax_array.set_xlabel("Time (s)")
    ax_array.set_ylabel("Sensor channel")
    ax_array.set_title("Array vibration record")
    fig.colorbar(array_image, ax=ax_array, fraction=0.046, pad=0.04, label="Velocity")

    def update(frame_number):
        sample_idx = frame_indices[frame_number]
        current_t = t[sample_idx]
        current_values = velocity[:, sample_idx]
        current_signal = selected_signal[: sample_idx + 1]
        current_axles = current_axle_positions(
            speed_mps=speed_mps,
            spawn_time=spawn_time,
            axle_offsets=axle_offsets,
            current_t=current_t,
        )

        sizes = 150.0 + 220.0 * np.abs(current_values) / max(amp_lim, 1e-12)
        sensor_scatter.set_array(current_values)
        sensor_scatter.set_sizes(sizes)

        body_left = np.min(current_axles) - 1.0
        vehicle_body.set_x(body_left)
        axle_xy = np.column_stack([current_axles, np.full_like(current_axles, vehicle_lane_y)])
        axle_scatter.set_offsets(axle_xy)

        signal_line.set_data(t[: sample_idx + 1], current_signal)
        signal_cursor.set_data([current_t], [selected_signal[sample_idx]])
        time_marker_signal.set_xdata([current_t, current_t])
        time_marker_array.set_xdata([current_t, current_t])

        info_text.set_text(
            f"vehicle speed = {speed_kmh:.1f} km/h\n"
            f"time = {current_t:.2f} s\n"
            f"channels = {n_sensors}, dx = {sensor_spacing_m:.2f} m\n"
            f"selected sensor = {selected_sensor_idx}\n"
            f"current |v| max = {np.max(np.abs(current_values)):.3e}"
        )

        return (
            sensor_scatter,
            vehicle_body,
            axle_scatter,
            signal_line,
            signal_cursor,
            time_marker_signal,
            time_marker_array,
            info_text,
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        interval=1000.0 / fps,
        blit=False,
        repeat=True,
    )
    animation.save(out_gif, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    dataset = simulate_vehicle_array_scene(
        speed_kmh=60.0,
        road_length=80.0,
        duration=10.0,
        fs=200.0,
        n_sensors=24,
        sensor_spacing_m=0.5,
        sensor_x_center=40.0,
    )

    base_dir = Path(__file__).resolve().parent
    out_npz = base_dir / "vehicle_sensor_array_animation_24ch_0p5m_60kmh.npz"
    out_gif = base_dir / "vehicle_sensor_array_animation_24ch_0p5m_60kmh.gif"

    np.savez(out_npz, **dataset)
    save_vehicle_sensor_animation(
        dataset=dataset,
        out_gif=out_gif,
        fps=16,
        n_frames=180,
    )

    print(f"Saved animation data to: {out_npz.name}")
    print(f"Saved animation GIF to: {out_gif.name}")
    print("")
    print("Scene summary:")
    print(f"  speed = {dataset['speed_kmh']:.1f} km/h")
    print(f"  sensors = {dataset['sensors_xy'].shape[0]}")
    print(f"  spacing = {dataset['sensor_spacing_m']:.2f} m")
    print(f"  duration = {dataset['t'][-1]:.2f} s")
    print(f"  peak |v| = {np.max(np.abs(dataset['velocity'])):.3e}")


if __name__ == "__main__":
    main()
