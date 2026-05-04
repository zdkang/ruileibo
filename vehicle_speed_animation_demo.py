from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from main import SensorArraySimulator, WavePropagationModel
from vehicle_speed_sweep_demo import amplitude_spectrum, build_reference_vehicle, dominant_frequency


def simulate_speed_series(
    speed_min_kmh=20.0,
    speed_max_kmh=80.0,
    n_frames=49,
    road_length=80.0,
    duration=18.0,
    fs=400.0,
):
    sensor_xy = np.array([[40.0, 8.0]], dtype=float)
    speeds_kmh = np.linspace(speed_min_kmh, speed_max_kmh, n_frames, dtype=float)
    speeds_mps = speeds_kmh / 3.6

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
        sensors_xy=sensor_xy,
        fs=fs,
        duration=duration,
        road_length=road_length,
        propagation_model=prop_model,
        rng=np.random.default_rng(20260413),
    )

    velocity_stack = []
    acceleration_stack = []
    dominant_freqs = []
    peak_velocity = []
    spectra = []
    spectrum_freqs = None

    for speed_mps in speeds_mps:
        vehicle = build_reference_vehicle(speed_mps=speed_mps)
        result = simulator.simulate(
            vehicles=[vehicle],
            snr_db=None,
            common_noise_ratio=0.0,
        )

        velocity = result["velocity_clean"][0]
        acceleration = result["acceleration_noisy"][0]
        freqs, amp = amplitude_spectrum(velocity, fs)

        velocity_stack.append(velocity)
        acceleration_stack.append(acceleration)
        dominant_freqs.append(dominant_frequency(velocity, fs))
        peak_velocity.append(np.max(np.abs(velocity)))
        spectra.append(amp)
        spectrum_freqs = freqs

    return {
        "t": simulator.t,
        "sensor_xy": sensor_xy,
        "road_length": road_length,
        "duration": duration,
        "fs": fs,
        "speeds_kmh": speeds_kmh,
        "speeds_mps": speeds_mps,
        "velocity": np.asarray(velocity_stack),
        "acceleration": np.asarray(acceleration_stack),
        "dominant_freqs_hz": np.asarray(dominant_freqs),
        "peak_velocity": np.asarray(peak_velocity),
        "spectrum_freqs_hz": np.asarray(spectrum_freqs),
        "spectra": np.asarray(spectra),
    }


def save_animation(dataset, out_gif, fps=10, freq_max_hz=40.0):
    t = dataset["t"]
    speeds_kmh = dataset["speeds_kmh"]
    velocity = dataset["velocity"]
    dominant_freqs = dataset["dominant_freqs_hz"]
    peak_velocity = dataset["peak_velocity"]
    freqs = dataset["spectrum_freqs_hz"]
    spectra = dataset["spectra"]

    freq_mask = freqs <= freq_max_hz
    freqs_plot = freqs[freq_mask]
    spectra_plot = spectra[:, freq_mask]

    vel_lim = 1.08 * np.max(np.abs(velocity))
    amp_lim = 1.08 * np.max(spectra_plot)
    dom_min = 0.0
    dom_max = 1.08 * np.max(dominant_freqs)

    fig = plt.figure(figsize=(12, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.0, 1.2], hspace=0.32, wspace=0.26)

    ax_signal = fig.add_subplot(gs[0, :])
    ax_spectrum = fig.add_subplot(gs[1, 0])
    ax_trend = fig.add_subplot(gs[1, 1])

    signal_line, = ax_signal.plot([], [], lw=1.4, color="#0b6e4f")
    ax_signal.set_xlim(t[0], t[-1])
    ax_signal.set_ylim(-vel_lim, vel_lim)
    ax_signal.set_xlabel("Time (s)")
    ax_signal.set_ylabel("Velocity")
    ax_signal.set_title("Roadside vibration signal as vehicle speed changes continuously")
    ax_signal.grid(True, alpha=0.25)

    info_text = ax_signal.text(
        0.015,
        0.96,
        "",
        transform=ax_signal.transAxes,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.92, edgecolor="0.7"),
    )

    spectrum_line, = ax_spectrum.plot([], [], lw=1.4, color="#cc5803")
    ax_spectrum.set_xlim(0.0, freq_max_hz)
    ax_spectrum.set_ylim(0.0, amp_lim)
    ax_spectrum.set_xlabel("Frequency (Hz)")
    ax_spectrum.set_ylabel("Amplitude")
    ax_spectrum.set_title("Amplitude spectrum")
    ax_spectrum.grid(True, alpha=0.25)

    ax_trend.plot(speeds_kmh, dominant_freqs, lw=1.2, color="0.75")
    trend_history, = ax_trend.plot([], [], lw=2.0, color="#3a86ff")
    current_point, = ax_trend.plot([], [], "o", ms=7, color="#d90429")
    ax_trend.set_xlim(speeds_kmh[0], speeds_kmh[-1])
    ax_trend.set_ylim(dom_min, dom_max)
    ax_trend.set_xlabel("Vehicle speed (km/h)")
    ax_trend.set_ylabel("Dominant frequency (Hz)")
    ax_trend.set_title("Dominant frequency track")
    ax_trend.grid(True, alpha=0.25)

    def update(frame_idx):
        current_speed = speeds_kmh[frame_idx]
        current_velocity = velocity[frame_idx]
        current_spectrum = spectra_plot[frame_idx]
        current_dom_freq = dominant_freqs[frame_idx]
        current_peak = peak_velocity[frame_idx]

        signal_line.set_data(t, current_velocity)
        spectrum_line.set_data(freqs_plot, current_spectrum)
        trend_history.set_data(speeds_kmh[: frame_idx + 1], dominant_freqs[: frame_idx + 1])
        current_point.set_data([current_speed], [current_dom_freq])

        info_text.set_text(
            f"speed = {current_speed:5.1f} km/h\n"
            f"peak |v| = {current_peak:.3e}\n"
            f"dominant f = {current_dom_freq:.2f} Hz"
        )

        return signal_line, spectrum_line, trend_history, current_point, info_text

    animation = FuncAnimation(
        fig,
        update,
        frames=len(speeds_kmh),
        interval=1000.0 / fps,
        blit=False,
        repeat=True,
    )
    animation.save(out_gif, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    dataset = simulate_speed_series(
        speed_min_kmh=20.0,
        speed_max_kmh=80.0,
        n_frames=49,
        road_length=80.0,
        duration=18.0,
        fs=400.0,
    )

    base_dir = Path(__file__).resolve().parent
    out_npz = base_dir / "vehicle_speed_animation_data.npz"
    out_gif = base_dir / "vehicle_speed_animation.gif"

    np.savez(out_npz, **dataset)
    save_animation(dataset=dataset, out_gif=out_gif, fps=10, freq_max_hz=40.0)

    print(f"Saved animation data to: {out_npz.name}")
    print(f"Saved animation GIF to: {out_gif.name}")
    print("")
    print("Animation summary:")
    print(
        f"  speed range = {dataset['speeds_kmh'][0]:.1f} to "
        f"{dataset['speeds_kmh'][-1]:.1f} km/h"
    )
    print(
        f"  dominant frequency range = {dataset['dominant_freqs_hz'].min():.2f} to "
        f"{dataset['dominant_freqs_hz'].max():.2f} Hz"
    )
    print(
        f"  max peak |v| = {dataset['peak_velocity'].max():.3e}"
    )


if __name__ == "__main__":
    main()
