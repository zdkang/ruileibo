from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from main import SensorArraySimulator, Vehicle, WavePropagationModel


def build_reference_vehicle(speed_mps, lane_y=0.0, spawn_time=1.0):
    """
    Build one reference truck and only change its speed.
    Edit axle loads / roughness here if you want to match a real vehicle.
    """
    return Vehicle(
        vid=0,
        name="reference_truck",
        lane_y=float(lane_y),
        spawn_time=float(spawn_time),
        speed=float(speed_mps),
        axle_offsets=np.array([0.0, -3.8, -5.2], dtype=float),
        axle_loads_n=np.array([4.2e4, 6.4e4, 6.4e4], dtype=float),
        rough_amps=np.array([0.48, 0.34, 0.25, 0.18, 0.12, 0.08], dtype=float),
        rough_wavelengths=np.array([1.5, 2.2, 3.4, 5.0, 7.5, 11.0], dtype=float),
        rough_phases=np.array([0.0, 0.9, 1.7, 2.6, 0.4, 1.2], dtype=float),
    )


def amplitude_spectrum(signal, fs):
    signal = np.asarray(signal, dtype=float)
    signal = signal - np.mean(signal)
    window = np.hanning(signal.size)
    spec = np.fft.rfft(signal * window)
    freqs = np.fft.rfftfreq(signal.size, d=1.0 / fs)
    amp = np.abs(spec)
    return freqs, amp


def dominant_frequency(signal, fs):
    freqs, amp = amplitude_spectrum(signal, fs)
    if amp.size <= 1:
        return 0.0
    idx = np.argmax(amp[1:]) + 1
    return freqs[idx]


def plot_speed_comparison(t, speeds_kmh, velocity_stack, fs, out_png):
    n_speed = len(speeds_kmh)
    fig, axes = plt.subplots(
        n_speed,
        2,
        figsize=(12, 2.6 * n_speed),
        squeeze=False,
    )

    for i, speed_kmh in enumerate(speeds_kmh):
        vel = velocity_stack[i]
        freqs, amp = amplitude_spectrum(vel, fs)

        axes[i, 0].plot(t, vel, lw=1.1)
        axes[i, 0].grid(True, alpha=0.25)
        axes[i, 0].set_ylabel(f"{speed_kmh:.0f} km/h")
        if i == 0:
            axes[i, 0].set_title("Velocity signal at one roadside sensor")

        axes[i, 1].plot(freqs, amp, lw=1.1)
        axes[i, 1].set_xlim(0.0, 40.0)
        axes[i, 1].grid(True, alpha=0.25)
        if i == 0:
            axes[i, 1].set_title("Amplitude spectrum")

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main():
    road_length = 80.0
    duration = 18.0
    fs = 400.0
    sensor_xy = np.array([[40.0, 8.0]], dtype=float)
    speeds_kmh = np.array([20.0, 40.0, 60.0, 80.0], dtype=float)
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

    for speed_mps in speeds_mps:
        vehicle = build_reference_vehicle(speed_mps=speed_mps)
        result = simulator.simulate(
            vehicles=[vehicle],
            snr_db=None,
            common_noise_ratio=0.0,
        )

        velocity = result["velocity_clean"][0]
        acceleration = result["acceleration_noisy"][0]

        velocity_stack.append(velocity)
        acceleration_stack.append(acceleration)
        dominant_freqs.append(dominant_frequency(velocity, fs))

    velocity_stack = np.asarray(velocity_stack)
    acceleration_stack = np.asarray(acceleration_stack)
    dominant_freqs = np.asarray(dominant_freqs)

    base_dir = Path(__file__).resolve().parent
    out_npz = base_dir / "vehicle_speed_sweep_signals.npz"
    out_png = base_dir / "vehicle_speed_sweep_signals.png"

    np.savez(
        out_npz,
        t=simulator.t,
        sensor_xy=sensor_xy,
        road_length=road_length,
        fs=fs,
        speeds_kmh=speeds_kmh,
        speeds_mps=speeds_mps,
        velocity=velocity_stack,
        acceleration=acceleration_stack,
        dominant_freqs_hz=dominant_freqs,
    )

    plot_speed_comparison(
        t=simulator.t,
        speeds_kmh=speeds_kmh,
        velocity_stack=velocity_stack,
        fs=fs,
        out_png=out_png,
    )

    print(f"Saved signal data to: {out_npz.name}")
    print(f"Saved comparison figure to: {out_png.name}")
    print("")
    print("Speed summary:")
    for speed_kmh, dom_f, velocity in zip(speeds_kmh, dominant_freqs, velocity_stack):
        peak = np.max(np.abs(velocity))
        print(
            f"  {speed_kmh:>5.1f} km/h  "
            f"peak|v|={peak:.3e}  "
            f"dominant f={dom_f:.2f} Hz"
        )


if __name__ == "__main__":
    main()
