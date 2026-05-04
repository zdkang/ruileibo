from pathlib import Path
from datetime import datetime
import shutil

import matplotlib.pyplot as plt
import numpy as np

from traffic_layered_inversion_demo import (
    DispersionExtractor,
    LayeredGroundModel,
    SurfaceWaveArraySimulator,
    TrafficSourceSimulator,
)


def make_uniform_array(n_sensors=24, spacing_m=0.5, x_center=40.0, y=8.0):
    aperture = (n_sensors - 1) * spacing_m
    x0 = x_center - 0.5 * aperture
    xs = x0 + spacing_m * np.arange(n_sensors, dtype=float)
    ys = np.full(n_sensors, y, dtype=float)
    return np.column_stack([xs, ys])


def create_run_output_dir(base_dir, run_prefix="traffic_five_layer_run"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    runs_dir = base_dir / "traffic_five_layer_runs"
    run_dir = runs_dir / f"{run_prefix}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def copy_code_bundle(run_dir, script_paths):
    code_dir = run_dir / "code"
    code_dir.mkdir(exist_ok=True)

    copied_files = []
    seen = set()
    for script_path in script_paths:
        src = Path(script_path).resolve()
        if src.name in seen:
            continue
        shutil.copy2(src, code_dir / src.name)
        copied_files.append(code_dir / src.name)
        seen.add(src.name)

    return code_dir, copied_files


def write_run_readme(run_dir, dataset, output_files):
    thicknesses = np.asarray(dataset["ground_model"].thicknesses, dtype=float)
    vs = np.asarray(dataset["ground_model"].vs, dtype=float)
    sensors_xy = dataset["sensors_xy"]
    dx = sensors_xy[1, 0] - sensors_xy[0, 0]
    lines = [
        "这个文件夹是一次独立的五层地质结构交通被动源正演结果。",
        "",
        "文件说明：",
        f"- {output_files['dataset'].name}: 保存本次模拟的连续记录、虚拟炮集、频散提取结果和模型参数。",
        f"- {output_files['wiggle'].name}: 连续被动阵列记录的波形道迹图（不是主动源炮集）。",
        f"- {output_files['virtual_gather'].name}: 由连续记录互相关得到的被动源虚拟炮集。",
        f"- {output_files['dispersion_image'].name}: 基于虚拟炮集提取的频散能量图，包含原始峰值拾取和连续性约束后的平滑拾取。",
        f"- {output_files['dispersion_curve'].name}: 理论频散曲线与被动源提取频散曲线对比图。",
        f"- {output_files['trace_dir'].name}/: 每道单独的波形图，按道号分别保存。",
        f"- {output_files['code_dir'].name}/: 保存本次运行对应的代码副本，方便回溯结果。",
        f"- {output_files['main_code'].as_posix()}: 本次运行的主脚本副本。",
        f"- {output_files['support_code'].as_posix()}: 主脚本依赖的本地模型与提取代码副本。",
        "",
        "本次模拟参数：",
        f"- 运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 传感器数量: {sensors_xy.shape[0]}",
        f"- 传感器间距: {dx:.2f} m",
        f"- 采样率: {dataset['fs']:.1f} Hz",
        f"- 记录时长: {dataset['duration']:.1f} s",
        f"- 被动源可靠频带: {dataset['fgrid'][0]:.1f} - {dataset['fgrid'][-1]:.1f} Hz",
        f"- 车流率: {dataset['flow_rates'].tolist()} 辆/s",
        f"- 虚拟参考道号: {dataset['virtual_ref_index']}",
        f"- 虚拟炮集最大时延: {dataset['virtual_t'][-1]:.2f} s",
        "",
        "五层地质结构：",
        f"- 有限层厚度: {thicknesses.tolist()} m",
        f"- 各层 Vs: {vs.tolist()} m/s",
        "",
        "使用建议：",
        "- 先看 wiggle 图确认连续被动记录是否正常。",
        "- 再看 virtual_gather 图确认互相关后是否形成清晰的虚拟面波事件。",
        "- 再看频散图判断虚拟炮集中的能量脊是否连续，重点关注当前脚本选定的可靠频带。",
        "- 最后用 dispersion_curve 中的平滑拾取曲线做反演输入。",
    ]
    (run_dir / "README.txt").write_text("\n".join(lines), encoding="utf-8")


def vehicles_to_object_array(vehicles):
    out = []
    for veh in vehicles:
        out.append(
            {
                "vid": veh.vid,
                "lane_y": veh.lane_y,
                "spawn_time": veh.spawn_time,
                "speed": veh.speed,
                "axle_offsets": veh.axle_offsets.copy(),
                "axle_loads_n": veh.axle_loads_n.copy(),
                "rough_amp": veh.rough_amp.copy(),
                "rough_lambda": veh.rough_lambda.copy(),
                "rough_phase": veh.rough_phase.copy(),
            }
        )
    return np.array(out, dtype=object)


def build_five_layer_ground():
    """
    Five layers total:
    1-4 are finite layers and layer 5 is the half-space.
    """
    thicknesses = [2.5, 3.5, 5.0, 8.0]
    vs = [140.0, 190.0, 260.0, 360.0, 520.0]
    vp = [280.0, 380.0, 520.0, 720.0, 1040.0]
    rho = [1760.0, 1820.0, 1900.0, 2000.0, 2140.0]
    qs = [24.0, 32.0, 42.0, 58.0, 78.0]
    return LayeredGroundModel(
        thicknesses=thicknesses,
        vs=vs,
        vp=vp,
        rho=rho,
        qs=qs,
        rayleigh_factor=0.92,
    )


def save_record_figure(dataset, out_png):
    t = dataset["t"]
    velocity = dataset["velocity_noisy"]
    n_channels = velocity.shape[0]
    rms = np.sqrt(np.mean(velocity**2))
    scale = 3.5 * rms + 1e-12

    plt.figure(figsize=(12, 8))
    for ich in range(n_channels):
        trace = velocity[ich] / scale + ich
        plt.plot(t, trace, color="black", lw=0.8)

    plt.xlabel("Time (s)")
    plt.ylabel("Channel")
    plt.title("Continuous passive array record")
    plt.ylim(-1.0, n_channels)
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def save_individual_trace_figures(dataset, out_dir):
    t = dataset["t"]
    velocity = dataset["velocity_noisy"]
    sensors_xy = dataset["sensors_xy"]

    out_dir.mkdir(exist_ok=True)

    for ich in range(velocity.shape[0]):
        fig, ax = plt.subplots(figsize=(10, 3.4))
        ax.plot(t, velocity[ich], color="black", lw=0.9)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Velocity")
        ax.set_title(
            f"Channel {ich + 1:03d} waveform  "
            f"(x={sensors_xy[ich, 0]:.2f} m, y={sensors_xy[ich, 1]:.2f} m)"
        )
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"channel_{ich + 1:03d}_waveform.png", dpi=180)
        plt.close(fig)


def build_passive_virtual_gather(
    data,
    sensor_x,
    fs,
    ref_idx=0,
    window_length_s=10.0,
    step_s=5.0,
    max_lag_s=1.2,
    one_bit=True,
    whiten=True,
):
    """
    Build a passive-source virtual shot gather by cross-correlating each channel
    with a reference channel over multiple time windows.
    """
    data = np.asarray(data, dtype=float)
    sensor_x = np.asarray(sensor_x, dtype=float)
    nchan, nt = data.shape

    win_n = min(max(int(round(window_length_s * fs)), 8), nt)
    step_n = max(int(round(step_s * fs)), 1)

    nfft_corr = 1
    while nfft_corr < 2 * win_n - 1:
        nfft_corr *= 2

    corr_acc = np.zeros((nchan, 2 * win_n - 1), dtype=float)
    nwin = 0

    for start in range(0, nt - win_n + 1, step_n):
        seg = data[:, start : start + win_n].copy()
        seg -= np.mean(seg, axis=1, keepdims=True)

        if one_bit:
            seg = np.sign(seg)

        spec = np.fft.rfft(seg, n=nfft_corr, axis=1)
        if whiten:
            spec /= np.maximum(np.abs(spec), 1e-12)

        ref_spec = spec[ref_idx]
        corr = np.fft.irfft(np.conj(ref_spec)[None, :] * spec, n=nfft_corr, axis=1)
        corr = np.concatenate([corr[:, -(win_n - 1) :], corr[:, :win_n]], axis=1)
        corr_acc += corr
        nwin += 1

    corr_mean = corr_acc / max(nwin, 1)
    corr_mean /= np.maximum(np.max(np.abs(corr_mean), axis=1, keepdims=True), 1e-12)

    lags = np.arange(-(win_n - 1), win_n, dtype=float) / fs
    offsets = sensor_x - sensor_x[ref_idx]

    keep = offsets >= 0.0
    offsets = offsets[keep]
    corr_mean = corr_mean[keep]

    pos_mask = (lags >= 0.0) & (lags <= max_lag_s)
    tau = lags[pos_mask]
    gather = corr_mean[:, pos_mask]

    if offsets.size > 0 and np.isclose(offsets[0], 0.0):
        offsets = offsets[1:]
        gather = gather[1:]

    return tau, offsets, gather


def save_virtual_gather_figure(dataset, out_png):
    tau = dataset["virtual_t"]
    gather = dataset["virtual_gather"]
    offsets = dataset["virtual_offsets"]
    n_channels = gather.shape[0]
    rms = np.sqrt(np.mean(gather**2))
    scale = 2.8 * rms + 1e-12

    plt.figure(figsize=(12, 8))
    for ich in range(n_channels):
        trace = gather[ich] / scale + offsets[ich]
        plt.plot(tau, trace, color="black", lw=0.8)

    plt.xlabel("Lag time (s)")
    plt.ylabel("Offset (m)")
    plt.title("Passive virtual shot gather from cross-correlation")
    plt.ylim(offsets[0] - 1.0, offsets[-1] + 1.0)
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def save_dispersion_image(dataset, out_png):
    fgrid = dataset["fgrid"]
    cgrid = dataset["cgrid"]
    power = dataset["power"]
    c_pick = dataset["c_pick"]
    c_pick_raw = dataset["c_pick_raw"]
    theory_freqs = dataset["theory_freqs"]
    c_true = dataset["c_true"]
    c_true_on_grid = np.interp(fgrid, theory_freqs, c_true)
    power_plot = power / np.maximum(np.max(power, axis=1, keepdims=True), 1e-12)
    power_plot = np.power(power_plot, 0.6)

    plt.figure(figsize=(8, 5))
    plt.imshow(
        power_plot.T,
        aspect="auto",
        origin="lower",
        extent=[fgrid[0], fgrid[-1], cgrid[0], cgrid[-1]],
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
    plt.plot(fgrid, c_pick_raw, ".", ms=3, color="white", alpha=0.55, label="Raw peak")
    plt.plot(fgrid, c_pick, "-", lw=2.0, color="#d62828", label="Smoothed pick")
    plt.plot(fgrid, c_true_on_grid, "--", lw=1.4, color="#90e0ef", label="Theory")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase velocity (m/s)")
    plt.title("Passive-source dispersion image from virtual gather")
    plt.colorbar(label="Normalized beam power")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def save_dispersion_curve(dataset, out_png):
    theory_freqs = dataset["theory_freqs"]
    c_true = dataset["c_true"]
    fgrid = dataset["fgrid"]
    c_pick = dataset["c_pick"]
    c_pick_raw = dataset["c_pick_raw"]
    c_pick_interp = np.interp(theory_freqs, fgrid, c_pick)
    c_true_on_pick_grid = np.interp(fgrid, theory_freqs, c_true)
    rel_misfit = np.mean(((c_pick - c_true_on_pick_grid) / np.maximum(c_true_on_pick_grid, 1e-6)) ** 2)

    plt.figure(figsize=(8, 5))
    plt.plot(theory_freqs, c_true, lw=2.0, color="#1d3557", label="Theoretical c(f)")
    plt.plot(fgrid, c_pick_raw, ".", ms=4, color="0.70", label="Raw peak pick")
    plt.plot(fgrid, c_pick, "o", ms=4, color="#d62828", label="Smoothed pick")
    plt.plot(theory_freqs, c_pick_interp, "--", lw=1.8, color="#f77f00", label="Interpolated pick")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase velocity (m/s)")
    plt.title(f"Passive-source dispersion curve (relative misfit = {rel_misfit:.3f})")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def smooth_dispersion_pick(power, cgrid, smooth_penalty=30.0):
    """
    Pick a continuous ridge from the dispersion image using dynamic programming.
    This is more stable than taking the per-frequency argmax directly.
    """
    power = np.asarray(power, dtype=float)
    cgrid = np.asarray(cgrid, dtype=float)

    nfreq, nc = power.shape
    score = np.log(power + 1e-12)
    dp = np.empty_like(score)
    prev = np.zeros((nfreq, nc), dtype=int)
    dp[0] = score[0]

    dc = cgrid[:, None] - cgrid[None, :]
    trans_penalty = smooth_penalty * (dc ** 2) / (max(cgrid[-1] - cgrid[0], 1e-6) ** 2)

    for i in range(1, nfreq):
        candidates = dp[i - 1][:, None] - trans_penalty
        prev[i] = np.argmax(candidates, axis=0)
        dp[i] = score[i] + candidates[prev[i], np.arange(nc)]

    idx = np.zeros(nfreq, dtype=int)
    idx[-1] = np.argmax(dp[-1])
    for i in range(nfreq - 2, -1, -1):
        idx[i] = prev[i + 1, idx[i + 1]]

    return cgrid[idx]


def simulate_five_layer_dataset():
    rng = np.random.default_rng(20260413)

    ground_model = build_five_layer_ground()
    freqs_theory = np.linspace(1.0, 70.0, 70)
    c_true = ground_model.phase_velocity(freqs_theory)

    road_length = 120.0
    duration = 60.0
    fs = 200.0
    lane_positions = [-3.5, 0.0, 3.5]
    flow_rates = [0.08, 0.16, 0.08]
    sensors_xy = make_uniform_array(
        n_sensors=48,
        spacing_m=1.0,
        x_center=50.0,
        y=8.0,
    )

    traffic = TrafficSourceSimulator(
        lane_positions=lane_positions,
        flow_rates=flow_rates,
        rng=rng,
    )
    vehicles = traffic.generate_vehicles(duration)

    simulator = SurfaceWaveArraySimulator(
        ground_model=ground_model,
        sensors_xy=sensors_xy,
        fs=fs,
        duration=duration,
        road_length=road_length,
        z0=0.35,
        spread_exponent=0.55,
        global_gain=1.2e-6,
        edge_taper=1.2,
        noise_snr_db=12.0,
        rng=rng,
    )
    result = simulator.simulate(vehicles)

    virtual_ref_index = 0
    virtual_t, virtual_offsets, virtual_gather = build_passive_virtual_gather(
        result["velocity_noisy"],
        sensor_x=sensors_xy[:, 0],
        fs=fs,
        ref_idx=virtual_ref_index,
        window_length_s=12.0,
        step_s=4.0,
        max_lag_s=1.5,
        one_bit=True,
        whiten=True,
    )
    virtual_sensors_xy = np.column_stack(
        [virtual_offsets, np.zeros_like(virtual_offsets, dtype=float)]
    )

    extractor = DispersionExtractor(sensors_xy=virtual_sensors_xy, fs=fs)
    fgrid, cgrid, power, c_pick_raw = extractor.beam_scan(
        virtual_gather,
        fmin=8.0,
        fmax=18.0,
        cmin=100.0,
        cmax=600.0,
        nfreq=60,
        nc=220,
    )
    c_pick = smooth_dispersion_pick(power, cgrid, smooth_penalty=30.0)

    return {
        "ground_model": ground_model,
        "t": result["t"],
        "velocity_clean": result["velocity_clean"],
        "velocity_noisy": result["velocity_noisy"],
        "acceleration_noisy": result["acceleration_noisy"],
        "displacement_noisy": result["displacement_noisy"],
        "virtual_t": virtual_t,
        "virtual_offsets": virtual_offsets,
        "virtual_gather": virtual_gather,
        "virtual_ref_index": int(virtual_ref_index),
        "vehicles": vehicles,
        "lane_positions": np.asarray(lane_positions, dtype=float),
        "flow_rates": np.asarray(flow_rates, dtype=float),
        "sensors_xy": sensors_xy,
        "road_length": float(road_length),
        "duration": float(duration),
        "fs": float(fs),
        "theory_freqs": freqs_theory,
        "c_true": c_true,
        "fgrid": fgrid,
        "cgrid": cgrid,
        "power": power,
        "c_pick_raw": c_pick_raw,
        "c_pick": c_pick,
    }


def main():
    dataset = simulate_five_layer_dataset()

    base_dir = Path(__file__).resolve().parent
    run_dir = create_run_output_dir(base_dir)
    code_dir, code_files = copy_code_bundle(
        run_dir,
        [
            Path(__file__),
            base_dir / "traffic_layered_inversion_demo.py",
        ],
    )
    out_npz = run_dir / "traffic_five_layer_simulation_demo.npz"
    out_wiggle = run_dir / "traffic_five_layer_wiggle.png"
    out_trace_dir = run_dir / "individual_traces"
    out_virtual_gather = run_dir / "traffic_five_layer_virtual_gather.png"
    out_dispersion_image = run_dir / "traffic_five_layer_dispersion_image.png"
    out_dispersion_curve = run_dir / "traffic_five_layer_dispersion_curve.png"

    np.savez(
        out_npz,
        t=dataset["t"],
        velocity_clean=dataset["velocity_clean"],
        velocity_noisy=dataset["velocity_noisy"],
        acceleration_noisy=dataset["acceleration_noisy"],
        displacement_noisy=dataset["displacement_noisy"],
        virtual_t=dataset["virtual_t"],
        virtual_offsets=dataset["virtual_offsets"],
        virtual_gather=dataset["virtual_gather"],
        virtual_ref_index=dataset["virtual_ref_index"],
        sensors_xy=dataset["sensors_xy"],
        lane_positions=dataset["lane_positions"],
        flow_rates=dataset["flow_rates"],
        road_length=dataset["road_length"],
        duration=dataset["duration"],
        fs=dataset["fs"],
        theory_freqs=dataset["theory_freqs"],
        c_true=dataset["c_true"],
        fgrid=dataset["fgrid"],
        cgrid=dataset["cgrid"],
        power=dataset["power"],
        c_pick_raw=dataset["c_pick_raw"],
        c_pick=dataset["c_pick"],
        thicknesses=np.asarray(dataset["ground_model"].thicknesses, dtype=float),
        vs=np.asarray(dataset["ground_model"].vs, dtype=float),
        vp=np.asarray(dataset["ground_model"].vp, dtype=float),
        rho=np.asarray(dataset["ground_model"].rho, dtype=float),
        qs=np.asarray(dataset["ground_model"].qs, dtype=float),
        vehicles=vehicles_to_object_array(dataset["vehicles"]),
    )

    save_record_figure(dataset, out_wiggle)
    save_individual_trace_figures(dataset, out_trace_dir)
    save_virtual_gather_figure(dataset, out_virtual_gather)
    save_dispersion_image(dataset, out_dispersion_image)
    save_dispersion_curve(dataset, out_dispersion_curve)
    write_run_readme(
        run_dir,
        dataset,
        output_files={
            "dataset": out_npz,
            "wiggle": out_wiggle,
            "virtual_gather": out_virtual_gather,
            "dispersion_image": out_dispersion_image,
            "dispersion_curve": out_dispersion_curve,
            "trace_dir": out_trace_dir,
            "code_dir": code_dir,
            "main_code": code_files[0],
            "support_code": code_files[1],
        },
    )

    print("========== Five-layer ground model ==========")
    print(dataset["ground_model"].summary())
    print("")
    print(f"Generated vehicles: {len(dataset['vehicles'])}")
    print(f"Array shape: {dataset['velocity_noisy'].shape[0]} channels x {dataset['velocity_noisy'].shape[1]} samples")
    print(f"Array spacing: {dataset['sensors_xy'][1,0] - dataset['sensors_xy'][0,0]:.2f} m")
    print(f"Virtual gather shape: {dataset['virtual_gather'].shape[0]} traces x {dataset['virtual_gather'].shape[1]} samples")
    print(f"Virtual reference channel: {dataset['virtual_ref_index']}")
    print(f"Passive reliable band: {dataset['fgrid'][0]:.1f} - {dataset['fgrid'][-1]:.1f} Hz")
    print(f"Output folder: {run_dir.name}")
    print(f"Saved dataset to: {out_npz.name}")
    print(f"Saved wiggle figure to: {out_wiggle.name}")
    print(f"Saved individual trace figures to: {out_trace_dir.name}")
    print(f"Saved virtual gather figure to: {out_virtual_gather.name}")
    print(f"Saved dispersion image to: {out_dispersion_image.name}")
    print(f"Saved dispersion curve to: {out_dispersion_curve.name}")
    print(f"Saved code copies to: {code_dir.name}")
    print("Saved description file to: README.txt")


if __name__ == "__main__":
    main()
