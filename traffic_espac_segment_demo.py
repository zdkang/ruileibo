from pathlib import Path
from datetime import datetime
import shutil

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j0

from traffic_layered_inversion_demo import (
    LayeredGroundModel,
    SurfaceWaveArraySimulator,
    TrafficSourceSimulator,
)


def create_run_output_dir(base_dir, run_prefix="traffic_espac_segment_run"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    runs_dir = base_dir / "traffic_espac_segment_runs"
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


def build_five_layer_ground():
    return LayeredGroundModel(
        thicknesses=[2.5, 3.5, 5.0, 8.0],
        vs=[140.0, 190.0, 260.0, 360.0, 520.0],
        vp=[280.0, 380.0, 520.0, 720.0, 1040.0],
        rho=[1760.0, 1820.0, 1900.0, 2000.0, 2140.0],
        qs=[24.0, 32.0, 42.0, 58.0, 78.0],
        rayleigh_factor=0.92,
    )


def build_circular_array(center_xy, ring_radii=(4.0, 8.0, 12.0), ring_counts=(6, 8, 10)):
    if len(ring_radii) != len(ring_counts):
        raise ValueError("ring_radii and ring_counts must have the same length.")

    sensors = [np.asarray(center_xy, dtype=float)]
    ring_map = {}

    for radius, count in zip(ring_radii, ring_counts):
        indices = []
        for k in range(count):
            theta = 2.0 * np.pi * k / count
            xy = np.asarray(center_xy, dtype=float) + radius * np.array(
                [np.cos(theta), np.sin(theta)],
                dtype=float,
            )
            sensors.append(xy)
            indices.append(len(sensors) - 1)
        ring_map[float(radius)] = indices

    return np.asarray(sensors, dtype=float), ring_map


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


def simulate_vehicle_espac_records():
    rng = np.random.default_rng(20260414)
    ground_model = build_five_layer_ground()

    road_length = 120.0
    duration = 180.0
    fs = 200.0
    lane_positions = [-3.5, 0.0, 3.5]
    flow_rates = [0.20, 0.35, 0.20]
    array_center = np.array([50.0, 10.0], dtype=float)
    ring_radii = np.array([4.0, 8.0, 12.0], dtype=float)
    ring_counts = np.array([6, 8, 10], dtype=int)
    sensors_xy, ring_map = build_circular_array(
        center_xy=array_center,
        ring_radii=ring_radii,
        ring_counts=ring_counts,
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
        noise_snr_db=18.0,
        rng=rng,
    )
    result = simulator.simulate(vehicles)

    theory_freqs = np.linspace(1.0, 40.0, 80)
    c_true = ground_model.phase_velocity(theory_freqs)

    return {
        "ground_model": ground_model,
        "t": result["t"],
        "data": result["acceleration_noisy"],
        "velocity_noisy": result["velocity_noisy"],
        "acceleration_noisy": result["acceleration_noisy"],
        "displacement_noisy": result["displacement_noisy"],
        "vehicles": vehicles,
        "lane_positions": np.asarray(lane_positions, dtype=float),
        "flow_rates": np.asarray(flow_rates, dtype=float),
        "fs": float(fs),
        "duration": float(duration),
        "road_length": float(road_length),
        "array_center": array_center,
        "sensors_xy": sensors_xy,
        "ring_radii": ring_radii,
        "ring_counts": ring_counts,
        "ring_map": ring_map,
        "theory_freqs": theory_freqs,
        "c_true": c_true,
    }


def estimate_espac_coefficients_by_segment(
    data,
    fs,
    ring_radii,
    ring_map,
    center_index=0,
    window_length_s=20.0,
    step_s=10.0,
    whiten=True,
):
    data = np.asarray(data, dtype=float)
    nt = data.shape[1]
    nwin = min(max(int(round(window_length_s * fs)), 32), nt)
    step = max(int(round(step_s * fs)), 1)
    taper = np.hanning(nwin)
    freqs = np.fft.rfftfreq(nwin, d=1.0 / fs)

    segment_starts = []
    rho_segments = []

    for start in range(0, nt - nwin + 1, step):
        seg = data[:, start : start + nwin].copy()
        seg -= np.mean(seg, axis=1, keepdims=True)
        seg *= taper[None, :]
        spec = np.fft.rfft(seg, axis=1)

        if whiten:
            spec /= np.maximum(np.abs(spec), 1e-12)

        u0 = spec[center_index]
        s00 = np.abs(u0) ** 2 + 1e-12
        rho_this_segment = []

        for radius in ring_radii:
            ring_vals = []
            for idx in ring_map[float(radius)]:
                ui = spec[idx]
                sii = np.abs(ui) ** 2 + 1e-12
                ring_vals.append(np.real(np.conj(u0) * ui) / np.sqrt(s00 * sii))
            rho_this_segment.append(np.mean(np.asarray(ring_vals), axis=0))

        segment_starts.append(start / fs)
        rho_segments.append(np.asarray(rho_this_segment, dtype=float))

    return freqs, np.asarray(segment_starts, dtype=float), np.asarray(rho_segments, dtype=float)


def smooth_curve_pick(score, cgrid, smooth_penalty=20.0):
    score = np.asarray(score, dtype=float)
    cgrid = np.asarray(cgrid, dtype=float)
    dp = np.empty_like(score)
    prev = np.zeros(score.shape, dtype=int)
    dp[0] = score[0]

    dc = cgrid[:, None] - cgrid[None, :]
    penalty = smooth_penalty * (dc**2) / (max(cgrid[-1] - cgrid[0], 1e-6) ** 2)

    for i in range(1, score.shape[0]):
        candidates = dp[i - 1][:, None] - penalty
        prev[i] = np.argmax(candidates, axis=0)
        dp[i] = score[i] + candidates[prev[i], np.arange(cgrid.size)]

    idx = np.zeros(score.shape[0], dtype=int)
    idx[-1] = np.argmax(dp[-1])
    for i in range(score.shape[0] - 2, -1, -1):
        idx[i] = prev[i + 1, idx[i + 1]]

    return cgrid[idx]


def invert_espac_segments(
    freqs,
    rho_segments,
    ring_radii,
    fmin=6.0,
    fmax=18.0,
    cmin=120.0,
    cmax=380.0,
    nc=220,
    smooth_penalty=20.0,
):
    freq_mask = (freqs >= fmin) & (freqs <= fmax)
    fgrid = freqs[freq_mask]
    cgrid = np.linspace(cmin, cmax, nc)

    nseg = rho_segments.shape[0]
    nrings = len(ring_radii)
    score_segments = np.zeros((nseg, fgrid.size, cgrid.size), dtype=float)
    raw_pick_segments = np.zeros((nseg, fgrid.size), dtype=float)
    smooth_pick_segments = np.zeros((nseg, fgrid.size), dtype=float)

    for iseg in range(nseg):
        rho_matrix = rho_segments[iseg][:, freq_mask].T
        misfit = np.zeros((fgrid.size, cgrid.size), dtype=float)

        for ifreq, freq_hz in enumerate(fgrid):
            obs = rho_matrix[ifreq]
            pred = j0(
                2.0 * np.pi * freq_hz * ring_radii[:, None] / np.maximum(cgrid[None, :], 1e-6)
            )
            misfit[ifreq] = np.mean((obs[:, None] - pred) ** 2, axis=0)

        raw_pick_segments[iseg] = cgrid[np.argmin(misfit, axis=1)]
        score_segments[iseg] = -misfit
        smooth_pick_segments[iseg] = smooth_curve_pick(score_segments[iseg], cgrid, smooth_penalty)

    score_stacked = np.mean(score_segments, axis=0)
    c_pick_raw_stacked = cgrid[np.argmax(score_stacked, axis=1)]
    c_pick_stacked = smooth_curve_pick(score_stacked, cgrid, smooth_penalty)

    return {
        "fgrid": fgrid,
        "cgrid": cgrid,
        "score_segments": score_segments,
        "c_pick_raw_segments": raw_pick_segments,
        "c_pick_segments": smooth_pick_segments,
        "score_stacked": score_stacked,
        "c_pick_raw_stacked": c_pick_raw_stacked,
        "c_pick_stacked": c_pick_stacked,
        "freq_mask": freq_mask,
        "nrings": nrings,
    }


def save_geometry_figure(dataset, out_png):
    sensors_xy = dataset["sensors_xy"]
    ring_radii = dataset["ring_radii"]
    center = dataset["array_center"]

    plt.figure(figsize=(7, 7))
    for radius in ring_radii:
        circle = plt.Circle((center[0], center[1]), radius, color="0.8", fill=False, lw=1.2)
        plt.gca().add_patch(circle)

    plt.axhline(0.0, color="#6c757d", lw=1.2, ls="--", label="Road centerline")
    plt.axhline(-3.5, color="#adb5bd", lw=0.9, ls=":")
    plt.axhline(3.5, color="#adb5bd", lw=0.9, ls=":")
    plt.scatter(sensors_xy[0, 0], sensors_xy[0, 1], c="#d62828", s=120, label="Center sensor")
    plt.scatter(sensors_xy[1:, 0], sensors_xy[1:, 1], c="#1d3557", s=55, label="Ring sensors")
    plt.axis("equal")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Vehicle passive-source ESPAC array geometry")
    plt.grid(True, alpha=0.25)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def save_record_figure(dataset, out_png, plot_duration_s=60.0):
    t = dataset["t"]
    data = dataset["data"]
    sensors_xy = dataset["sensors_xy"]
    center = dataset["array_center"]
    radial_distance = np.sqrt(np.sum((sensors_xy - center[None, :]) ** 2, axis=1))
    order = np.argsort(radial_distance)

    tmask = t <= min(plot_duration_s, t[-1])
    t_plot = t[tmask]
    data_plot = data[order][:, tmask]
    rms = np.sqrt(np.mean(data_plot**2))
    scale = 4.0 * rms + 1e-12

    plt.figure(figsize=(12, 8))
    for i in range(data_plot.shape[0]):
        plt.plot(t_plot, data_plot[i] / scale + i, color="black", lw=0.8)

    plt.xlabel("Time (s)")
    plt.ylabel("Trace index")
    plt.title("Vehicle passive-source acceleration records")
    plt.ylim(-1.0, data_plot.shape[0])
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def save_stacked_dispersion_image(dataset, out_png):
    fgrid = dataset["fgrid"]
    cgrid = dataset["cgrid"]
    score = dataset["score_stacked"]
    c_pick = dataset["c_pick_stacked"]
    c_pick_raw = dataset["c_pick_raw_stacked"]
    theory = np.interp(fgrid, dataset["theory_freqs"], dataset["c_true"])

    score_plot = score - np.max(score, axis=1, keepdims=True)
    score_plot = np.exp(score_plot / np.maximum(np.std(score_plot), 1e-12))
    score_plot /= np.maximum(np.max(score_plot, axis=1, keepdims=True), 1e-12)

    plt.figure(figsize=(8, 5))
    plt.imshow(
        score_plot.T,
        aspect="auto",
        origin="lower",
        extent=[fgrid[0], fgrid[-1], cgrid[0], cgrid[-1]],
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
    plt.plot(fgrid, c_pick_raw, ".", ms=3, color="white", alpha=0.5, label="Raw stacked pick")
    plt.plot(fgrid, c_pick, "-", lw=2.0, color="#d62828", label="Smoothed stacked pick")
    plt.plot(fgrid, theory, "--", lw=1.4, color="#90e0ef", label="Theory")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase velocity (m/s)")
    plt.title("Stacked ESPAC dispersion image from vehicle records")
    plt.colorbar(label="Normalized ESPAC score")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def save_segment_curve_summary(dataset, out_png):
    theory_freqs = dataset["theory_freqs"]
    c_true = dataset["c_true"]
    fgrid = dataset["fgrid"]
    c_pick_segments = dataset["c_pick_segments"]
    c_pick_stacked = dataset["c_pick_stacked"]
    segment_starts = dataset["segment_starts"]

    plt.figure(figsize=(8, 5))
    plt.plot(theory_freqs, c_true, lw=2.2, color="#1d3557", label="Theoretical c(f)")

    for iseg, c_pick in enumerate(c_pick_segments):
        label = "Segment picks" if iseg == 0 else None
        plt.plot(
            fgrid,
            c_pick,
            lw=0.9,
            alpha=0.28,
            color="#adb5bd",
            label=label,
        )

    plt.plot(
        fgrid,
        c_pick_stacked,
        lw=2.0,
        color="#d62828",
        label="Stacked ESPAC pick",
    )
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase velocity (m/s)")
    plt.title(
        f"Segment-wise ESPAC dispersion curves ({segment_starts.size} windows)"
    )
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def save_segment_dispersion_images(dataset, out_dir):
    out_dir.mkdir(exist_ok=True)
    fgrid = dataset["fgrid"]
    cgrid = dataset["cgrid"]
    theory = np.interp(fgrid, dataset["theory_freqs"], dataset["c_true"])
    segment_starts = dataset["segment_starts"]

    for iseg, (score, c_pick) in enumerate(
        zip(dataset["score_segments"], dataset["c_pick_segments"]),
        start=1,
    ):
        score_plot = score - np.max(score, axis=1, keepdims=True)
        score_plot = np.exp(score_plot / np.maximum(np.std(score_plot), 1e-12))
        score_plot /= np.maximum(np.max(score_plot, axis=1, keepdims=True), 1e-12)

        plt.figure(figsize=(8, 5))
        plt.imshow(
            score_plot.T,
            aspect="auto",
            origin="lower",
            extent=[fgrid[0], fgrid[-1], cgrid[0], cgrid[-1]],
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        plt.plot(fgrid, c_pick, "-", lw=1.8, color="#d62828", label="ESPAC pick")
        plt.plot(fgrid, theory, "--", lw=1.2, color="#90e0ef", label="Theory")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Phase velocity (m/s)")
        plt.title(f"Segment {iseg:02d} ESPAC spectrum (start = {segment_starts[iseg - 1]:.1f} s)")
        plt.colorbar(label="Normalized ESPAC score")
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(out_dir / f"segment_{iseg:03d}_espac_dispersion.png", dpi=180)
        plt.close()


def write_run_readme(run_dir, dataset, output_files):
    lines = [
        "This folder contains one independent vehicle passive-source ESPAC processing run.",
        "",
        "Workflow:",
        "- Continuous vehicle-induced acceleration records are simulated on a circular array.",
        "- The record is split into multiple time windows.",
        "- Each window is processed separately with ESPAC to produce one dispersion spectrum.",
        "- All window spectra are stacked to produce one final dispersion spectrum.",
        "",
        "Files:",
        f"- {output_files['dataset'].name}: all simulated data, segment-wise ESPAC results, and model parameters.",
        f"- {output_files['geometry'].name}: array geometry relative to the road.",
        f"- {output_files['records'].name}: continuous acceleration records.",
        f"- {output_files['stacked_image'].name}: stacked ESPAC dispersion spectrum.",
        f"- {output_files['segment_curves'].name}: comparison of all segment picks and the stacked pick.",
        f"- {output_files['segment_dir'].name}/: one ESPAC dispersion spectrum per time window.",
        f"- {output_files['code_dir'].name}/: code snapshot used for this run.",
        "",
        "Run parameters:",
        f"- run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- number of sensors: {dataset['sensors_xy'].shape[0]}",
        f"- ring radii: {dataset['ring_radii'].tolist()} m",
        f"- ring counts: {dataset['ring_counts'].tolist()}",
        f"- array center: {dataset['array_center'].tolist()}",
        f"- sampling rate: {dataset['fs']:.1f} Hz",
        f"- duration: {dataset['duration']:.1f} s",
        f"- number of windows: {dataset['segment_starts'].size}",
        f"- ESPAC band: {dataset['fgrid'][0]:.1f} - {dataset['fgrid'][-1]:.1f} Hz",
        "",
        "Notes:",
        "- Traffic sources are directional and do not perfectly satisfy ideal SPAC assumptions.",
        "- Segment-to-segment variation is expected; the stacked spectrum is usually more stable.",
    ]
    (run_dir / "README.txt").write_text("\n".join(lines), encoding="utf-8")


def build_dataset():
    dataset = simulate_vehicle_espac_records()

    freqs_spac, segment_starts, rho_segments = estimate_espac_coefficients_by_segment(
        dataset["data"],
        fs=dataset["fs"],
        ring_radii=dataset["ring_radii"],
        ring_map=dataset["ring_map"],
        center_index=0,
        window_length_s=20.0,
        step_s=10.0,
        whiten=True,
    )

    espac_result = invert_espac_segments(
        freqs_spac,
        rho_segments,
        ring_radii=dataset["ring_radii"],
        fmin=6.0,
        fmax=18.0,
        cmin=120.0,
        cmax=380.0,
        nc=220,
        smooth_penalty=20.0,
    )

    dataset.update(
        {
            "freqs_spac": freqs_spac,
            "segment_starts": segment_starts,
            "rho_segments": rho_segments,
            **espac_result,
        }
    )
    return dataset


def main():
    dataset = build_dataset()

    base_dir = Path(__file__).resolve().parent
    run_dir = create_run_output_dir(base_dir)
    code_dir, code_files = copy_code_bundle(
        run_dir,
        [
            Path(__file__),
            base_dir / "spac_passive_source_demo.py",
            base_dir / "traffic_layered_inversion_demo.py",
        ],
    )

    out_npz = run_dir / "traffic_espac_segment_demo.npz"
    out_geometry = run_dir / "traffic_espac_array_geometry.png"
    out_records = run_dir / "traffic_espac_records.png"
    out_stacked_image = run_dir / "traffic_espac_stacked_dispersion.png"
    out_segment_curves = run_dir / "traffic_espac_segment_curves.png"
    out_segment_dir = run_dir / "segment_dispersion_images"

    np.savez(
        out_npz,
        t=dataset["t"],
        data=dataset["data"],
        velocity_noisy=dataset["velocity_noisy"],
        acceleration_noisy=dataset["acceleration_noisy"],
        displacement_noisy=dataset["displacement_noisy"],
        sensors_xy=dataset["sensors_xy"],
        array_center=dataset["array_center"],
        ring_radii=dataset["ring_radii"],
        ring_counts=dataset["ring_counts"],
        lane_positions=dataset["lane_positions"],
        flow_rates=dataset["flow_rates"],
        road_length=dataset["road_length"],
        fs=dataset["fs"],
        duration=dataset["duration"],
        theory_freqs=dataset["theory_freqs"],
        c_true=dataset["c_true"],
        freqs_spac=dataset["freqs_spac"],
        segment_starts=dataset["segment_starts"],
        rho_segments=dataset["rho_segments"],
        fgrid=dataset["fgrid"],
        cgrid=dataset["cgrid"],
        score_segments=dataset["score_segments"],
        c_pick_raw_segments=dataset["c_pick_raw_segments"],
        c_pick_segments=dataset["c_pick_segments"],
        score_stacked=dataset["score_stacked"],
        c_pick_raw_stacked=dataset["c_pick_raw_stacked"],
        c_pick_stacked=dataset["c_pick_stacked"],
        thicknesses=np.asarray(dataset["ground_model"].thicknesses, dtype=float),
        vs=np.asarray(dataset["ground_model"].vs, dtype=float),
        vp=np.asarray(dataset["ground_model"].vp, dtype=float),
        rho=np.asarray(dataset["ground_model"].rho, dtype=float),
        qs=np.asarray(dataset["ground_model"].qs, dtype=float),
        vehicles=vehicles_to_object_array(dataset["vehicles"]),
    )

    save_geometry_figure(dataset, out_geometry)
    save_record_figure(dataset, out_records)
    save_stacked_dispersion_image(dataset, out_stacked_image)
    save_segment_curve_summary(dataset, out_segment_curves)
    save_segment_dispersion_images(dataset, out_segment_dir)
    write_run_readme(
        run_dir,
        dataset,
        output_files={
            "dataset": out_npz,
            "geometry": out_geometry,
            "records": out_records,
            "stacked_image": out_stacked_image,
            "segment_curves": out_segment_curves,
            "segment_dir": out_segment_dir,
            "code_dir": code_dir,
            "main_code": code_files[0],
            "support_code_1": code_files[1],
            "support_code_2": code_files[2],
        },
    )

    c_true_on_grid = np.interp(dataset["fgrid"], dataset["theory_freqs"], dataset["c_true"])
    stacked_misfit = np.mean(
        ((dataset["c_pick_stacked"] - c_true_on_grid) / np.maximum(c_true_on_grid, 1e-6)) ** 2
    )

    print("========== Vehicle passive-source ESPAC ==========")
    print(dataset["ground_model"].summary())
    print("")
    print(f"Sensor count: {dataset['sensors_xy'].shape[0]}")
    print(f"Ring radii: {dataset['ring_radii'].tolist()} m")
    print(f"Ring counts: {dataset['ring_counts'].tolist()}")
    print(f"Record shape: {dataset['data'].shape[0]} channels x {dataset['data'].shape[1]} samples")
    print(f"Window count: {dataset['segment_starts'].size}")
    print(f"ESPAC band: {dataset['fgrid'][0]:.1f} - {dataset['fgrid'][-1]:.1f} Hz")
    print(f"Stacked relative misfit: {stacked_misfit:.4f}")
    print(f"Output folder: {run_dir.name}")
    print(f"Saved dataset to: {out_npz.name}")
    print(f"Saved geometry figure to: {out_geometry.name}")
    print(f"Saved record figure to: {out_records.name}")
    print(f"Saved stacked ESPAC image to: {out_stacked_image.name}")
    print(f"Saved segment curve summary to: {out_segment_curves.name}")
    print(f"Saved segment dispersion images to: {out_segment_dir.name}")
    print(f"Saved code copies to: {code_dir.name}")
    print("Saved description file to: README.txt")


if __name__ == "__main__":
    main()
