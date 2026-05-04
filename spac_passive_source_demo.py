from pathlib import Path
from datetime import datetime
import shutil

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import j0

from traffic_layered_inversion_demo import LayeredGroundModel


def create_run_output_dir(base_dir, run_prefix="spac_passive_source_run"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    runs_dir = base_dir / "spac_passive_source_runs"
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


def build_circular_array(ring_radii=(5.0, 10.0, 15.0), ring_counts=(8, 12, 16)):
    """
    Build a circular SPAC array with one center station and several concentric rings.
    """
    if len(ring_radii) != len(ring_counts):
        raise ValueError("ring_radii and ring_counts must have the same length.")

    sensors = [[0.0, 0.0]]
    ring_map = {}
    sensor_names = ["C0"]
    idx = 1

    for ring_id, (radius, count) in enumerate(zip(ring_radii, ring_counts), start=1):
        indices = []
        for k in range(count):
            theta = 2.0 * np.pi * k / count
            sensors.append([radius * np.cos(theta), radius * np.sin(theta)])
            sensor_names.append(f"R{ring_id}_{k + 1}")
            indices.append(idx)
            idx += 1
        ring_map[float(radius)] = indices

    return np.asarray(sensors, dtype=float), ring_map, sensor_names


def simulate_diffuse_ambient_field(
    ground_model,
    sensors_xy,
    fs=100.0,
    duration=180.0,
    n_directions=128,
    max_model_freq_hz=25.0,
    noise_snr_db=22.0,
    seed=20260414,
):
    """
    Simulate a diffuse, approximately isotropic passive surface-wave field.
    This is much closer to the assumptions behind the SPAC method than road traffic.
    """
    rng = np.random.default_rng(seed)
    nt = int(round(fs * duration))
    freqs = np.fft.rfftfreq(nt, d=1.0 / fs)
    spec = np.zeros((sensors_xy.shape[0], freqs.size), dtype=complex)

    directions = rng.uniform(0.0, 2.0 * np.pi, size=n_directions)
    direction_vectors = np.column_stack([np.cos(directions), np.sin(directions)])

    for ifreq, freq_hz in enumerate(freqs[1:], start=1):
        if freq_hz > max_model_freq_hz:
            break

        phase_velocity = ground_model.phase_velocity([freq_hz])[0]
        wavenumber = 2.0 * np.pi * freq_hz / max(phase_velocity, 1e-6)

        # Broad-band microtremor-like source spectrum with stronger energy near 8-15 Hz.
        source_amp = (
            np.exp(-0.5 * ((freq_hz - 10.0) / 3.0) ** 2)
            + 0.8 * np.exp(-0.5 * ((freq_hz - 15.0) / 4.0) ** 2)
        )

        random_amps = (
            rng.standard_normal(n_directions) + 1j * rng.standard_normal(n_directions)
        ) / np.sqrt(2.0 * n_directions)

        phase_terms = np.exp(-1j * wavenumber * (sensors_xy @ direction_vectors.T))
        spec[:, ifreq] = source_amp * (phase_terms @ random_amps)

    data = np.fft.irfft(spec, n=nt, axis=1)

    rms_signal = np.sqrt(np.mean(data**2)) + 1e-12
    rms_noise = rms_signal * 10.0 ** (-noise_snr_db / 20.0)
    data += rms_noise * rng.standard_normal(size=data.shape)

    return {
        "t": np.arange(nt, dtype=float) / fs,
        "data": data,
        "fs": float(fs),
        "duration": float(duration),
    }


def estimate_spac_coefficients(
    data,
    fs,
    ring_radii,
    ring_map,
    center_index=0,
    window_length_s=20.0,
    step_s=10.0,
):
    """
    Estimate azimuth-averaged SPAC coefficients from the center station and ring stations.
    """
    data = np.asarray(data, dtype=float)
    nt = data.shape[1]
    nwin = min(max(int(round(window_length_s * fs)), 16), nt)
    step = max(int(round(step_s * fs)), 1)
    freqs = np.fft.rfftfreq(nwin, d=1.0 / fs)
    taper = np.hanning(nwin)

    rho_windows = {float(r): [] for r in ring_radii}
    n_segments = 0

    for start in range(0, nt - nwin + 1, step):
        seg = data[:, start : start + nwin].copy()
        seg -= np.mean(seg, axis=1, keepdims=True)
        seg *= taper[None, :]
        spec = np.fft.rfft(seg, axis=1)

        u0 = spec[center_index]
        s00 = np.abs(u0) ** 2 + 1e-12

        for radius in ring_radii:
            ring_vals = []
            for idx in ring_map[float(radius)]:
                ui = spec[idx]
                sii = np.abs(ui) ** 2 + 1e-12
                ring_vals.append(np.real(np.conj(u0) * ui) / np.sqrt(s00 * sii))
            rho_windows[float(radius)].append(np.mean(ring_vals, axis=0))

        n_segments += 1

    rho_mean = {
        float(radius): np.mean(np.asarray(rho_windows[float(radius)]), axis=0)
        for radius in ring_radii
    }

    return freqs, rho_mean, n_segments


def smooth_curve_pick(score, cgrid, smooth_penalty=20.0):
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


def invert_spac_dispersion(
    freqs,
    rho_obs,
    ring_radii,
    fmin=8.0,
    fmax=18.0,
    cmin=140.0,
    cmax=300.0,
    nc=240,
):
    """
    Invert SPAC coefficients by fitting the J0 model across all ring radii.
    """
    freq_mask = (freqs >= fmin) & (freqs <= fmax)
    fsel = freqs[freq_mask]
    cgrid = np.linspace(cmin, cmax, nc)
    rho_matrix = np.column_stack([rho_obs[float(r)][freq_mask] for r in ring_radii])

    misfit = np.zeros((fsel.size, cgrid.size), dtype=float)
    for i, freq_hz in enumerate(fsel):
        obs = rho_matrix[i]
        for j, phase_velocity in enumerate(cgrid):
            pred = np.array(
                [j0(2.0 * np.pi * freq_hz * radius / phase_velocity) for radius in ring_radii],
                dtype=float,
            )
            misfit[i, j] = np.mean((obs - pred) ** 2)

    raw_pick = cgrid[np.argmin(misfit, axis=1)]
    score = -misfit
    smooth_pick = smooth_curve_pick(score, cgrid, smooth_penalty=20.0)

    return {
        "fgrid": fsel,
        "cgrid": cgrid,
        "misfit": misfit,
        "score": score,
        "c_pick_raw": raw_pick,
        "c_pick": smooth_pick,
        "rho_matrix": rho_matrix,
    }


def predict_spac_from_curve(fgrid, c_pick, ring_radii):
    rho_pred = np.zeros((len(ring_radii), fgrid.size), dtype=float)
    for ir, radius in enumerate(ring_radii):
        rho_pred[ir] = j0(2.0 * np.pi * fgrid * radius / np.maximum(c_pick, 1e-6))
    return rho_pred


def save_geometry_figure(dataset, out_png):
    sensors_xy = dataset["sensors_xy"]
    ring_radii = dataset["ring_radii"]

    plt.figure(figsize=(7, 7))
    for radius in ring_radii:
        circle = plt.Circle((0.0, 0.0), radius, color="0.8", fill=False, lw=1.2)
        plt.gca().add_patch(circle)

    plt.scatter(sensors_xy[0, 0], sensors_xy[0, 1], c="#d62828", s=120, label="Center station")
    plt.scatter(sensors_xy[1:, 0], sensors_xy[1:, 1], c="#1d3557", s=55, label="Ring stations")
    plt.axis("equal")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Circular SPAC array geometry")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def save_record_figure(dataset, out_png, plot_duration_s=40.0):
    t = dataset["t"]
    data = dataset["data"]
    sensor_x = dataset["sensors_xy"][:, 0]
    sensor_y = dataset["sensors_xy"][:, 1]
    order = np.argsort(np.sqrt(sensor_x**2 + sensor_y**2))
    data = data[order]
    tmask = t <= min(plot_duration_s, t[-1])
    data = data[:, tmask]
    t = t[tmask]

    rms = np.sqrt(np.mean(data**2))
    scale = 4.0 * rms + 1e-12

    plt.figure(figsize=(12, 8))
    for i in range(data.shape[0]):
        plt.plot(t, data[i] / scale + i, color="black", lw=0.8)

    plt.xlabel("Time (s)")
    plt.ylabel("Trace index")
    plt.title("Passive circular-array microtremor records")
    plt.ylim(-1.0, data.shape[0])
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def save_spac_coefficients_figure(dataset, out_png):
    freqs = dataset["freqs_spac"]
    ring_radii = dataset["ring_radii"]
    rho_obs = dataset["rho_obs"]
    fgrid = dataset["fgrid"]
    rho_pred = dataset["rho_pred"]

    fig, axes = plt.subplots(len(ring_radii), 1, figsize=(9, 2.6 * len(ring_radii)), sharex=True)
    if len(ring_radii) == 1:
        axes = [axes]

    for ax, radius, pred in zip(axes, ring_radii, rho_pred):
        ax.plot(freqs, rho_obs[float(radius)], lw=1.3, color="#1d3557", label="Observed SPAC")
        ax.plot(fgrid, pred, "--", lw=1.6, color="#d62828", label="J0 fit from picked c(f)")
        ax.set_ylabel(f"rho(r={radius:.0f} m)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")

    axes[-1].set_xlabel("Frequency (Hz)")
    fig.suptitle("SPAC coefficients by ring radius", y=0.995)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def save_spac_image(dataset, out_png):
    fgrid = dataset["fgrid"]
    cgrid = dataset["cgrid"]
    score = dataset["score"]
    c_pick_raw = dataset["c_pick_raw"]
    c_pick = dataset["c_pick"]
    theory_freqs = dataset["theory_freqs"]
    c_true = dataset["c_true"]
    c_true_on_grid = np.interp(fgrid, theory_freqs, c_true)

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
    plt.plot(fgrid, c_pick_raw, ".", ms=3, color="white", alpha=0.55, label="Raw pick")
    plt.plot(fgrid, c_pick, "-", lw=2.0, color="#d62828", label="Smoothed pick")
    plt.plot(fgrid, c_true_on_grid, "--", lw=1.4, color="#90e0ef", label="Theory")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase velocity (m/s)")
    plt.title("SPAC dispersion image")
    plt.colorbar(label="Normalized SPAC fit score")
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
    plt.plot(fgrid, c_pick_raw, ".", ms=4, color="0.70", label="Raw pick")
    plt.plot(fgrid, c_pick, "o", ms=4, color="#d62828", label="Smoothed pick")
    plt.plot(theory_freqs, c_pick_interp, "--", lw=1.8, color="#f77f00", label="Interpolated pick")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase velocity (m/s)")
    plt.title(f"SPAC dispersion curve (relative misfit = {rel_misfit:.4f})")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def write_run_readme(run_dir, dataset, output_files):
    thicknesses = np.asarray(dataset["ground_model"].thicknesses, dtype=float)
    vs = np.asarray(dataset["ground_model"].vs, dtype=float)
    lines = [
        "这个文件夹是一次独立的被动源 SPAC 正演与处理结果。",
        "",
        "说明：这套脚本不是交通定向源，而是按 Aki 假设构造的近似各向同性微动场，",
        "更适合演示圆形台阵的空间自相关法（SPAC）。",
        "",
        "文件说明：",
        f"- {output_files['dataset'].name}: 保存连续记录、SPAC 系数、SPAC 反演结果和模型参数。",
        f"- {output_files['geometry'].name}: 圆形台阵几何图。",
        f"- {output_files['records'].name}: 微动连续记录波形图。",
        f"- {output_files['spac_coeff'].name}: 各半径 SPAC 系数与 J0 拟合对比图。",
        f"- {output_files['spac_image'].name}: SPAC 频散拟合图。",
        f"- {output_files['dispersion_curve'].name}: 理论频散曲线与 SPAC 提取曲线对比图。",
        f"- {output_files['code_dir'].name}/: 保存本次运行对应的代码副本，方便回溯结果。",
        f"- {output_files['main_code'].as_posix()}: 本次运行的主脚本副本。",
        f"- {output_files['support_code'].as_posix()}: 主脚本依赖的本地模型代码副本。",
        "",
        "本次模拟参数：",
        f"- 运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 圆阵半径: {dataset['ring_radii'].tolist()} m",
        f"- 各环台站数: {dataset['ring_counts'].tolist()}",
        f"- 总台站数: {dataset['sensors_xy'].shape[0]}",
        f"- 采样率: {dataset['fs']:.1f} Hz",
        f"- 记录时长: {dataset['duration']:.1f} s",
        f"- SPAC 可靠频带: {dataset['fgrid'][0]:.1f} - {dataset['fgrid'][-1]:.1f} Hz",
        "",
        "五层地质结构：",
        f"- 有限层厚度: {thicknesses.tolist()} m",
        f"- 各层 Vs: {vs.tolist()} m/s",
        "",
        "使用建议：",
        "- 先看 geometry 图确认圆阵布设。",
        "- 再看 records 图确认连续微动记录正常。",
        "- 然后看 spac_coeff 图确认不同半径的 SPAC 系数是否平滑。",
        "- 最后用 dispersion_curve 中的平滑拾取曲线做 SPAC 反演输入。",
    ]
    (run_dir / "README.txt").write_text("\n".join(lines), encoding="utf-8")


def simulate_spac_dataset():
    ground_model = build_five_layer_ground()
    ring_radii = np.array([5.0, 10.0, 15.0], dtype=float)
    ring_counts = np.array([8, 12, 16], dtype=int)
    sensors_xy, ring_map, sensor_names = build_circular_array(ring_radii, ring_counts)

    ambient = simulate_diffuse_ambient_field(
        ground_model,
        sensors_xy,
        fs=100.0,
        duration=180.0,
        n_directions=128,
        max_model_freq_hz=25.0,
        noise_snr_db=22.0,
        seed=20260414,
    )

    freqs_spac, rho_obs, n_segments = estimate_spac_coefficients(
        ambient["data"],
        fs=ambient["fs"],
        ring_radii=ring_radii,
        ring_map=ring_map,
        center_index=0,
        window_length_s=20.0,
        step_s=10.0,
    )

    spac_result = invert_spac_dispersion(
        freqs_spac,
        rho_obs,
        ring_radii=ring_radii,
        fmin=8.0,
        fmax=18.0,
        cmin=140.0,
        cmax=300.0,
        nc=240,
    )

    rho_pred = predict_spac_from_curve(
        spac_result["fgrid"],
        spac_result["c_pick"],
        ring_radii=ring_radii,
    )

    theory_freqs = np.linspace(1.0, 70.0, 70)
    c_true = ground_model.phase_velocity(theory_freqs)

    return {
        "ground_model": ground_model,
        "t": ambient["t"],
        "data": ambient["data"],
        "fs": ambient["fs"],
        "duration": ambient["duration"],
        "sensors_xy": sensors_xy,
        "sensor_names": np.array(sensor_names, dtype=object),
        "ring_radii": ring_radii,
        "ring_counts": ring_counts,
        "freqs_spac": freqs_spac,
        "rho_obs": rho_obs,
        "rho_pred": rho_pred,
        "n_segments": int(n_segments),
        "theory_freqs": theory_freqs,
        "c_true": c_true,
        **spac_result,
    }


def main():
    dataset = simulate_spac_dataset()

    base_dir = Path(__file__).resolve().parent
    run_dir = create_run_output_dir(base_dir)
    code_dir, code_files = copy_code_bundle(
        run_dir,
        [
            Path(__file__),
            base_dir / "traffic_layered_inversion_demo.py",
        ],
    )
    out_npz = run_dir / "spac_passive_source_demo.npz"
    out_geometry = run_dir / "spac_array_geometry.png"
    out_records = run_dir / "spac_passive_records.png"
    out_spac_coeff = run_dir / "spac_coefficients.png"
    out_spac_image = run_dir / "spac_dispersion_image.png"
    out_dispersion_curve = run_dir / "spac_dispersion_curve.png"

    rho_obs_matrix = np.vstack([dataset["rho_obs"][float(r)] for r in dataset["ring_radii"]])

    np.savez(
        out_npz,
        t=dataset["t"],
        data=dataset["data"],
        fs=dataset["fs"],
        duration=dataset["duration"],
        sensors_xy=dataset["sensors_xy"],
        sensor_names=dataset["sensor_names"],
        ring_radii=dataset["ring_radii"],
        ring_counts=dataset["ring_counts"],
        freqs_spac=dataset["freqs_spac"],
        rho_obs=rho_obs_matrix,
        rho_pred=dataset["rho_pred"],
        n_segments=dataset["n_segments"],
        theory_freqs=dataset["theory_freqs"],
        c_true=dataset["c_true"],
        fgrid=dataset["fgrid"],
        cgrid=dataset["cgrid"],
        misfit=dataset["misfit"],
        score=dataset["score"],
        c_pick_raw=dataset["c_pick_raw"],
        c_pick=dataset["c_pick"],
        thicknesses=np.asarray(dataset["ground_model"].thicknesses, dtype=float),
        vs=np.asarray(dataset["ground_model"].vs, dtype=float),
        vp=np.asarray(dataset["ground_model"].vp, dtype=float),
        rho=np.asarray(dataset["ground_model"].rho, dtype=float),
        qs=np.asarray(dataset["ground_model"].qs, dtype=float),
    )

    save_geometry_figure(dataset, out_geometry)
    save_record_figure(dataset, out_records)
    save_spac_coefficients_figure(dataset, out_spac_coeff)
    save_spac_image(dataset, out_spac_image)
    save_dispersion_curve(dataset, out_dispersion_curve)
    write_run_readme(
        run_dir,
        dataset,
        output_files={
            "dataset": out_npz,
            "geometry": out_geometry,
            "records": out_records,
            "spac_coeff": out_spac_coeff,
            "spac_image": out_spac_image,
            "dispersion_curve": out_dispersion_curve,
            "code_dir": code_dir,
            "main_code": code_files[0],
            "support_code": code_files[1],
        },
    )

    c_true_on_grid = np.interp(dataset["fgrid"], dataset["theory_freqs"], dataset["c_true"])
    rel_misfit = np.mean(
        ((dataset["c_pick"] - c_true_on_grid) / np.maximum(c_true_on_grid, 1e-6)) ** 2
    )

    print("========== Passive SPAC model ==========")
    print(dataset["ground_model"].summary())
    print("")
    print(f"Total stations: {dataset['sensors_xy'].shape[0]}")
    print(f"Ring radii: {dataset['ring_radii'].tolist()} m")
    print(f"Ring counts: {dataset['ring_counts'].tolist()}")
    print(f"Record shape: {dataset['data'].shape[0]} channels x {dataset['data'].shape[1]} samples")
    print(f"SPAC windows used: {dataset['n_segments']}")
    print(f"Reliable band: {dataset['fgrid'][0]:.1f} - {dataset['fgrid'][-1]:.1f} Hz")
    print(f"Relative misfit: {rel_misfit:.4f}")
    print(f"Output folder: {run_dir.name}")
    print(f"Saved dataset to: {out_npz.name}")
    print(f"Saved geometry figure to: {out_geometry.name}")
    print(f"Saved record figure to: {out_records.name}")
    print(f"Saved SPAC coefficient figure to: {out_spac_coeff.name}")
    print(f"Saved SPAC image to: {out_spac_image.name}")
    print(f"Saved dispersion curve to: {out_dispersion_curve.name}")
    print(f"Saved code copies to: {code_dir.name}")
    print("Saved description file to: README.txt")


if __name__ == "__main__":
    main()
