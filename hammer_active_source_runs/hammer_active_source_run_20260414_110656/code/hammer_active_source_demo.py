from pathlib import Path
from datetime import datetime
import shutil

import matplotlib.pyplot as plt
import numpy as np

from traffic_layered_inversion_demo import DispersionExtractor, LayeredGroundModel


def make_uniform_array(n_sensors=24, spacing_m=1.0, x0=5.0, y=0.0):
    xs = x0 + spacing_m * np.arange(n_sensors, dtype=float)
    ys = np.full(n_sensors, y, dtype=float)
    return np.column_stack([xs, ys])


def create_run_output_dir(base_dir, run_prefix="hammer_active_source_run"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    runs_dir = base_dir / "hammer_active_source_runs"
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


def hammer_source_spectrum(freqs, center_freq_hz=18.0):
    f = np.asarray(freqs, dtype=float)
    x = f / max(center_freq_hz, 1e-6)
    spec = x**2 * np.exp(-(x**2))
    spec[f <= 0.0] = 0.0
    return spec


class HammerActiveSourceSimulator:
    def __init__(
        self,
        ground_model,
        sensors_xy,
        fs,
        duration,
        source_xy,
        impact_time=0.15,
        z0=0.35,
        spread_exponent=0.55,
        source_gain=2.5e-6,
        source_peak_force=1.0e5,
        noise_snr_db=25.0,
        hammer_center_freq_hz=18.0,
        fmin_model=2.0,
        fmax_model=45.0,
        rng=None,
    ):
        self.ground_model = ground_model
        self.sensors_xy = np.asarray(sensors_xy, dtype=float)
        self.fs = float(fs)
        self.dt = 1.0 / self.fs
        self.duration = float(duration)
        self.source_xy = np.asarray(source_xy, dtype=float)
        self.impact_time = float(impact_time)
        self.z0 = float(z0)
        self.spread_exponent = float(spread_exponent)
        self.source_gain = float(source_gain)
        self.source_peak_force = float(source_peak_force)
        self.noise_snr_db = noise_snr_db
        self.hammer_center_freq_hz = float(hammer_center_freq_hz)
        self.fmin_model = float(fmin_model)
        self.fmax_model = float(fmax_model)
        self.rng = np.random.default_rng() if rng is None else rng

        self.t = np.arange(0.0, self.duration, self.dt)
        self.freqs_fft = np.fft.rfftfreq(self.t.size, d=self.dt)

    def simulate(self):
        ns = self.sensors_xy.shape[0]
        nt = self.t.size
        velocity_clean = np.zeros((ns, nt), dtype=float)

        source_spec = hammer_source_spectrum(
            self.freqs_fft,
            center_freq_hz=self.hammer_center_freq_hz,
        )
        freq_mask = (
            (self.freqs_fft >= self.fmin_model)
            & (self.freqs_fft <= self.fmax_model)
        )
        freqs = self.freqs_fft[freq_mask]
        c_f = self.ground_model.phase_velocity(freqs)
        alpha_f = self.ground_model.attenuation_alpha(freqs)

        for isen, (xs, ys) in enumerate(self.sensors_xy):
            r = np.sqrt(
                (xs - self.source_xy[0]) ** 2
                + (ys - self.source_xy[1]) ** 2
                + self.z0**2
            )
            tau_f = r / np.maximum(c_f, 1e-6)
            geom = 1.0 / np.power(r + 1.0, self.spread_exponent)
            amp = (
                self.source_gain
                * self.source_peak_force
                * geom
                * np.exp(-alpha_f * r)
                * source_spec[freq_mask]
            )

            spec = np.zeros_like(self.freqs_fft, dtype=complex)
            spec[freq_mask] = amp * np.exp(-1j * 2.0 * np.pi * freqs * (self.impact_time + tau_f))
            velocity_clean[isen] = np.fft.irfft(spec, n=nt)

        velocity_noisy = velocity_clean.copy()
        if self.noise_snr_db is not None:
            rms_sig = np.sqrt(np.mean(velocity_clean**2)) + 1e-12
            rms_noise = rms_sig * 10.0 ** (-self.noise_snr_db / 20.0)
            velocity_noisy += rms_noise * self.rng.standard_normal(size=velocity_noisy.shape)

        acceleration_noisy = np.gradient(velocity_noisy, self.dt, axis=1)
        displacement_noisy = np.cumsum(velocity_noisy, axis=1) * self.dt

        return {
            "t": self.t,
            "velocity_clean": velocity_clean,
            "velocity_noisy": velocity_noisy,
            "acceleration_noisy": acceleration_noisy,
            "displacement_noisy": displacement_noisy,
        }


def save_shot_gather_figure(dataset, out_png):
    t = dataset["t"]
    gather = dataset["velocity_noisy"]
    offsets = dataset["offsets"]
    n_traces = gather.shape[0]
    rms = np.sqrt(np.mean(gather**2))
    scale = 3.2 * rms + 1e-12

    plt.figure(figsize=(12, 8))
    for itr in range(n_traces):
        trace = gather[itr] / scale + offsets[itr]
        plt.plot(t, trace, color="black", lw=0.8)

    plt.xlabel("Time (s)")
    plt.ylabel("Offset (m)")
    plt.title("Active hammer shot gather")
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
    plt.title("Active-source dispersion image")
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
    plt.title(f"Active-source dispersion curve (relative misfit = {rel_misfit:.3f})")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def smooth_dispersion_pick(power, cgrid, smooth_penalty=15.0):
    power = np.asarray(power, dtype=float)
    cgrid = np.asarray(cgrid, dtype=float)

    nfreq, nc = power.shape
    score = np.log(power + 1e-12)
    dp = np.empty_like(score)
    prev = np.zeros((nfreq, nc), dtype=int)
    dp[0] = score[0]

    dc = cgrid[:, None] - cgrid[None, :]
    trans_penalty = smooth_penalty * (dc**2) / (max(cgrid[-1] - cgrid[0], 1e-6) ** 2)

    for i in range(1, nfreq):
        candidates = dp[i - 1][:, None] - trans_penalty
        prev[i] = np.argmax(candidates, axis=0)
        dp[i] = score[i] + candidates[prev[i], np.arange(nc)]

    idx = np.zeros(nfreq, dtype=int)
    idx[-1] = np.argmax(dp[-1])
    for i in range(nfreq - 2, -1, -1):
        idx[i] = prev[i + 1, idx[i + 1]]

    return cgrid[idx]


def format_ground_model_lines(model, heading):
    thicknesses = np.asarray(model.thicknesses, dtype=float)
    vs = np.asarray(model.vs, dtype=float)
    lines = [heading]
    for ilay, h in enumerate(thicknesses, start=1):
        lines.append(f"  Layer {ilay}: h={h:.2f} m, Vs={vs[ilay - 1]:.1f} m/s")
    lines.append(f"  Half-space: Vs={vs[-1]:.1f} m/s")
    return lines


class FiveLayerVsInversionEngine:
    def __init__(self, freqs_obs, c_obs):
        self.freqs_obs = np.asarray(freqs_obs, dtype=float)
        self.c_obs = np.asarray(c_obs, dtype=float)

    @staticmethod
    def unpack_params(params):
        params = np.asarray(params, dtype=float)
        thicknesses = params[:4]
        vs = params[4:]
        return thicknesses, vs

    def build_model(self, params):
        thicknesses, vs = self.unpack_params(params)
        return LayeredGroundModel(
            thicknesses=thicknesses.tolist(),
            vs=vs.tolist(),
            rayleigh_factor=0.92,
        )

    def misfit(self, params):
        thicknesses, vs = self.unpack_params(params)
        if np.any(thicknesses <= 0.5):
            return 1e12
        if np.any(vs <= 60.0):
            return 1e12
        if np.any(np.diff(vs) <= 20.0):
            return 1e12

        model = self.build_model(params)
        c_pred = model.phase_velocity(self.freqs_obs)
        rel = ((self.c_obs - c_pred) / np.maximum(self.c_obs, 1e-6)) ** 2
        return float(np.mean(rel))

    def pso(
        self,
        bounds,
        n_particles=48,
        n_iter=120,
        w=0.72,
        c1=1.45,
        c2=1.45,
        seed=20260414,
    ):
        rng = np.random.default_rng(seed)
        dim = len(bounds)
        lb = np.array([b[0] for b in bounds], dtype=float)
        ub = np.array([b[1] for b in bounds], dtype=float)

        x = lb + (ub - lb) * rng.random((n_particles, dim))
        v = 0.10 * (ub - lb) * rng.standard_normal((n_particles, dim))

        pbest = x.copy()
        pbest_val = np.array([self.misfit(xx) for xx in x], dtype=float)
        gbest_idx = np.argmin(pbest_val)
        gbest = pbest[gbest_idx].copy()
        gbest_val = float(pbest_val[gbest_idx])
        history = [gbest_val]

        for _ in range(n_iter):
            r1 = rng.random((n_particles, dim))
            r2 = rng.random((n_particles, dim))
            v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest[None, :] - x)
            x = np.clip(x + v, lb, ub)

            vals = np.array([self.misfit(xx) for xx in x], dtype=float)
            improved = vals < pbest_val
            pbest[improved] = x[improved]
            pbest_val[improved] = vals[improved]

            idx = np.argmin(pbest_val)
            if pbest_val[idx] < gbest_val:
                gbest_val = float(pbest_val[idx])
                gbest = pbest[idx].copy()

            history.append(gbest_val)

        return gbest, gbest_val, np.asarray(history, dtype=float)


def save_inversion_curve(dataset, out_png):
    theory_freqs = dataset["theory_freqs"]
    c_true = dataset["c_true"]
    fgrid = dataset["fgrid"]
    c_pick = dataset["c_pick"]
    c_pick_raw = dataset["c_pick_raw"]
    c_inv = dataset["c_inv"]
    inv_misfit = dataset["inv_misfit"]
    c_pick_interp = np.interp(theory_freqs, fgrid, c_pick)

    plt.figure(figsize=(8, 5))
    plt.plot(theory_freqs, c_true, lw=2.0, color="#1d3557", label="Theoretical c(f)")
    plt.plot(fgrid, c_pick_raw, ".", ms=4, color="0.70", label="Raw peak pick")
    plt.plot(fgrid, c_pick, "o", ms=4, color="#d62828", label="Smoothed pick")
    plt.plot(theory_freqs, c_pick_interp, "--", lw=1.6, color="#f77f00", label="Interpolated pick")
    plt.plot(theory_freqs, c_inv, lw=2.0, color="#2a9d8f", label="Inverted model c(f)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase velocity (m/s)")
    plt.title(f"Hammer-source inversion curve (misfit = {inv_misfit:.4f})")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def save_inversion_profile(dataset, out_png):
    true_model = dataset["ground_model"]
    inv_model = dataset["inv_ground_model"]

    zmax = max(
        35.0,
        1.6 * (
            np.sum(np.asarray(true_model.thicknesses, dtype=float))
            + np.sum(np.asarray(inv_model.thicknesses, dtype=float))
        ),
    )
    z = np.linspace(0.0, zmax, 400)
    true_vs = true_model.vs_profile(z)
    inv_vs = inv_model.vs_profile(z)

    plt.figure(figsize=(5, 7))
    plt.step(true_vs, z, where="post", lw=2.2, color="#1d3557", label="True model")
    plt.step(inv_vs, z, where="post", lw=2.0, color="#d62828", label="Inverted model")
    plt.gca().invert_yaxis()
    plt.xlabel("Vs (m/s)")
    plt.ylabel("Depth (m)")
    plt.title("Hammer-source inverted Vs profile")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def save_pso_convergence(dataset, out_png):
    hist = dataset["pso_history"]
    plt.figure(figsize=(6, 4))
    plt.plot(hist, lw=2.0, color="#d62828")
    plt.xlabel("PSO iteration")
    plt.ylabel("Best misfit")
    plt.title("Hammer-source inversion convergence")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def write_run_readme(run_dir, dataset, output_files):
    thicknesses = np.asarray(dataset["ground_model"].thicknesses, dtype=float)
    vs = np.asarray(dataset["ground_model"].vs, dtype=float)
    lines = [
        "这个文件夹是一次独立的主动源锤击震源正演结果。",
        "",
        "文件说明：",
        f"- {output_files['dataset'].name}: 保存本次模拟的锤击炮集、频散提取结果和模型参数。",
        f"- {output_files['shot_gather'].name}: 主动源锤击炮集波形图。",
        f"- {output_files['dispersion_image'].name}: 主动源频散能量图，包含原始拾取、平滑拾取和理论曲线。",
        f"- {output_files['dispersion_curve'].name}: 理论频散曲线与提取频散曲线对比图。",
        f"- {output_files['code_dir'].name}/: 保存本次运行对应的代码副本，方便回溯结果。",
        f"- {output_files['main_code'].as_posix()}: 本次运行的主脚本副本。",
        f"- {output_files['support_code'].as_posix()}: 主脚本依赖的本地模型与提取代码副本。",
        "",
        "本次模拟参数：",
        f"- 运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 检波器数量: {dataset['sensors_xy'].shape[0]}",
        f"- 检波器间距: {dataset['offsets'][1] - dataset['offsets'][0]:.2f} m",
        f"- 锤击源坐标: {dataset['source_xy'].tolist()}",
        f"- 采样率: {dataset['fs']:.1f} Hz",
        f"- 记录时长: {dataset['duration']:.2f} s",
        f"- 频散频带: {dataset['fgrid'][0]:.1f} - {dataset['fgrid'][-1]:.1f} Hz",
        "",
        "五层地质结构：",
        f"- 有限层厚度: {thicknesses.tolist()} m",
        f"- 各层 Vs: {vs.tolist()} m/s",
        "",
        "使用建议：",
        "- 先看 shot_gather 图确认主动源事件是否清晰。",
        "- 再看 dispersion_image 图中的频散脊和理论曲线是否接近。",
        "- 最后用 dispersion_curve 中的平滑拾取曲线做主动源反演输入。",
    ]
    (run_dir / "README.txt").write_text("\n".join(lines), encoding="utf-8")


def write_clean_run_readme(run_dir, dataset, output_files):
    thicknesses = np.asarray(dataset["ground_model"].thicknesses, dtype=float)
    vs = np.asarray(dataset["ground_model"].vs, dtype=float)
    inv_thicknesses = np.asarray(dataset["inv_ground_model"].thicknesses, dtype=float)
    inv_vs = np.asarray(dataset["inv_ground_model"].vs, dtype=float)
    lines = [
        "这个文件夹是一组独立的主动源锤击数据模拟与反演结果。",
        "",
        "文件说明：",
        f"- {output_files['dataset'].name}: 保存本次炮集、频散提取结果、反演结果和模型参数。",
        f"- {output_files['shot_gather'].name}: 主动源锤击炮集波形图。",
        f"- {output_files['dispersion_image'].name}: 主动源频散能量图，包含原始拾取、平滑拾取和理论曲线。",
        f"- {output_files['dispersion_curve'].name}: 理论频散曲线与拾取频散曲线对比图。",
        f"- {output_files['inversion_curve'].name}: 理论频散曲线、拾取曲线与反演曲线对比图。",
        f"- {output_files['inversion_profile'].name}: 真实 Vs 剖面与反演 Vs 剖面对比图。",
        f"- {output_files['convergence'].name}: PSO 反演收敛曲线。",
        f"- {output_files['code_dir'].name}/: 保存本次运行对应的代码副本，便于结果回溯。",
        f"- {output_files['main_code'].as_posix()}: 本次运行的主脚本副本。",
        f"- {output_files['support_code'].as_posix()}: 主脚本依赖的本地模型与频散提取代码副本。",
        "",
        "本次模拟参数：",
        f"- 运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 检波器数量: {dataset['sensors_xy'].shape[0]}",
        f"- 检波器间距: {dataset['offsets'][1] - dataset['offsets'][0]:.2f} m",
        f"- 锤击源坐标: {dataset['source_xy'].tolist()}",
        f"- 采样率: {dataset['fs']:.1f} Hz",
        f"- 记录时长: {dataset['duration']:.2f} s",
        f"- 频散频带: {dataset['fgrid'][0]:.1f} - {dataset['fgrid'][-1]:.1f} Hz",
        f"- 反演误差: {dataset['inv_misfit']:.6f}",
        "",
        "五层地质结构真值：",
        f"- 有限层厚度: {thicknesses.tolist()} m",
        f"- 各层 Vs: {vs.tolist()} m/s",
        "",
        "反演结果：",
        f"- 反演有限层厚度: {inv_thicknesses.tolist()} m",
        f"- 反演各层 Vs: {inv_vs.tolist()} m/s",
        "",
        "使用建议：",
        "- 先看 shot_gather 图确认主动源事件是否清晰。",
        "- 再看 dispersion_image 判断能量脊与理论曲线是否接近。",
        "- 然后看 inversion_curve 和 inversion_profile 判断反演结果是否合理。",
        "- 最后结合 convergence 图确认优化是否已经稳定收敛。",
    ]
    (run_dir / "README.txt").write_text("\n".join(lines), encoding="utf-8")


def simulate_hammer_active_dataset():
    rng = np.random.default_rng(20260414)

    ground_model = build_five_layer_ground()
    freqs_theory = np.linspace(3.0, 45.0, 80)
    c_true = ground_model.phase_velocity(freqs_theory)

    fs = 500.0
    duration = 2.5
    sensors_xy = make_uniform_array(
        n_sensors=24,
        spacing_m=1.0,
        x0=5.0,
        y=0.0,
    )
    source_xy = np.array([0.0, 0.0], dtype=float)
    offsets = sensors_xy[:, 0] - source_xy[0]

    simulator = HammerActiveSourceSimulator(
        ground_model=ground_model,
        sensors_xy=sensors_xy,
        fs=fs,
        duration=duration,
        source_xy=source_xy,
        impact_time=0.15,
        z0=0.35,
        spread_exponent=0.55,
        source_gain=2.5e-6,
        source_peak_force=1.0e5,
        noise_snr_db=26.0,
        hammer_center_freq_hz=18.0,
        fmin_model=3.0,
        fmax_model=45.0,
        rng=rng,
    )
    result = simulator.simulate()

    extractor = DispersionExtractor(sensors_xy=sensors_xy, fs=fs)
    fgrid, cgrid, power, c_pick_raw = extractor.beam_scan(
        result["velocity_noisy"],
        fmin=6.0,
        fmax=35.0,
        cmin=120.0,
        cmax=420.0,
        nfreq=60,
        nc=220,
    )
    c_pick = smooth_dispersion_pick(power, cgrid, smooth_penalty=15.0)
    inv = FiveLayerVsInversionEngine(freqs_obs=fgrid, c_obs=c_pick)
    bounds = [
        (1.0, 4.5),
        (1.5, 5.5),
        (3.0, 7.5),
        (5.0, 12.0),
        (100.0, 180.0),
        (150.0, 240.0),
        (220.0, 330.0),
        (300.0, 450.0),
        (420.0, 650.0),
    ]
    best_pso, mis_pso, hist = inv.pso(
        bounds=bounds,
        n_particles=54,
        n_iter=140,
        seed=20260414,
    )
    inv_ground_model = inv.build_model(best_pso)
    c_inv = inv_ground_model.phase_velocity(freqs_theory)

    return {
        "ground_model": ground_model,
        "t": result["t"],
        "velocity_clean": result["velocity_clean"],
        "velocity_noisy": result["velocity_noisy"],
        "acceleration_noisy": result["acceleration_noisy"],
        "displacement_noisy": result["displacement_noisy"],
        "sensors_xy": sensors_xy,
        "source_xy": source_xy,
        "offsets": offsets,
        "fs": float(fs),
        "duration": float(duration),
        "theory_freqs": freqs_theory,
        "c_true": c_true,
        "fgrid": fgrid,
        "cgrid": cgrid,
        "power": power,
        "c_pick_raw": c_pick_raw,
        "c_pick": c_pick,
        "inv_params": best_pso,
        "inv_misfit": float(mis_pso),
        "pso_history": hist,
        "inv_ground_model": inv_ground_model,
        "c_inv": c_inv,
    }


def main():
    dataset = simulate_hammer_active_dataset()

    base_dir = Path(__file__).resolve().parent
    run_dir = create_run_output_dir(base_dir)
    code_dir, code_files = copy_code_bundle(
        run_dir,
        [
            Path(__file__),
            base_dir / "traffic_layered_inversion_demo.py",
        ],
    )
    out_npz = run_dir / "hammer_active_source_demo.npz"
    out_shot_gather = run_dir / "hammer_active_shot_gather.png"
    out_dispersion_image = run_dir / "hammer_active_dispersion_image.png"
    out_dispersion_curve = run_dir / "hammer_active_dispersion_curve.png"
    out_inversion_curve = run_dir / "hammer_active_inversion_curve.png"
    out_inversion_profile = run_dir / "hammer_active_inverted_vs_profile.png"
    out_convergence = run_dir / "hammer_active_pso_convergence.png"

    np.savez(
        out_npz,
        t=dataset["t"],
        velocity_clean=dataset["velocity_clean"],
        velocity_noisy=dataset["velocity_noisy"],
        acceleration_noisy=dataset["acceleration_noisy"],
        displacement_noisy=dataset["displacement_noisy"],
        sensors_xy=dataset["sensors_xy"],
        source_xy=dataset["source_xy"],
        offsets=dataset["offsets"],
        fs=dataset["fs"],
        duration=dataset["duration"],
        theory_freqs=dataset["theory_freqs"],
        c_true=dataset["c_true"],
        fgrid=dataset["fgrid"],
        cgrid=dataset["cgrid"],
        power=dataset["power"],
        c_pick_raw=dataset["c_pick_raw"],
        c_pick=dataset["c_pick"],
        c_inv=dataset["c_inv"],
        inv_params=dataset["inv_params"],
        inv_misfit=dataset["inv_misfit"],
        pso_history=dataset["pso_history"],
        thicknesses=np.asarray(dataset["ground_model"].thicknesses, dtype=float),
        vs=np.asarray(dataset["ground_model"].vs, dtype=float),
        vp=np.asarray(dataset["ground_model"].vp, dtype=float),
        rho=np.asarray(dataset["ground_model"].rho, dtype=float),
        qs=np.asarray(dataset["ground_model"].qs, dtype=float),
        inv_thicknesses=np.asarray(dataset["inv_ground_model"].thicknesses, dtype=float),
        inv_vs=np.asarray(dataset["inv_ground_model"].vs, dtype=float),
    )

    save_shot_gather_figure(dataset, out_shot_gather)
    save_dispersion_image(dataset, out_dispersion_image)
    save_dispersion_curve(dataset, out_dispersion_curve)
    save_inversion_curve(dataset, out_inversion_curve)
    save_inversion_profile(dataset, out_inversion_profile)
    save_pso_convergence(dataset, out_convergence)
    write_clean_run_readme(
        run_dir,
        dataset,
        output_files={
            "dataset": out_npz,
            "shot_gather": out_shot_gather,
            "dispersion_image": out_dispersion_image,
            "dispersion_curve": out_dispersion_curve,
            "inversion_curve": out_inversion_curve,
            "inversion_profile": out_inversion_profile,
            "convergence": out_convergence,
            "code_dir": code_dir,
            "main_code": code_files[0],
            "support_code": code_files[1],
        },
    )

    print("========== Active hammer source model ==========")
    for line in format_ground_model_lines(dataset["ground_model"], "True model:"):
        print(line)
    print("")
    print(f"Array shape: {dataset['velocity_noisy'].shape[0]} traces x {dataset['velocity_noisy'].shape[1]} samples")
    print(f"Receiver spacing: {dataset['offsets'][1] - dataset['offsets'][0]:.2f} m")
    print(f"Source location: x={dataset['source_xy'][0]:.2f} m, y={dataset['source_xy'][1]:.2f} m")
    print(f"Dispersion band: {dataset['fgrid'][0]:.1f} - {dataset['fgrid'][-1]:.1f} Hz")
    print(f"Inversion misfit: {dataset['inv_misfit']:.6f}")
    for line in format_ground_model_lines(dataset["inv_ground_model"], "Inverted model:"):
        print(line)
    print(f"Output folder: {run_dir.name}")
    print(f"Saved dataset to: {out_npz.name}")
    print(f"Saved shot gather to: {out_shot_gather.name}")
    print(f"Saved dispersion image to: {out_dispersion_image.name}")
    print(f"Saved dispersion curve to: {out_dispersion_curve.name}")
    print(f"Saved inversion curve to: {out_inversion_curve.name}")
    print(f"Saved inversion profile to: {out_inversion_profile.name}")
    print(f"Saved convergence figure to: {out_convergence.name}")
    print(f"Saved code copies to: {code_dir.name}")
    print("Saved description file to: README.txt")


if __name__ == "__main__":
    main()
