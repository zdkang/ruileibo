
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass


# ============================================================
# 1. 分层地质模型：用“频率相关有效 Vs”近似 Rayleigh 相速度
# ============================================================
class LayeredGroundModel:
    """
    工程近似版的 1D 水平分层地质模型。
    说明：
    - 这不是严格的 Haskell-Thomson 精确色散根搜索；
    - 而是用“不同频率对应不同探测深度”的思想，构造 c_R(f)；
    - 适合做：数据集生成、算法流程验证、简单反演框架。
    """

    def __init__(self, thicknesses, vs, vp=None, rho=None, qs=None, rayleigh_factor=0.92):
        """
        thicknesses: 前 N-1 层厚度（最后一层默认为半空间）
        vs: N 层 S 波速度，长度 = len(thicknesses) + 1
        vp: N 层 P 波速度，可不给，默认按 vp/vs=1.9
        rho: N 层密度，可不给，默认经验赋值
        qs: N 层 Qs，可不给，默认 30~80 的经验值
        """
        self.thicknesses = np.asarray(thicknesses, dtype=float)
        self.vs = np.asarray(vs, dtype=float)
        self.n_layers = len(self.vs)

        if len(self.thicknesses) != self.n_layers - 1:
            raise ValueError("thicknesses 长度必须等于 len(vs)-1（最后一层为半空间）")

        if vp is None:
            self.vp = 1.9 * self.vs
        else:
            self.vp = np.asarray(vp, dtype=float)

        if rho is None:
            # 简单经验关系：随 Vs 增大而略增
            self.rho = 1700.0 + 0.25 * self.vs
        else:
            self.rho = np.asarray(rho, dtype=float)

        if qs is None:
            self.qs = np.clip(20.0 + 0.08 * self.vs, 20.0, 120.0)
        else:
            self.qs = np.asarray(qs, dtype=float)

        self.rayleigh_factor = float(rayleigh_factor)

        if not (len(self.vp) == len(self.rho) == len(self.qs) == self.n_layers):
            raise ValueError("vp / rho / qs 长度必须与 vs 相同")

    def layer_boundaries(self):
        """返回每层顶部/底部深度"""
        tops = np.zeros(self.n_layers)
        bottoms = np.zeros(self.n_layers)
        z = 0.0
        for i in range(self.n_layers - 1):
            tops[i] = z
            z += self.thicknesses[i]
            bottoms[i] = z
        tops[-1] = z
        bottoms[-1] = np.inf
        return tops, bottoms

    def depth_grid(self, zmax=None, dz=0.25):
        if zmax is None:
            zmax = max(60.0, 4.0 * np.sum(self.thicknesses) + 20.0)
        z = np.arange(0.0, zmax + dz, dz)
        return z

    def vs_profile(self, z):
        z = np.asarray(z, dtype=float)
        tops, bottoms = self.layer_boundaries()
        out = np.zeros_like(z, dtype=float)
        for i in range(self.n_layers):
            mask = (z >= tops[i]) & (z < bottoms[i])
            out[mask] = self.vs[i]
        out[z >= tops[-1]] = self.vs[-1]
        return out

    def qs_profile(self, z):
        z = np.asarray(z, dtype=float)
        tops, bottoms = self.layer_boundaries()
        out = np.zeros_like(z, dtype=float)
        for i in range(self.n_layers):
            mask = (z >= tops[i]) & (z < bottoms[i])
            out[mask] = self.qs[i]
        out[z >= tops[-1]] = self.qs[-1]
        return out

    def effective_vs(self, f, n_iter=6, depth_factor=0.6):
        """
        频率 f 对应的有效 Vs。
        用指数型深度权重模拟表面波对不同深度的敏感性。
        """
        f = float(f)
        if f <= 0:
            return self.vs[-1]

        z = self.depth_grid()
        vsz = self.vs_profile(z)

        # 初值：浅层速度
        c = self.rayleigh_factor * self.vs[0]

        for _ in range(n_iter):
            wavelength = max(c / f, 0.5)
            delta = max(depth_factor * wavelength, 0.5)
            w = np.exp(-z / delta)
            w /= (w.sum() + 1e-12)

            # 用慢度平均更稳
            slow_eff = np.sum(w / np.maximum(vsz, 1e-6))
            vs_eff = 1.0 / np.maximum(slow_eff, 1e-12)
            c = self.rayleigh_factor * vs_eff

        return c

    def phase_velocity(self, freqs):
        freqs = np.asarray(freqs, dtype=float)
        c = np.array([self.effective_vs(f) for f in freqs], dtype=float)
        return c

    def attenuation_alpha(self, freqs):
        """
        返回频率相关衰减系数 alpha(f), 单位约 1/m
        用 Qs_eff 构造一个工程近似。
        """
        freqs = np.asarray(freqs, dtype=float)
        z = self.depth_grid()
        qsz = self.qs_profile(z)
        vsz = self.vs_profile(z)

        alphas = np.zeros_like(freqs, dtype=float)
        for i, f in enumerate(freqs):
            c = self.effective_vs(f)
            wavelength = max(c / max(f, 1e-6), 0.5)
            delta = max(0.6 * wavelength, 0.5)
            w = np.exp(-z / delta)
            w /= (w.sum() + 1e-12)

            qs_eff = np.sum(w * qsz)
            vs_eff = 1.0 / np.sum(w / np.maximum(vsz, 1e-6))
            # 一个温和的近似衰减关系，避免过强
            alphas[i] = np.pi * f / (max(qs_eff, 10.0) * max(vs_eff, 20.0))
        return alphas

    def summary(self):
        lines = []
        for i in range(self.n_layers):
            if i < self.n_layers - 1:
                lines.append(f"层{i+1}: h={self.thicknesses[i]:.2f} m, Vs={self.vs[i]:.1f} m/s")
            else:
                lines.append(f"半空间: Vs={self.vs[i]:.1f} m/s")
        return "\n".join(lines)


# ============================================================
# 2. 车辆移动源
# ============================================================
@dataclass
class Vehicle:
    vid: int
    lane_y: float
    spawn_time: float
    speed: float                 # m/s
    axle_offsets: np.ndarray     # 例 [0.0, -2.8] or [0.0, -3.5, -5.0]
    axle_loads_n: np.ndarray     # 各轴静载 N
    rough_amp: np.ndarray        # 每个空间谐波的幅值
    rough_lambda: np.ndarray     # 空间波长 m
    rough_phase: np.ndarray      # 相位

    def harmonic_freqs(self):
        return np.abs(self.speed / np.maximum(self.rough_lambda, 1e-6))


class TrafficSourceSimulator:
    def __init__(self, lane_positions, flow_rates, rng=None):
        self.lane_positions = np.asarray(lane_positions, dtype=float)
        self.flow_rates = np.asarray(flow_rates, dtype=float)
        self.rng = np.random.default_rng() if rng is None else rng

        if len(self.lane_positions) != len(self.flow_rates):
            raise ValueError("lane_positions 与 flow_rates 长度必须一致")

        self.catalog = [
            dict(name="car",   prob=0.45, speed=(18, 30), mass_t=(1.4, 2.5), axle_offsets=[0, -2.7], axle_fracs=[0.55, 0.45]),
            dict(name="bus",   prob=0.20, speed=(10, 20), mass_t=(10, 16), axle_offsets=[0, -6.2], axle_fracs=[0.35, 0.65]),
            dict(name="truck", prob=0.35, speed=(10, 22), mass_t=(18, 35), axle_offsets=[0, -3.8, -5.4], axle_fracs=[0.25, 0.35, 0.40]),
        ]
        p = np.array([c["prob"] for c in self.catalog], dtype=float)
        self.catalog_prob = p / p.sum()

    def _sample_vehicle(self, vid, lane_y, spawn_time):
        spec = self.rng.choice(self.catalog, p=self.catalog_prob)
        speed = self.rng.uniform(*spec["speed"])
        mass_kg = 1000.0 * self.rng.uniform(*spec["mass_t"])
        axle_offsets = np.asarray(spec["axle_offsets"], dtype=float)
        axle_fracs = np.asarray(spec["axle_fracs"], dtype=float)
        axle_fracs = axle_fracs / axle_fracs.sum()
        axle_loads_n = mass_kg * 9.81 * axle_fracs * self.rng.uniform(0.95, 1.05, size=axle_fracs.shape)

        n_harm = 6
        rough_lambda = self.rng.uniform(1.5, 12.0, size=n_harm)
        rough_amp = self.rng.uniform(0.15, 0.7, size=n_harm) * np.linspace(1.0, 0.3, n_harm)
        rough_phase = self.rng.uniform(0.0, 2*np.pi, size=n_harm)

        return Vehicle(
            vid=vid,
            lane_y=lane_y,
            spawn_time=spawn_time,
            speed=speed,
            axle_offsets=axle_offsets,
            axle_loads_n=axle_loads_n,
            rough_amp=rough_amp,
            rough_lambda=rough_lambda,
            rough_phase=rough_phase,
        )

    def generate_vehicles(self, duration):
        vehicles = []
        vid = 0
        for lane_y, rate in zip(self.lane_positions, self.flow_rates):
            if rate <= 0:
                continue
            t = 0.0
            while True:
                t += self.rng.exponential(1.0 / rate)
                if t >= duration:
                    break
                vehicles.append(self._sample_vehicle(vid, lane_y, t))
                vid += 1

        vehicles.sort(key=lambda v: v.spawn_time)
        return vehicles


# ============================================================
# 3. 阵列记录合成
# ============================================================
class SurfaceWaveArraySimulator:
    """
    用“车辆多轴 + 分层频散 + 经验衰减”生成阵列记录。
    """
    def __init__(
        self,
        ground_model,
        sensors_xy,
        fs,
        duration,
        road_length,
        z0=0.4,
        spread_exponent=0.55,
        global_gain=1.5e-6,
        edge_taper=1.0,
        noise_snr_db=15.0,
        rng=None
    ):
        self.ground_model = ground_model
        self.sensors_xy = np.asarray(sensors_xy, dtype=float)
        self.fs = float(fs)
        self.dt = 1.0 / self.fs
        self.duration = float(duration)
        self.road_length = float(road_length)
        self.z0 = float(z0)
        self.spread_exponent = float(spread_exponent)
        self.global_gain = float(global_gain)
        self.edge_taper = float(edge_taper)
        self.noise_snr_db = noise_snr_db
        self.rng = np.random.default_rng() if rng is None else rng

        self.t = np.arange(0.0, self.duration, self.dt)
        self.nt = len(self.t)

    @staticmethod
    def _soft_window(x, x0, x1, edge):
        x = np.asarray(x, dtype=float)
        w = np.zeros_like(x)
        inside = (x >= x0) & (x <= x1)
        w[inside] = 1.0

        if edge > 0:
            left = (x >= x0) & (x < x0 + edge)
            if np.any(left):
                s = (x[left] - x0) / edge
                w[left] = 0.5 * (1.0 - np.cos(np.pi * s))

            right = (x > x1 - edge) & (x <= x1)
            if np.any(right):
                s = (x1 - x[right]) / edge
                w[right] = 0.5 * (1.0 - np.cos(np.pi * s))
        return w

    def simulate(self, vehicles):
        ns = self.sensors_xy.shape[0]
        data = np.zeros((ns, self.nt), dtype=float)

        # 逐车、逐轴、逐谐波、逐传感器叠加
        for veh in vehicles:
            freqs = veh.harmonic_freqs()
            c_f = self.ground_model.phase_velocity(freqs)
            alpha_f = self.ground_model.attenuation_alpha(freqs)

            for axle_offset, axle_load in zip(veh.axle_offsets, veh.axle_loads_n):
                x_src = veh.speed * (self.t - veh.spawn_time) + axle_offset
                gate = self._soft_window(x_src, 0.0, self.road_length, self.edge_taper)

                for isen, (xs, ys) in enumerate(self.sensors_xy):
                    r = np.sqrt((x_src - xs)**2 + (veh.lane_y - ys)**2 + self.z0**2)
                    geom = 1.0 / np.power(r + 1.0, self.spread_exponent)

                    sig = np.zeros_like(self.t)
                    for a, lam, ph, f, c, alpha in zip(
                        veh.rough_amp, veh.rough_lambda, veh.rough_phase, freqs, c_f, alpha_f
                    ):
                        tau = r / np.maximum(c, 1e-6)
                        # 车辆前进 + 空间粗糙度映射成时间域窄带激励
                        # 相位中保留传播时延，体现色散
                        sig += a * np.sin(2*np.pi*f*(self.t - tau) + ph)

                    data[isen] += self.global_gain * axle_load * geom * np.exp(-alpha * r) * gate * sig

        clean = data.copy()

        # 加噪
        if self.noise_snr_db is not None:
            rms_sig = np.sqrt(np.mean(clean**2)) + 1e-12
            rms_noise = rms_sig * 10**(-self.noise_snr_db / 20.0)
            data += rms_noise * self.rng.standard_normal(size=data.shape)

            # 少量共模干扰
            common = self.rng.standard_normal(self.nt)
            kernel = np.ones(31, dtype=float) / 31.0
            common = np.convolve(common, kernel, mode="same")
            common = common / (np.std(common) + 1e-12)
            data += 0.35 * rms_noise * common[None, :]

        velocity = data
        acceleration = np.gradient(velocity, self.dt, axis=1)
        displacement = np.cumsum(velocity, axis=1) * self.dt

        return {
            "t": self.t,
            "velocity_clean": clean,
            "velocity_noisy": velocity,
            "acceleration_noisy": acceleration,
            "displacement_noisy": displacement,
        }


# ============================================================
# 4. 色散提取（简化版 beamforming / slant-stack）
# ============================================================
class DispersionExtractor:
    def __init__(self, sensors_xy, fs):
        self.sensors_xy = np.asarray(sensors_xy, dtype=float)
        self.x = self.sensors_xy[:, 0]
        self.fs = float(fs)

    def beam_scan(self, data, fmin=3.0, fmax=35.0, cmin=60.0, cmax=500.0, nfreq=60, nc=180):
        """
        对线阵做简单相速度扫描：
        P(f, c) = |sum_i U_i(f) exp(+j k x_i)|^2
        这里默认主传播方向近似沿阵列 x 方向。
        """
        nchan, nt = data.shape
        freqs_fft = np.fft.rfftfreq(nt, d=1.0/self.fs)
        spec = np.fft.rfft(data, axis=1)

        fgrid = np.linspace(fmin, fmax, nfreq)
        cgrid = np.linspace(cmin, cmax, nc)
        power = np.zeros((nfreq, nc), dtype=float)

        for i, f in enumerate(fgrid):
            idx = np.argmin(np.abs(freqs_fft - f))
            U = spec[:, idx]
            for j, c in enumerate(cgrid):
                k = 2.0 * np.pi * f / c
                steering = np.exp(1j * k * self.x)
                beam = np.abs(np.sum(U * steering))**2 / (nchan**2)
                power[i, j] = beam.real

        # 逐频率拾取峰值相速度
        picks = cgrid[np.argmax(power, axis=1)]
        return fgrid, cgrid, power, picks


# ============================================================
# 5. 反演：网格搜索 + PSO（以两层+半空间为例）
# ============================================================
class VsInversionEngine:
    """
    为了保持代码可运行、易扩展，这里先做：
    模型 = [h1, Vs1, Vs2]
    即：第一层厚度 h1，第二层厚度固定为半空间之上无限延拓的“层2/半空间”
    若你要三层，也可以照这个类再扩一层参数。
    """

    def __init__(self, freqs_obs, c_obs):
        self.freqs_obs = np.asarray(freqs_obs, dtype=float)
        self.c_obs = np.asarray(c_obs, dtype=float)

    def misfit(self, params):
        h1, vs1, vs2 = params
        if not (1.0 <= h1 <= 30.0 and 50.0 <= vs1 <= 500.0 and 80.0 <= vs2 <= 1200.0 and vs2 > vs1):
            return 1e12

        model = LayeredGroundModel(
            thicknesses=[h1],
            vs=[vs1, vs2]
        )
        c_pred = model.phase_velocity(self.freqs_obs)
        # 相对误差更稳
        return np.mean(((self.c_obs - c_pred) / np.maximum(self.c_obs, 1e-6))**2)

    def grid_search(self, h1_grid, vs1_grid, vs2_grid):
        best = None
        best_mis = np.inf

        for h1 in h1_grid:
            for vs1 in vs1_grid:
                for vs2 in vs2_grid:
                    m = self.misfit([h1, vs1, vs2])
                    if m < best_mis:
                        best_mis = m
                        best = np.array([h1, vs1, vs2], dtype=float)

        return best, best_mis

    def pso(
        self,
        bounds=((2.0, 20.0), (80.0, 350.0), (180.0, 900.0)),
        n_particles=40,
        n_iter=60,
        w=0.72,
        c1=1.45,
        c2=1.45,
        seed=1234
    ):
        rng = np.random.default_rng(seed)
        dim = 3
        lb = np.array([b[0] for b in bounds], dtype=float)
        ub = np.array([b[1] for b in bounds], dtype=float)

        x = lb + (ub - lb) * rng.random((n_particles, dim))
        v = 0.1 * (ub - lb) * rng.standard_normal((n_particles, dim))

        pbest = x.copy()
        pbest_val = np.array([self.misfit(xx) for xx in x])
        gbest_idx = np.argmin(pbest_val)
        gbest = pbest[gbest_idx].copy()
        gbest_val = pbest_val[gbest_idx]

        history = [gbest_val]

        for _ in range(n_iter):
            r1 = rng.random((n_particles, dim))
            r2 = rng.random((n_particles, dim))
            v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest[None, :] - x)
            x = x + v
            x = np.clip(x, lb, ub)

            vals = np.array([self.misfit(xx) for xx in x])

            improved = vals < pbest_val
            pbest[improved] = x[improved]
            pbest_val[improved] = vals[improved]

            idx = np.argmin(pbest_val)
            if pbest_val[idx] < gbest_val:
                gbest_val = pbest_val[idx]
                gbest = pbest[idx].copy()

            history.append(gbest_val)

        return gbest, gbest_val, np.array(history)


# ============================================================
# 6. 工具函数
# ============================================================
def make_linear_array(n_sensors=24, x0=10.0, x1=100.0, y=8.0):
    xs = np.linspace(x0, x1, n_sensors)
    ys = np.full_like(xs, y, dtype=float)
    return np.column_stack([xs, ys])


def plot_ground_model(model):
    z = model.depth_grid(zmax=max(40.0, 2.5*np.sum(model.thicknesses)+25.0), dz=0.1)
    vs = model.vs_profile(z)

    plt.figure(figsize=(4, 6))
    plt.step(vs, z, where="post")
    plt.gca().invert_yaxis()
    plt.xlabel("Vs (m/s)")
    plt.ylabel("Depth (m)")
    plt.title("Layered Ground Model")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()


def plot_dispersion(freqs, c_true, c_pick=None, c_inv=None):
    plt.figure(figsize=(7, 5))
    plt.plot(freqs, c_true, lw=2.0, label="True theoretical c(f)")
    if c_pick is not None:
        plt.plot(freqs, c_pick, "o", ms=4, label="Picked from records")
    if c_inv is not None:
        plt.plot(freqs, c_inv, "--", lw=2.0, label="Inverted model c(f)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase velocity (m/s)")
    plt.title("Dispersion Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()


def plot_record_image(t, data, title):
    plt.figure(figsize=(11, 5))
    plt.imshow(
        data,
        aspect="auto",
        origin="lower",
        extent=[t[0], t[-1], 0, data.shape[0]-1]
    )
    plt.xlabel("Time (s)")
    plt.ylabel("Channel")
    plt.title(title)
    plt.colorbar(label="Amplitude")
    plt.tight_layout()


def plot_dispersion_image(fgrid, cgrid, power, picks=None):
    plt.figure(figsize=(8, 5))
    plt.imshow(
        power.T,
        aspect="auto",
        origin="lower",
        extent=[fgrid[0], fgrid[-1], cgrid[0], cgrid[-1]]
    )
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Phase velocity (m/s)")
    plt.title("Dispersion Image (Beam Scan)")
    plt.colorbar(label="Beam power")
    if picks is not None:
        plt.plot(fgrid, picks, "w.", ms=4)
    plt.tight_layout()


# ============================================================
# 7. 主程序示例
# ============================================================
if __name__ == "__main__":
    rng = np.random.default_rng(20260408)

    # ------------------------
    # A. 构造“真实地层”
    # ------------------------
    true_ground = LayeredGroundModel(
        thicknesses=[6.0],     # 第一层厚度 6m，下面是半空间
        vs=[180.0, 420.0],     # 软覆盖层 + 较硬基底
    )

    # 用于理论色散展示
    freqs_theory = np.linspace(1.0, 70.0, 70)
    c_true = true_ground.phase_velocity(freqs_theory)

    # ------------------------
    # B. 车辆与阵列
    # ------------------------
    road_length = 120.0
    duration = 30.0
    fs = 200.0
    lane_positions = [-3.5, 0.0, 3.5]
    flow_rates = [0.06, 0.12, 0.06]

    sensors_xy = make_linear_array(
        n_sensors=24,
        x0=12.0,
        x1=102.0,
        y=8.0
    )

    traffic = TrafficSourceSimulator(
        lane_positions=lane_positions,
        flow_rates=flow_rates,
        rng=rng
    )
    vehicles = traffic.generate_vehicles(duration)

    sim = SurfaceWaveArraySimulator(
        ground_model=true_ground,
        sensors_xy=sensors_xy,
        fs=fs,
        duration=duration,
        road_length=road_length,
        z0=0.35,
        spread_exponent=0.55,
        global_gain=1.2e-6,
        edge_taper=1.2,
        noise_snr_db=12.0,
        rng=rng
    )

    result = sim.simulate(vehicles)
    t = result["t"]
    vel = result["velocity_noisy"]

    # ------------------------
    # C. 从阵列记录提取“观测色散”
    # ------------------------
    extractor = DispersionExtractor(sensors_xy=sensors_xy, fs=fs)
    fgrid, cgrid, power, c_pick = extractor.beam_scan(
        vel,
        fmin=1.0,
        fmax=70.0,
        cmin=80.0,
        cmax=650.0,
        nfreq=60,
        nc=220
    )

    # ------------------------
    # D. 反演：先网格搜索，再 PSO 精修
    # ------------------------
    inv = VsInversionEngine(freqs_obs=fgrid, c_obs=c_pick)

    best_grid, mis_grid = inv.grid_search(
        h1_grid=np.linspace(2.0, 14.0, 25),
        vs1_grid=np.linspace(100.0, 300.0, 41),
        vs2_grid=np.linspace(250.0, 700.0, 46),
    )

    best_pso, mis_pso, hist = inv.pso(
        bounds=((2.0, 14.0), (100.0, 320.0), (220.0, 750.0)),
        n_particles=36,
        n_iter=150,
        seed=2026
    )

    inv_ground = LayeredGroundModel(
        thicknesses=[best_pso[0]],
        vs=[best_pso[1], best_pso[2]]
    )
    c_inv = inv_ground.phase_velocity(freqs_theory)

    print("========== 真实地层 ==========")
    print(true_ground.summary())
    print("\n========== 网格搜索结果 ==========")
    print(f"h1={best_grid[0]:.2f} m, Vs1={best_grid[1]:.1f} m/s, Vs2={best_grid[2]:.1f} m/s, misfit={mis_grid:.6f}")
    print("\n========== PSO 结果 ==========")
    print(f"h1={best_pso[0]:.2f} m, Vs1={best_pso[1]:.1f} m/s, Vs2={best_pso[2]:.1f} m/s, misfit={mis_pso:.6f}")
    print("\n========== 反演地层 ==========")
    print(inv_ground.summary())

    # ------------------------
    # E. 保存
    # ------------------------
    np.savez(
        "traffic_layered_inversion_demo.npz",
        t=t,
        velocity_noisy=vel,
        sensors_xy=sensors_xy,
        fgrid=fgrid,
        c_pick=c_pick,
        best_grid=best_grid,
        best_pso=best_pso,
        theory_freqs=freqs_theory,
        c_true=c_true,
        c_inv=c_inv,
    )

    # ------------------------
    # F. 可视化
    # ------------------------
    plot_ground_model(true_ground)
    plot_record_image(t, vel, "Array Records (Velocity, Noisy)")
    plot_dispersion_image(fgrid, cgrid, power, picks=c_pick)
    plot_dispersion(freqs_theory, c_true, c_pick=np.interp(freqs_theory, fgrid, c_pick), c_inv=c_inv)

    plt.figure(figsize=(6, 4))
    plt.plot(hist, lw=2.0)
    plt.xlabel("PSO iteration")
    plt.ylabel("Best misfit")
    plt.title("PSO convergence")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.show()
