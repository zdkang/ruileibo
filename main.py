import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

G = 9.81


# =========================
# 1. 车辆对象
# =========================
@dataclass
class Vehicle:
    vid: int
    name: str
    lane_y: float
    spawn_time: float
    speed: float                  # m/s
    axle_offsets: np.ndarray      # 相对车头的轴位置，单位 m，通常为 [0, -L1, -L2, ...]
    axle_loads_n: np.ndarray      # 各轴静载，单位 N
    rough_amps: np.ndarray        # 路面粗糙度空间谐波幅值（无量纲，相对量）
    rough_wavelengths: np.ndarray # 空间波长，单位 m
    rough_phases: np.ndarray      # 相位

    def roughness_profile(self, x):
        """
        用空间谐波表示路面粗糙度/接触激励。
        这里返回的是“相对激励量”，不是绝对路面高度。
        """
        x = np.asarray(x, dtype=float)
        y = np.zeros_like(x)
        for a, lam, ph in zip(self.rough_amps, self.rough_wavelengths, self.rough_phases):
            y += a * np.sin(2.0 * np.pi * x / lam + ph)
        return y


# =========================
# 2. 交通源模拟器
# =========================
class TrafficSourceSimulator:
    def __init__(self, lane_positions, flow_rates, rng=None, vehicle_catalog=None):
        """
        lane_positions: 各车道中心线 y 坐标，例 [-3.5, 0, 3.5]
        flow_rates: 各车道到达率（辆/s），长度与 lane_positions 相同
        """
        self.lanes = np.asarray(lane_positions, dtype=float)
        self.flow_rates = np.asarray(flow_rates, dtype=float)
        self.rng = np.random.default_rng() if rng is None else rng

        if len(self.lanes) != len(self.flow_rates):
            raise ValueError("lane_positions 和 flow_rates 长度必须一致")

        self.catalog = vehicle_catalog if vehicle_catalog is not None else self._default_catalog()
        probs = np.array([v["prob"] for v in self.catalog], dtype=float)
        self.catalog_probs = probs / probs.sum()

    def _default_catalog(self):
        """
        默认车辆库，可根据实际道路场景自行改。
        """
        return [
            {
                "name": "car",
                "prob": 0.45,
                "mass_t_range": (1.3, 2.2),
                "speed_range": (18.0, 28.0),
                "axle_offsets": [0.0, -2.7],
                "axle_fracs": [0.58, 0.42],
            },
            {
                "name": "bus",
                "prob": 0.20,
                "mass_t_range": (10.0, 18.0),
                "speed_range": (12.0, 22.0),
                "axle_offsets": [0.0, -6.0],
                "axle_fracs": [0.35, 0.65],
            },
            {
                "name": "truck",
                "prob": 0.35,
                "mass_t_range": (18.0, 35.0),
                "speed_range": (10.0, 22.0),
                "axle_offsets": [0.0, -3.8, -5.2],
                "axle_fracs": [0.25, 0.375, 0.375],
            },
        ]

    def _sample_vehicle(self, vid, lane_y, spawn_time):
        spec = self.rng.choice(self.catalog, p=self.catalog_probs)

        mass_t = self.rng.uniform(*spec["mass_t_range"])
        mass_kg = mass_t * 1000.0
        speed = self.rng.uniform(*spec["speed_range"])

        axle_offsets = np.asarray(spec["axle_offsets"], dtype=float)
        axle_fracs = np.asarray(spec["axle_fracs"], dtype=float)
        axle_fracs = axle_fracs / axle_fracs.sum()

        # 轴载（静载）+ 小幅动态扰动
        axle_loads_n = mass_kg * G * axle_fracs
        axle_loads_n *= self.rng.uniform(0.95, 1.05, size=axle_loads_n.shape)

        # 路面激励的空间谐波：波长决定主频范围，速度越高，映射到时间域频率越高
        n_harm = 6
        rough_wavelengths = self.rng.uniform(1.0, 10.0, size=n_harm)   # m
        rough_amps = self.rng.uniform(0.15, 0.60, size=n_harm)         # 相对幅值
        rough_amps *= np.linspace(1.0, 0.35, n_harm)                   # 高频成分稍弱
        rough_phases = self.rng.uniform(0.0, 2.0 * np.pi, size=n_harm)

        return Vehicle(
            vid=vid,
            name=spec["name"],
            lane_y=lane_y,
            spawn_time=spawn_time,
            speed=speed,
            axle_offsets=axle_offsets,
            axle_loads_n=axle_loads_n,
            rough_amps=rough_amps,
            rough_wavelengths=rough_wavelengths,
            rough_phases=rough_phases,
        )

    def generate_vehicles(self, duration):
        """
        基于泊松到达过程生成 duration 时间内进入道路的车辆
        """
        vehicles = []
        vid = 0

        for lane_y, rate in zip(self.lanes, self.flow_rates):
            if rate <= 0:
                continue

            t = 0.0
            while True:
                t += self.rng.exponential(1.0 / rate)
                if t >= duration:
                    break
                vehicles.append(self._sample_vehicle(vid=vid, lane_y=lane_y, spawn_time=t))
                vid += 1

        vehicles.sort(key=lambda v: v.spawn_time)
        return vehicles


# =========================
# 3. 波传播模型（经验型表面波主导）
# =========================
class WavePropagationModel:
    def __init__(
        self,
        c_r=180.0,             # 瑞利波等效相速度 m/s
        attenuation=0.020,     # 指数衰减系数
        spread_exponent=0.55,  # 几何扩散指数
        z0=0.30,               # 防奇异的小深度项
        gain=6e-6,             # 全局耦合增益，需要结合实测标定
        reference_force=1e5,   # 参考轴载 N
        edge_smooth=1.0        # 道路边界平滑长度 m
    ):
        self.c_r = c_r
        self.attenuation = attenuation
        self.spread_exponent = spread_exponent
        self.z0 = z0
        self.gain = gain
        self.reference_force = reference_force
        self.edge_smooth = edge_smooth

    @staticmethod
    def _smooth_gate(x, x0, x1, edge):
        """
        在 [x0, x1] 内为 1，两端做余弦平滑过渡，避免硬截断。
        """
        x = np.asarray(x, dtype=float)
        g = np.zeros_like(x)

        inside = (x >= x0) & (x <= x1)
        g[inside] = 1.0

        if edge <= 0:
            return g

        left = (x >= x0) & (x < x0 + edge)
        if np.any(left):
            s = (x[left] - x0) / edge
            g[left] = 0.5 * (1.0 - np.cos(np.pi * s))

        right = (x > x1 - edge) & (x <= x1)
        if np.any(right):
            s = (x1 - x[right]) / edge
            g[right] = 0.5 * (1.0 - np.cos(np.pi * s))

        return g

    def axle_velocity_response(self, t, vehicle, axle_offset, axle_load_n, sensor_xy, road_length):
        """
        计算一个车轴对一个传感器的“地表速度响应”。
        输出单位目前是“近似速度量纲 / 相对幅值”，如需绝对 m/s 需用实测标定 gain。
        """
        xs, ys = sensor_xy
        dy = vehicle.lane_y - ys

        # 第一次近似：用当前时刻源位置估计传播时延
        rel_now = t - vehicle.spawn_time
        x_now = vehicle.speed * rel_now + axle_offset
        r_now = np.sqrt((x_now - xs) ** 2 + dy ** 2 + self.z0 ** 2)
        tau = r_now / self.c_r

        # 一次修正：用发射时刻位置再更新时延
        rel_emit = t - tau - vehicle.spawn_time
        x_emit = vehicle.speed * rel_emit + axle_offset
        r = np.sqrt((x_emit - xs) ** 2 + dy ** 2 + self.z0 ** 2)
        tau = r / self.c_r

        # 修正后的发射时刻/位置
        rel_emit = t - tau - vehicle.spawn_time
        x_emit = vehicle.speed * rel_emit + axle_offset
        r = np.sqrt((x_emit - xs) ** 2 + dy ** 2 + self.z0 ** 2)

        # 只在道路范围内有激励
        gate = self._smooth_gate(x_emit, 0.0, road_length, self.edge_smooth)

        # 车辆-路面接触激励：由“空间粗糙度”映射成时间变化源
        src = vehicle.roughness_profile(x_emit)

        # 传播幅值：轴载、指数衰减、几何扩散
        amp = (
            self.gain
            * (axle_load_n / self.reference_force)
            * np.exp(-self.attenuation * r)
            / np.power(r + 1.0, self.spread_exponent)
        )

        return amp * src * gate


# =========================
# 4. 阵列仿真器
# =========================
class SensorArraySimulator:
    def __init__(self, sensors_xy, fs, duration, road_length, propagation_model, rng=None):
        """
        sensors_xy: shape = [N, 2]，每行为 [x, y]
        fs: 采样率 Hz
        duration: 总时长 s
        road_length: 道路长度 m（沿 x）
        """
        self.sensors_xy = np.asarray(sensors_xy, dtype=float)
        if self.sensors_xy.ndim != 2 or self.sensors_xy.shape[1] != 2:
            raise ValueError("sensors_xy 必须是 [N,2] 数组")

        self.fs = float(fs)
        self.dt = 1.0 / self.fs
        self.duration = float(duration)
        self.road_length = float(road_length)
        self.propagation = propagation_model
        self.rng = np.random.default_rng() if rng is None else rng

        self.t = np.arange(0.0, self.duration, self.dt)

    def simulate(self, vehicles, snr_db=15.0, common_noise_ratio=0.35):
        """
        返回阵列多通道速度/加速度/位移时序。
        snr_db: 加性白噪声目标信噪比（相对于 clean velocity）
        common_noise_ratio: 公共噪声占独立噪声的比例，用于模拟环境共模干扰
        """
        ns = self.sensors_xy.shape[0]
        nt = len(self.t)
        velocity_clean = np.zeros((ns, nt), dtype=float)

        # 累加所有车辆、所有车轴、所有传感器的响应
        for veh in vehicles:
            for axle_offset, axle_load_n in zip(veh.axle_offsets, veh.axle_loads_n):
                for i, sensor_xy in enumerate(self.sensors_xy):
                    velocity_clean[i] += self.propagation.axle_velocity_response(
                        self.t, veh, axle_offset, axle_load_n, sensor_xy, self.road_length
                    )

        velocity_noisy = velocity_clean.copy()

        # 加噪
        if snr_db is not None:
            sig_rms = np.sqrt(np.mean(velocity_clean ** 2)) + 1e-12
            noise_rms = sig_rms * 10.0 ** (-snr_db / 20.0)

            # 独立白噪声
            velocity_noisy += noise_rms * self.rng.standard_normal(size=velocity_noisy.shape)

            # 公共噪声（环境扰动），做一个简单平滑
            if common_noise_ratio > 0:
                common = self.rng.standard_normal(nt)
                kernel = np.ones(25, dtype=float) / 25.0
                common = np.convolve(common, kernel, mode="same")
                common = common / (np.std(common) + 1e-12)
                velocity_noisy += common_noise_ratio * noise_rms * common[None, :]

        # 由速度得到加速度、位移
        acceleration_noisy = np.gradient(velocity_noisy, self.dt, axis=1)
        displacement_noisy = np.cumsum(velocity_noisy, axis=1) * self.dt

        return {
            "t": self.t,
            "sensors_xy": self.sensors_xy,
            "velocity_clean": velocity_clean,
            "velocity_noisy": velocity_noisy,
            "acceleration_noisy": acceleration_noisy,
            "displacement_noisy": displacement_noisy,
            "vehicles": vehicles,
        }


# =========================
# 5. 一些辅助函数
# =========================
def make_linear_array(n_sensors=16, x_start=15.0, x_end=95.0, y=8.0):
    xs = np.linspace(x_start, x_end, n_sensors)
    ys = np.full_like(xs, y, dtype=float)
    return np.column_stack([xs, ys])


def vehicles_to_object_array(vehicles):
    """
    方便保存到 npz
    """
    out = []
    for v in vehicles:
        out.append({
            "vid": v.vid,
            "name": v.name,
            "lane_y": v.lane_y,
            "spawn_time": v.spawn_time,
            "speed": v.speed,
            "axle_offsets": v.axle_offsets.copy(),
            "axle_loads_n": v.axle_loads_n.copy(),
            "rough_amps": v.rough_amps.copy(),
            "rough_wavelengths": v.rough_wavelengths.copy(),
            "rough_phases": v.rough_phases.copy(),
        })
    return np.array(out, dtype=object)


def plot_geometry(road_length, lane_positions, sensors_xy):
    plt.figure(figsize=(10, 4))
    for y in lane_positions:
        plt.plot([0, road_length], [y, y], "--", lw=1.0)

    plt.scatter(sensors_xy[:, 0], sensors_xy[:, 1], marker="^", s=60, label="Sensors")
    plt.xlim(0, road_length)
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Road and Sensor Array Geometry")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()


def plot_vehicle_time_space(vehicles, road_length, duration):
    plt.figure(figsize=(10, 5))
    for v in vehicles:
        t0 = v.spawn_time
        t1 = min(duration, t0 + (road_length - np.min(v.axle_offsets)) / v.speed)
        tt = np.linspace(t0, t1, 120)
        xx = v.speed * (tt - t0)
        plt.plot(tt, xx, lw=1.2, label=None)

    plt.xlabel("Time (s)")
    plt.ylabel("Front axle x-position (m)")
    plt.title("Vehicle Time-Space Diagram")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()


def plot_wiggle(t, data, title, scale=None):
    """
    简单地震记录/阵列记录展示
    data: [N, T]
    """
    n = data.shape[0]
    plt.figure(figsize=(12, 8))

    if scale is None:
        rms = np.sqrt(np.mean(data ** 2))
        scale = 4.0 * rms + 1e-12

    for i in range(n):
        plt.plot(t, data[i] / scale + i, lw=0.8)

    plt.xlabel("Time (s)")
    plt.ylabel("Channel")
    plt.title(title)
    plt.grid(True, alpha=0.2)
    plt.tight_layout()


def plot_image(t, data, title):
    plt.figure(figsize=(12, 5))
    plt.imshow(
        data,
        aspect="auto",
        origin="lower",
        extent=[t[0], t[-1], 0, data.shape[0] - 1]
    )
    plt.xlabel("Time (s)")
    plt.ylabel("Channel")
    plt.title(title)
    plt.colorbar(label="Amplitude")
    plt.tight_layout()


# =========================
# 6. 主程序示例
# =========================
if __name__ == "__main__":
    rng = np.random.default_rng(20260408)

    # ---------- 场景参数 ----------
    road_length = 120.0
    duration = 25.0
    fs = 200.0

    # 三车道
    lane_positions = [-3.5, 0.0, 3.5]

    # 各车道车流率（辆/s）
    # 大致对应：左/中/右车道每秒进入车辆数
    flow_rates = [0.08, 0.12, 0.08]

    # 阵列：沿 x 方向布设的一条线阵，位于道路一侧 y=8m 处
    sensors_xy = make_linear_array(
        n_sensors=16,
        x_start=15.0,
        x_end=95.0,
        y=8.0
    )

    # ---------- 生成车辆 ----------
    traffic_sim = TrafficSourceSimulator(
        lane_positions=lane_positions,
        flow_rates=flow_rates,
        rng=rng
    )
    vehicles = traffic_sim.generate_vehicles(duration=duration)

    # ---------- 传播模型 ----------
    prop_model = WavePropagationModel(
        c_r=160.0,            # 等效表面波速度
        attenuation=0.018,    # 衰减
        spread_exponent=0.55, # 几何扩散
        z0=0.35,
        gain=7e-6,            # 需要结合实测再标定
        reference_force=1e5,
        edge_smooth=1.2
    )

    # ---------- 阵列仿真 ----------
    array_sim = SensorArraySimulator(
        sensors_xy=sensors_xy,
        fs=fs,
        duration=duration,
        road_length=road_length,
        propagation_model=prop_model,
        rng=rng
    )

    result = array_sim.simulate(
        vehicles=vehicles,
        snr_db=12.0,
        common_noise_ratio=0.35
    )

    t = result["t"]
    velocity_clean = result["velocity_clean"]
    velocity_noisy = result["velocity_noisy"]
    acceleration_noisy = result["acceleration_noisy"]
    displacement_noisy = result["displacement_noisy"]

    # ---------- 保存数据 ----------
    np.savez(
        "traffic_passive_array_dataset.npz",
        t=t,
        sensors_xy=sensors_xy,
        velocity_clean=velocity_clean,
        velocity_noisy=velocity_noisy,
        acceleration_noisy=acceleration_noisy,
        displacement_noisy=displacement_noisy,
        vehicles=vehicles_to_object_array(vehicles)
    )

    print(f"生成车辆数: {len(vehicles)}")
    print(f"传感器数: {sensors_xy.shape[0]}")
    print(f"采样点数: {len(t)}")
    print("数据已保存为: traffic_passive_array_dataset.npz")

    # ---------- 可视化 ----------
    plot_geometry(road_length, lane_positions, sensors_xy)
    plot_vehicle_time_space(vehicles, road_length, duration)

    plot_wiggle(t, velocity_noisy, "Sensor Array Velocity Records (Noisy)")
    plot_image(t, velocity_noisy, "Velocity Record Image")

    plot_wiggle(t, acceleration_noisy, "Sensor Array Acceleration Records (Noisy)")
    plot_image(t, acceleration_noisy, "Acceleration Record Image")

    plt.show()