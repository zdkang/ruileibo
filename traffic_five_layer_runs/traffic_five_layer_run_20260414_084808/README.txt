这个文件夹是一次独立的五层地质结构交通被动源正演结果。

文件说明：
- traffic_five_layer_simulation_demo.npz: 保存本次模拟的原始数据、频散提取结果和模型参数。
- traffic_five_layer_wiggle.png: 阵列波形道迹图（wiggle plot）。
- traffic_five_layer_dispersion_image.png: 频散能量图，包含原始峰值拾取和连续性约束后的平滑拾取。
- traffic_five_layer_dispersion_curve.png: 理论频散曲线与提取频散曲线对比图。

本次模拟参数：
- 运行时间: 2026-04-14 08:48:09
- 传感器数量: 48
- 传感器间距: 1.00 m
- 采样率: 200.0 Hz
- 记录时长: 30.0 s
- 频散频带: 4.0 - 30.0 Hz
- 车流率: [0.08, 0.16, 0.08] 辆/s

五层地质结构：
- 有限层厚度: [2.5, 3.5, 5.0, 8.0] m
- 各层 Vs: [140.0, 190.0, 260.0, 360.0, 520.0] m/s

使用建议：
- 先看 wiggle 图确认阵列记录是否正常。
- 再看频散图判断能量脊是否连续。
- 最后用 dispersion_curve 中的平滑拾取曲线做反演输入。