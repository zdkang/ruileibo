这个文件夹是一组独立的主动源锤击数据模拟与反演结果。

文件说明：
- hammer_active_source_demo.npz: 保存本次炮集、频散提取结果、反演结果和模型参数。
- hammer_active_shot_gather.png: 主动源锤击炮集波形图。
- hammer_active_dispersion_image.png: 主动源频散能量图，包含原始拾取、平滑拾取和理论曲线。
- hammer_active_dispersion_curve.png: 理论频散曲线与拾取频散曲线对比图。
- hammer_active_inversion_curve.png: 理论频散曲线、拾取曲线与反演曲线对比图。
- hammer_active_inverted_vs_profile.png: 真实 Vs 剖面与反演 Vs 剖面对比图。
- hammer_active_pso_convergence.png: PSO 反演收敛曲线。
- code/: 保存本次运行对应的代码副本，便于结果回溯。
- E:/ESP32/2sever_nclient/模拟/被动源模拟/hammer_active_source_runs/hammer_active_source_run_20260414_110656/code/hammer_active_source_demo.py: 本次运行的主脚本副本。
- E:/ESP32/2sever_nclient/模拟/被动源模拟/hammer_active_source_runs/hammer_active_source_run_20260414_110656/code/traffic_layered_inversion_demo.py: 主脚本依赖的本地模型与频散提取代码副本。

本次模拟参数：
- 运行时间: 2026-04-14 11:06:57
- 检波器数量: 24
- 检波器间距: 1.00 m
- 锤击源坐标: [0.0, 0.0]
- 采样率: 500.0 Hz
- 记录时长: 2.50 s
- 频散频带: 6.0 - 35.0 Hz
- 反演误差: 0.000055

五层地质结构真值：
- 有限层厚度: [2.5, 3.5, 5.0, 8.0] m
- 各层 Vs: [140.0, 190.0, 260.0, 360.0, 520.0] m/s

反演结果：
- 反演有限层厚度: [1.2767562616068628, 5.5, 3.0, 5.0] m
- 反演各层 Vs: [135.26699699790373, 176.7164360367786, 272.22836115961616, 421.15397899448317, 445.2510733357101] m/s

使用建议：
- 先看 shot_gather 图确认主动源事件是否清晰。
- 再看 dispersion_image 判断能量脊与理论曲线是否接近。
- 然后看 inversion_curve 和 inversion_profile 判断反演结果是否合理。
- 最后结合 convergence 图确认优化是否已经稳定收敛。