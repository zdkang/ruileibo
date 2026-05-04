这个文件夹是一次独立的主动源锤击震源正演结果。

文件说明：
- hammer_active_source_demo.npz: 保存本次模拟的锤击炮集、频散提取结果和模型参数。
- hammer_active_shot_gather.png: 主动源锤击炮集波形图。
- hammer_active_dispersion_image.png: 主动源频散能量图，包含原始拾取、平滑拾取和理论曲线。
- hammer_active_dispersion_curve.png: 理论频散曲线与提取频散曲线对比图。
- code/: 保存本次运行对应的代码副本，方便回溯结果。
- E:/ESP32/2sever_nclient/模拟/被动源模拟/hammer_active_source_runs/hammer_active_source_run_20260414_095219/code/hammer_active_source_demo.py: 本次运行的主脚本副本。
- E:/ESP32/2sever_nclient/模拟/被动源模拟/hammer_active_source_runs/hammer_active_source_run_20260414_095219/code/traffic_layered_inversion_demo.py: 主脚本依赖的本地模型与提取代码副本。

本次模拟参数：
- 运行时间: 2026-04-14 09:52:20
- 检波器数量: 24
- 检波器间距: 1.00 m
- 锤击源坐标: [0.0, 0.0]
- 采样率: 500.0 Hz
- 记录时长: 2.50 s
- 频散频带: 6.0 - 35.0 Hz

五层地质结构：
- 有限层厚度: [2.5, 3.5, 5.0, 8.0] m
- 各层 Vs: [140.0, 190.0, 260.0, 360.0, 520.0] m/s

使用建议：
- 先看 shot_gather 图确认主动源事件是否清晰。
- 再看 dispersion_image 图中的频散脊和理论曲线是否接近。
- 最后用 dispersion_curve 中的平滑拾取曲线做主动源反演输入。