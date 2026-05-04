这个文件夹是一次独立的五层地质结构交通被动源正演结果。

文件说明：
- traffic_five_layer_simulation_demo.npz: 保存本次模拟的连续记录、虚拟炮集、频散提取结果和模型参数。
- traffic_five_layer_wiggle.png: 连续被动阵列记录的波形道迹图（不是主动源炮集）。
- traffic_five_layer_virtual_gather.png: 由连续记录互相关得到的被动源虚拟炮集。
- traffic_five_layer_dispersion_image.png: 基于虚拟炮集提取的频散能量图，包含原始峰值拾取和连续性约束后的平滑拾取。
- traffic_five_layer_dispersion_curve.png: 理论频散曲线与被动源提取频散曲线对比图。
- individual_traces/: 每道单独的波形图，按道号分别保存。
- code/: 保存本次运行对应的代码副本，方便回溯结果。
- E:/ESP32/2sever_nclient/模拟/被动源模拟/traffic_five_layer_runs/traffic_five_layer_run_20260414_100149/code/traffic_five_layer_simulation_demo.py: 本次运行的主脚本副本。
- E:/ESP32/2sever_nclient/模拟/被动源模拟/traffic_five_layer_runs/traffic_five_layer_run_20260414_100149/code/traffic_layered_inversion_demo.py: 主脚本依赖的本地模型与提取代码副本。

本次模拟参数：
- 运行时间: 2026-04-14 10:01:55
- 传感器数量: 48
- 传感器间距: 1.00 m
- 采样率: 200.0 Hz
- 记录时长: 60.0 s
- 被动源可靠频带: 8.0 - 18.0 Hz
- 车流率: [0.08, 0.16, 0.08] 辆/s
- 虚拟参考道号: 0
- 虚拟炮集最大时延: 1.50 s

五层地质结构：
- 有限层厚度: [2.5, 3.5, 5.0, 8.0] m
- 各层 Vs: [140.0, 190.0, 260.0, 360.0, 520.0] m/s

使用建议：
- 先看 wiggle 图确认连续被动记录是否正常。
- 再看 virtual_gather 图确认互相关后是否形成清晰的虚拟面波事件。
- 再看频散图判断虚拟炮集中的能量脊是否连续，重点关注当前脚本选定的可靠频带。
- 最后用 dispersion_curve 中的平滑拾取曲线做反演输入。