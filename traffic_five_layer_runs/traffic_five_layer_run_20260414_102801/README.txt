这个文件夹是一组独立的五层地质结构车辆被动源模拟结果。

文件说明：
- traffic_five_layer_simulation_demo.npz: 保存本次模拟的连续记录、虚拟炮集、频散提取结果和模型参数。
- traffic_five_layer_wiggle.png: 连续被动阵列加速度记录的波形道迹图。
- traffic_five_layer_virtual_gather.png: 由加速度连续记录互相关得到的被动源虚拟炮集。
- traffic_five_layer_dispersion_image.png: 基于虚拟炮集提取的频散能量图，包含原始峰值拾取和平滑拾取。
- traffic_five_layer_dispersion_curve.png: 理论频散曲线与提取频散曲线的对比图。
- individual_traces/: 每道单独的加速度波形图，按道号分别保存。
- code/: 保存本次运行对应的代码副本，便于结果回溯。
- E:/ESP32/2sever_nclient/模拟/被动源模拟/traffic_five_layer_runs/traffic_five_layer_run_20260414_102801/code/traffic_five_layer_simulation_demo.py: 本次运行的主脚本副本。
- E:/ESP32/2sever_nclient/模拟/被动源模拟/traffic_five_layer_runs/traffic_five_layer_run_20260414_102801/code/traffic_layered_inversion_demo.py: 主脚本依赖的本地模型与频散提取代码副本。

本次模拟参数：
- 运行时间: 2026-04-14 10:28:17
- 传感器类型: 加速度传感器
- 传感器数量: 48
- 传感器间距: 1.00 m
- 采样率: 200.0 Hz
- 记录时长: 300.0 s
- 被动源可靠频带: 6.0 - 16.0 Hz
- 车流率: [0.2, 0.35, 0.2] 辆/s
- 虚拟参考道号: 0
- 虚拟炮集最大时延: 0.60 s

五层地质结构：
- 有限层厚度: [2.5, 3.5, 5.0, 8.0] m
- 各层 Vs: [140.0, 190.0, 260.0, 360.0, 520.0] m/s

使用建议：
- 先看 wiggle 图，确认连续加速度记录是否正常。
- 再看 virtual_gather 图，确认互相关后是否形成清晰的虚拟面波事件。
- 再看频散图，判断虚拟炮集中的能量脊是否连续，并重点关注当前选定的可靠频带。
- 最后用 dispersion_curve 中的平滑拾取曲线作为反演输入。