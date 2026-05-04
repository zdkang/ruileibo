这个文件夹是一次独立的被动源 SPAC 正演与处理结果。

说明：这套脚本不是交通定向源，而是按 Aki 假设构造的近似各向同性微动场，
更适合演示圆形台阵的空间自相关法（SPAC）。

文件说明：
- spac_passive_source_demo.npz: 保存连续记录、SPAC 系数、SPAC 反演结果和模型参数。
- spac_array_geometry.png: 圆形台阵几何图。
- spac_passive_records.png: 微动连续记录波形图。
- spac_coefficients.png: 各半径 SPAC 系数与 J0 拟合对比图。
- spac_dispersion_image.png: SPAC 频散拟合图。
- spac_dispersion_curve.png: 理论频散曲线与 SPAC 提取曲线对比图。

本次模拟参数：
- 运行时间: 2026-04-14 09:45:38
- 圆阵半径: [5.0, 10.0, 15.0] m
- 各环台站数: [8, 12, 16]
- 总台站数: 37
- 采样率: 100.0 Hz
- 记录时长: 180.0 s
- SPAC 可靠频带: 8.0 - 18.0 Hz

五层地质结构：
- 有限层厚度: [2.5, 3.5, 5.0, 8.0] m
- 各层 Vs: [140.0, 190.0, 260.0, 360.0, 520.0] m/s

使用建议：
- 先看 geometry 图确认圆阵布设。
- 再看 records 图确认连续微动记录正常。
- 然后看 spac_coeff 图确认不同半径的 SPAC 系数是否平滑。
- 最后用 dispersion_curve 中的平滑拾取曲线做 SPAC 反演输入。