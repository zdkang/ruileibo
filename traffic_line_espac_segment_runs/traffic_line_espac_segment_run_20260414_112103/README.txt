This folder contains one independent vehicle passive-source line-array ESPAC run.

Workflow:
- Continuous vehicle-induced acceleration records are simulated on a straight line array.
- The record is split into multiple time windows.
- For each spacing r, ESPAC uses all station pairs separated by r and averages their normalized cross-spectra.
- Each time window produces one ESPAC dispersion spectrum.
- All window spectra are stacked to produce one final spectrum.

Files:
- traffic_line_espac_segment_demo.npz: simulated data, segment-wise ESPAC results, and model parameters.
- traffic_line_espac_geometry.png: line-array geometry relative to the road.
- traffic_line_espac_records.png: continuous acceleration records.
- traffic_line_espac_stacked_dispersion.png: stacked line-array ESPAC dispersion image.
- traffic_line_espac_segment_curves.png: comparison of all segment picks and the stacked pick.
- segment_dispersion_images/: one ESPAC dispersion image per time window.
- code/: code snapshot used for this run.

Run parameters:
- run time: 2026-04-14 11:21:08
- number of sensors: 48
- sensor spacing: 1.00 m
- ESPAC separations: [2.0, 4.0, 6.0, 8.0, 10.0, 12.0] m
- pair counts by separation: [46, 44, 42, 40, 38, 36]
- sampling rate: 200.0 Hz
- duration: 180.0 s
- number of windows: 17
- ESPAC band: 6.0 - 18.0 Hz

Notes:
- This is an ESPAC-style linear-array implementation, not circular SPAC.
- Traffic sources are directional, so stacked spectra are usually more stable than single-window spectra.