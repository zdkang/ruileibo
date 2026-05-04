This folder contains one independent vehicle passive-source ESPAC processing run.

Workflow:
- Continuous vehicle-induced acceleration records are simulated on a circular array.
- The record is split into multiple time windows.
- Each window is processed separately with ESPAC to produce one dispersion spectrum.
- All window spectra are stacked to produce one final dispersion spectrum.

Files:
- traffic_espac_segment_demo.npz: all simulated data, segment-wise ESPAC results, and model parameters.
- traffic_espac_array_geometry.png: array geometry relative to the road.
- traffic_espac_records.png: continuous acceleration records.
- traffic_espac_stacked_dispersion.png: stacked ESPAC dispersion spectrum.
- traffic_espac_segment_curves.png: comparison of all segment picks and the stacked pick.
- segment_dispersion_images/: one ESPAC dispersion spectrum per time window.
- code/: code snapshot used for this run.

Run parameters:
- run time: 2026-04-14 11:14:28
- number of sensors: 25
- ring radii: [4.0, 8.0, 12.0] m
- ring counts: [6, 8, 10]
- array center: [50.0, 10.0]
- sampling rate: 200.0 Hz
- duration: 180.0 s
- number of windows: 17
- ESPAC band: 6.0 - 18.0 Hz

Notes:
- Traffic sources are directional and do not perfectly satisfy ideal SPAC assumptions.
- Segment-to-segment variation is expected; the stacked spectrum is usually more stable.