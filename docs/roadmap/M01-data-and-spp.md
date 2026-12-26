# M01 — Wave-1 Data Ingest (`.mcap`) & SPP Sanity Check

- **Status:** `todo`
- **Depends on:** Owner downloads Wave-1 data listed in [Dataset Registry](../research/datasets.md).
- **Goal:** Convert open-sky `GVINS sports_field` and urban `UrbanNav-HK Medium-Urban-1` into unified `.mcap` bags + ENU ground truth TUM files, verifying timestamps, clock steps, and heading conventions before touching GTSAM.

## MVP Exit Gate
- [ ] `gvins2mcap` and `rinex2mcap` produce valid `.mcap` files (`ros2 bag info` verified).
- [ ] u-blox $\pm 1\text{ ms}$ clock-jump detector triggers cleanly when $|\Delta\tilde{\rho}_{\text{median}}| > 10^5\text{ m}$.
- [ ] NovAtel NED-to-ENU yaw conversion verified: $\psi_{\text{ENU}} = \frac{\pi}{2} - \psi_{\text{NovAtel}}$ matches velocity heading $\operatorname{atan2}(v_N, v_E)$ within $2^\circ$ over straight segments.
- [ ] Simple SPP least-squares check achieves $< 3\text{ m}$ open-sky error on `GVINS sports_field`.

## Escape Hatch
If RINEX broadcast ephemeris parsing stalls on BeiDou/GLONASS, restrict v1 parsing to **GPS + Galileo** only (or start M02 using `GVINS sports_field` pre-parsed observables first).

## Stretch Goals
- [ ] Convert `UrbanNav-HK Harsh-Urban-1` (Mong Kok), `Deep-Urban`, and `UrbanNav-TK` (Odaiba).
