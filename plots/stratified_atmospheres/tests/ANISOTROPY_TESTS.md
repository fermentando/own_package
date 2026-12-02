# Stratification-suppression tests

Goal: check whether vertical (x2) motions are suppressed by buoyancy, and whether that
suppression switches on at l_O / L ~ 1.

Definitions (as in `froude_ozmidov_vs_injection_mach.py`):
l_O = (eps / N^3)^{1/2}, eps = (M c_s)^3 / L, L = L_x1 / kpeak, l_O / L = Fr_L^{3/2}.

Expectation:
- l_O > L (Fr_L > 1): cascade unstratified -> isotropic, **no** suppression.
- l_O < L (Fr_L < 1): scales between l_O and L buoyancy-controlled -> v2 suppressed, layering.

Common choices for every test:
- Hot gas only (T > hot_cut, default 5e5 K), cloud and wake excluded.
- Fluctuations v' = v - <v>_row (mean over each x2 row) to remove infall / bulk flows.
- Time average over several snapshots in the driven steady state (as in `analyze_run`).
- Use measured N (fitted H_rho, H_P at injection) and measured sigma_v, not only M c_s / H_iso.
- Results cached under `plots/stratified_atmospheres/data/`, never rewrite run inputs (`AthenaPKInputFileReader.save` patched out).

---

## T1. Velocity anisotropy ratio  `[x] done`
Script: `velocity_anisotropy_vs_ozmidov.py` (figure `figures/velocity_anisotropy_vs_ozmidov.png`,
cache `data/velocity_anisotropy_n5.json`, `--cached-only` to replot). Measured on the last 5
snapshots before blob injection (no cloud). Result (33 runs, all r_cl families): A rises from 0.23
(l_O/L = 0.02) to ~0.6-0.85 at l_O/L ~ 0.2-1.5 and sits at ~0.8-1.1 for l_O/L > 2, collapsing across
r_cl and L/H_iso; A_acc stays ~0.25-0.47 everywhere. Caveat: the driver's solenoidal projection
uses k_i * L_i / L_min (few_modes_ft.cpp:283), so in L_y = 2 L_x boxes the forcing itself has
A_acc ~ 0.3 and is partly compressive -> compare A to A_acc, not to 1. Measured |sigma| is
1.2-2 x M_inj c_s, so l_O from measured u would be ~1.5-2.5 x larger.

A = 2 <v2'^2> / (<v1'^2> + <v3'^2>), global and as a profile A(x2).
- Plot A vs l_O / L for all groups (marker = r_cl, colour = L / H_iso).
- Reuse the block-by-row loop of `hot_profiles` (hot_scale_height_vs_injection_mach.py) to
  accumulate sum v1^2, v2^2, v3^2 per x2 row.
- Pass: A ~ 1 for l_O/L >> 1, A << 1 for l_O/L << 1.

## T2. Controls for T1  `[x] done`
Script: `anisotropy_controls.py` (figure `figures/anisotropy_controls.png`, cache
`data/anisotropy_controls.json`). Control: TurbulentBox/m0.8_r500_t1e4_cube (cubic, periodic, g = 0,
matched to m0.8/r500). Results:
- Unstratified baseline A_0 = 0.98 (A_acc = 0.91, forcing compressive fraction ~1e-9). Matched
  stratified m0.8/r500: A = 0.62 = 0.64 A_0.
- Forcing in the stratified (L_y = 2 L_x) boxes is as predicted from the mode set + coded projection:
  A_acc 0.21-0.47 (pred. 0.24-0.39), compressive fraction 0.05-0.19 (pred. 0.105-0.14), so sol_weight = 1
  still drives ~12% compressively. Outliers: m0.1/r10_k1p5, m0.44/r10_k1p5 (A_acc 0.72/0.84, f_comp 0.18).
- Forcing anisotropy does not set A: runs with l_O/L > 2 reach A ~ 1 with A_acc ~ 0.3.
- No box limit: L/L_y <= 0.33, L/(driving window) <= 0.56 everywhere. But all r500/r5000 runs have
  L/H_iso = 2.9 (driving scale > scale height); A still rises 0.23 -> 0.85 with l_O/L at fixed L/H,
  and r50 runs with L/H = 0.3-0.4 at l_O/L = 0.4-0.7 have A = 0.67-0.77.
- Open: the cube changes gravity AND forcing (isotropic, solenoidal) at once. A non-cubic g = 0 box
  with the same modes would separate them. High-l_O/L low-A runs (k16, k24: L ~ 0.02-0.03 L_y,
  r10_k4, r10_k1p5) may be resolution-limited.

- Same measurement on an unstratified `TurbulentBox` run (or g -> 0): baseline anisotropy from
  driver + non-cubic box.
- If the driving acceleration is in the outputs, the same ratio on the forcing field.
- Check whether L >~ L_y or L >~ H (box-limited vertical modes) for any run.

## T3. Direction/component-resolved structure functions  `[ ] todo`
- S2_par(l): v2 with separations along x2; S2_perp(l): v1, v3 with separations along x1, x3.
- Alternative: 2D spectra E(k_perp, k_par) from `turbulence_profiles/spectrum.py`.
- Extend `turbulence_profiles/3D_vsf_hdf.py` (already loads vel1-3, x1-3) to split by
  component and separation direction.
- Pass: curves agree for l < l_O, vertical one flattens (w ~ N l) for l > l_O.
  The separation scale = measured l_O; plot vs predicted l_O.

## T4. Layering / vertical correlation length  `[ ] todo`
- Autocorrelation of horizontal velocity (v1, v3) along x2 -> l_v, and along x1 -> l_h.
- Pass: l_v / l_h ~ Fr_L for Fr_L < 1 (l_v ~ U / N), -> 1 for Fr_L > 1.
- Visual: slice / projection of v1 in the x1-x2 plane (pancakes).

## T5. Energetics  `[ ] todo`
- Buoyancy flux B = -(g / rho0) <rho' v2'> (or entropy-based), ratio B / eps.
- Potential vs vertical kinetic energy: E_p = 1/2 (g/N)^2 <(rho'/rho0)^2> vs 1/2 <v2'^2>.
- Vertical displacement xi = <v2'^2>^{1/2} / N, compared to L and H.
- Pass: B / eps non-negligible and E_p ~ E_k,z where A < 1 (buoyancy is what limits v2).
