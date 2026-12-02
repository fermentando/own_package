# Hot-gas supply (depletion) tests

Hypothesis: once the cold gas spans R ~ H, growth is no longer limited by the mixing layer but by
how fast the atmosphere re-establishes hydrostatic balance and brings fresh hot gas into the depleted
region, i.e. on the sound-crossing time of a scale height:

t_grow ~ f(chi) H / c_s ~ f(chi) sqrt(H / g)

No t_cool and no M dependence, works for a cloud that is not falling, depends only on H at fixed c_s.
It is a supply limit on a scale larger than the eddies of the mixing law, and only applies for
R >~ H. Transition at r_x ~ eps H / chi^(1/3), eps = fraction of H at which depletion matters (to be measured).
Would explain why the r500 runs have M-independent t_grow (~25-30 Myr, t_2 = 17.7 Myr) while the
r10 runs follow t_1 ~ M^(-1/2).

---

## D1. Hot-gas deficit around the clouds  `[x] done (local scale); large-scale version open`
Result (41 snapshots, 11 runs): no hot density deficit in any family. Hot gas within d < R_eff is
denser than the far field (1.1-2x), the same in r500, r50 and r10. Pressure (and T) are lower near the
cold gas by 5-15% in r10/r50 and 10-30% in r500, back to 1 by d ~ 3-10 R_eff, so the profile has the
same shape in d/R_eff for all families. m0.8/r500 has a steady ~30% P deficit, but m0.3, m0.5 and
m1.2/r500 do not share it, and the r500 null scatter is +-0.1-0.2. Local depletion does not separate
the families. Caveat: R_eff/H <= 0.3, but R_ext/H reaches 0.9-1.7 (m0.8, m1.2/r500), and the far-field
reference (d > 8 r_cl = 0.58 H for r500) would absorb a deficit on the scale of H. That needs a
row-mean rho_hot(x2) after injection vs the pre-injection, time-averaged profile.

Script: `hot_depletion_around_clouds.py` (figure `figures/hot_depletion_around_clouds.png`, cache
`data/hot_depletion_around_clouds.json`).
- Hot (T > 5e5 K) rho, P, T relative to the row mean of the same snapshot far from the cold gas
  (d > 8 r_cl), binned by distance d to the nearest cold (T < 1e5 K) cell, in units of R_eff.
- Snapshots at t_inj + 1..4 t_grow; r500 (r_cl/H = 0.07), r50, r10 (r_cl/H = 7e-4) families.
- Null: same profile with the d map shifted horizontally by half the box (turbulent scatter at the
  r_cl scale is ~35% in rho and P, so the pre-injection field is not a usable reference).
- Pass: deficit extending to d ~ R_eff (beyond the null range) for r500, absent / confined to the
  interface for r10.

## D2. Hot inflow through iso-distance shells + row-mean profile  `[x] done (4 r500 runs, one snapshot each)`
Result (t - t_inj = 123 Myr, R_eff = 1.0 kpc, R_ext = 3.2 kpc, H_rho = 4.4 kpc, lab frame):
- d < 0.6 R_eff: net inflow F = 0.9-1.0 mdot_cold (history), v_in = 10-25 km/s vs sigma ~ 50 km/s, and only
  3-10% of it through vertical-normal shell faces (area share 19%): ordered inflow, local, horizontal.
- d = 0.8-2 R_eff: F = 0.6-0.8 mdot, i.e. hot mass within ~1-2 kpc drawn down at ~0.3 mdot. Local, scale R.
- d > 2.3 R_eff (> 0.5 H_rho): F > mdot, rising to ~15 mdot; v_in ~ 4-5 km/s vs sigma ~ 55 km/s, net/gross
  <~ 0.15. No coherent inflow on the scale of H, and hot mass inside large shells grows, not depletes
  (no null for shells yet, so this is likely turbulent noise; d >~ 8 kpc touches the x1/x3 box edges).
- Row-mean hot rho, P vs the mean of the 10 pre-injection snapshots: +15-19% (rho) and +15-22% (P) at
  and below the cold gas, beyond the pre-injection range (<~ 7%), but also +64% in rho far above it, so the
  atmosphere drifts secularly over 123 Myr; no deficit at any height.
Supply-limit predictions (F < mdot at d ~ H, coherent inflow from ~H, row deficit) all fail here.
Higher M, snapshots matched at M/M0 ~ 9-10 (m0.8 snap 50, m1.2_intermediate snap 71, m2_noreflection snap 64):
- m0.8: same picture as m0.5 (F = 0.9 mdot at d < 0.3 R_eff, ordered; draw-down to 0.65-0.87 mdot at
  0.5-1.4 R_eff; noise beyond 2 R_eff), but the inner inflow is vertically enhanced (30-46% vs area 17-21%).
- m1.2: no ordered inflow at any d (net/gross <= 0.05, v_in ~ +-2-4 km/s vs sigma ~ 110 km/s); cold gas
  spread over R_ext = 9.8 kpc ~ 1.2 H_rho, so the shells cannot isolate the cloud.
- m2: F = 0.8-1.05 mdot for d < R_eff, horizontal (vertical share 6-15% vs area 19-33%); F = 1.8-2.5 mdot
  beyond, v_in ~ 15-20 km/s vs sigma ~ 210 km/s out to 0.6 H_rho (v_in/sigma ~ 0.08, same as m0.5's
  far-field floor, so likely noise).
- No run has F < mdot at d ~ H. Row means: no deficit anywhere; excesses grow with M (m1.2: rho 2.6x, P 3.5x;
  m2: rho 1.6x, P 2.5x at the cold gas), but also far from it, i.e. the atmosphere drifts over the 90-200
  Myr since injection and the pre-injection range is not a valid null for that.
In the cold-gas frame F grows as d^3 (shells falling into denser gas), so the lab frame is the one to use.

Script: `hot_inflow_shells.py` (figure `figures/hot_inflow_shells_<run>_<snap>_<frame>.png`, data
`data/hot_inflow_shells_<run>_<snap>_<frame>.json`).
- F(d) = sum(-rho v.s dV) / delta d over non-cold cells in each d bin (co-area), s = grad d, d from the
  distance transform of T < 1e5 K with the box rolled so the cold gas is centred in x1, x3.
- Split by |s_2| > cos 45 deg; gross in/out; v_in = F / (rho A) vs sigma of v.s.
- Open: null shells around a random point at the same height; more snapshots and runs (m0/r500, m0.8/r500).

## D3. Measured buoyancy frequency vs t_grow  `[x] done (34 runs, 3 snapshots each in the t_grow fit window)`
Motivation: stalled clouds grow on the same ~ c_s / g time as falling ones (t_grow / t_1 = 0.73 for
m2/r500_noreflection vs 0.7-0.95 for falling r500; 0.49 for m0.8/r50 vs 0.30-0.54), so the time comes from the
hot gas / mixing layer, not the cloud's motion. In the isothermal input t_1 = c_iso / g = 0.63 / N_0, so buoyancy
and c_s / g are degenerate; the measured N is not.
Result: N / N_0 = 0.5-1.05 in r500 (lower at higher M; 0.6 for both m2 runs, 0.47 for m2/r500_Fr0p1_v2), and
N^2 < 0 over the small r10 / r50 boxes at high M (m0.44, m0.6/r10, m0.7, m0.8/r50). t_grow N does not tighten
the relation: r500 scatter 0.33 dex vs 0.25 dex for t_grow / t_1 (r10+r50: 0.51 vs 0.46). Runs with lower N do not
grow slower (m2/r500_Fr0p1_v2: lowest N, shortest t_grow / t_1). Local buoyancy is not favoured, but N here is a
row mean over +-0.25 H (+-0.3 box for r10/r50) of turbulent hot gas; the isentropic run stays the clean test.

## D4. Mixed-gas drainage with the passive scalar  `[x] done (same snapshots as D3)`
Result (cold T < 2e4, mixed 2e4-3e5 K; 3-5e5 K is mostly background atmosphere, cold-gas frame):
- The mixed gas is a layer <~ 4 cells thick at every r_cl; M_mix / M_cold = 0.005-0.3 and it turns over in
  t_res = M_mix / mdot = 0.002-0.3 t_grow (m1.8/r5000: 0.95).
- Net mixed flux at 1-2 cells is inward, 0.1-7 mdot; at 3-4 cells |F_mix| <~ 0.08 mdot, t_drain = M_mix / F_out
  = 3-900 t_grow. The mixed gas cools onto the cloud; it does not drain, stalled or not.
- Mixed gas within 2 R_eff moves up relative to the cold gas (+2 to +70 km/s, a wake; +53 km/s for stalled
  m2/r500_noreflection, +13 for m0.8/r50), downward (-0.5 to -9 km/s) only for the stalled high-M r10 runs.
- Cloud material (scalar) is 10-40% of the cold gas in the fit window (scalar not initialised in m0.5, m0.8/r500 and
  their t1e4/t1e5 variants).
Drainage is ruled out as the rate limit.

Script: `buoyancy_drainage_tests.py` (figure `figures/buoyancy_drainage_tests.png`, cache
`data/buoyancy_drainage/<run>_<snap>.json`). Needs <= 4 workers (54 GB user memory cap).
- Open: isentropic (N = 0) atmosphere at the same g, c_s at the cloud height (D5).
