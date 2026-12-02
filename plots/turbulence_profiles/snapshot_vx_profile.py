#!/usr/bin/env python3
"""
Compute hot-gas volume in a vicinity and plot vx (vel1) as a function of height
for each snapshot in a directory. Uses `read_hdf5.read_hdf5` to load fields.

Usage:
  python3 plots/turbulence_profiles/snapshot_vx_profile.py /path/to/run --pattern 'out/parthenon.prim.*.phdf' \
       --hot-temp 1e6 --vicinity-halfwidth 0.5 --n-jobs 4

Outputs per-snapshot PNGs `vx_profile_####.png` and a summary `hot_volume.png`.
"""
import argparse
from pathlib import Path
import glob
import numpy as np
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'athenapk'))
from read_hdf5 import read_hdf5
from stratified_box import StratifiedBox


def unique_spacing(arr):
    u = np.unique(arr)
    if u.size < 2:
        return 1.0
    return float(np.mean(np.diff(u)))


def process_snapshot(path, pattern, hot_temp, vicinity=None, n_jobs=1, outdir=None):
    # find file
    # Allow the user to pass a pattern that already includes the 'out/' prefix
    if pattern.startswith('out/') or pattern.startswith('out\\'):
        glob_path = str(Path(path) / pattern)
    else:
        glob_path = str(Path(path) / 'out' / pattern)
    print(f'DEBUG: globbing for: {glob_path}')
    matches = glob.glob(glob_path)
    print(f'DEBUG: found {len(matches)} matches')
    files = sorted(matches)
    if len(files) == 0:
        raise FileNotFoundError(f'No snapshots found in {path} with pattern {pattern}')
    # Try to instantiate StratifiedBox to get cloud radius and sound speed
    strat = None
    strat_file = Path(path) / 'strat.in'
    if strat_file.exists():
        try:
            strat = StratifiedBox(str(strat_file), str(path))
        except Exception as e:
            print(f'WARNING: could not create StratifiedBox: {e}')

    # prepare output directory for per-snapshot saves if requested
    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
    results = []
    for i, f in enumerate(files):
        print(f'Processing snapshot {i+1}/{len(files)}: {f}')
        # prepare per-snapshot filenames (use snapshot basename to avoid index mismatch)
        snapshot_base = Path(f).stem
        per_npz = None
        per_png = None
        if outdir is not None:
            per_npz = outdir / f'snapshot_{snapshot_base}.npz'
            per_png = outdir / f'vx_profile_{snapshot_base}.png'

        # If a per-snapshot npz exists, load and skip expensive HDF5 read
        if per_npz is not None and per_npz.exists():
            try:
                with np.load(per_npz, allow_pickle=True) as npz:
                    file_saved = npz['snapshot_file'].tolist() if 'snapshot_file' in npz else str(f)
                    hot_volume_saved = float(npz['hot_volume'].tolist()) if 'hot_volume' in npz else 0.0
                    vx_saved = npz['vx_profile']
                    y_saved = npz['y']
                result = {'file': file_saved, 'hot_volume': hot_volume_saved, 'vx_profile': vx_saved, 'y': y_saved}
                # ensure figure exists
                if per_png is not None and not per_png.exists():
                    plt.figure()
                    plt.plot(result['vx_profile'], result['y'], '-o')
                    plt.xlabel('Mach (v / c_s_hot)')
                    plt.ylabel('y / R_cl (cloud radii from box center)')
                    plt.title(Path(result['file']).name)
                    plt.grid(alpha=0.3)
                    plt.savefig(per_png, dpi=150)
                    plt.close()
                results.append(result)
                continue
            except Exception as e:
                print(f'WARNING: failed to load {per_npz}: {e} -- recomputing from HDF5')

        # read_hdf5 expects filepath to be the input file (e.g., strat.in),
        # not the directory. Prefer strat.in if present, otherwise fall back
        # to passing None so the reader will search relative locations.
        if strat_file.exists():
            reader_path = str(strat_file)
        else:
            reader_path = None
        data = read_hdf5(f, fields=['rho', 'vel1', 'T'], n_jobs=n_jobs, filepath=reader_path)

        # arrays have shape (nz, ny, nx) where axis1 is the vertical (x2)
        rho = data['rho']
        vel1 = data['vel1']
        T = data['T']

        # cell sizes (physical)
        x_vals = np.unique(data['x1'][0,0,:])
        y_vals = np.unique(data['x2'][0,:,0])
        z_vals = np.unique(data['x3'][:,0,0])
        dx = unique_spacing(x_vals)
        dy = unique_spacing(y_vals)
        dz = unique_spacing(z_vals)
        cell_volume = dx * dy * dz

        # hot mask
        hot_mask = T > hot_temp

        # vicinity selection: dict with keys 'x1_center','x2_center','x3_center' and halfwidths in same units
        if vicinity is None:
            # default: whole domain
            region_mask = np.ones_like(hot_mask, dtype=bool)
        else:
            x1c = vicinity.get('x1_center', np.mean(x_vals))
            x2c = vicinity.get('x2_center', np.mean(y_vals))
            x3c = vicinity.get('x3_center', np.mean(z_vals))
            hx = vicinity.get('hx', np.max(x_vals)-np.min(x_vals))
            hy = vicinity.get('hy', np.max(y_vals)-np.min(y_vals))
            hz = vicinity.get('hz', np.max(z_vals)-np.min(z_vals))
            # build coordinate arrays from data['x1'], etc (shape nz,ny,nx)
            X1 = data['x1']
            X2 = data['x2']
            X3 = data['x3']
            region_mask = (np.abs(X1 - x1c) <= hx) & (np.abs(X2 - x2c) <= hy) & (np.abs(X3 - x3c) <= hz)

        hot_in_region = hot_mask & region_mask
        hot_volume = float(np.count_nonzero(hot_in_region) * cell_volume)

        # vx dispersion profile: std of vel1 over x (axis2) and z (axis0) for each y -> length ny
        y_coords = np.unique(data['x2'][0,:,0])  # positions in cm
        ny = y_coords.size
        sigma_v = np.zeros(ny, dtype=float)
        # compute per-y dispersion using only hot cells when available
        for j in range(ny):
            mask_j = hot_mask[:, j, :]
            vals = vel1[:, j, :][mask_j]
            if vals.size > 0:
                sigma_v[j] = float(np.std(vals))
            else:
                sigma_v[j] = float(np.std(vel1[:, j, :]))

        # Convert velocity dispersion to Mach number using StratifiedBox if available
        if strat is not None:
            c_s_hot = strat._get_c_s(hot_temp)  # cm/s
            mach_profile = sigma_v / c_s_hot
        else:
            mach_profile = sigma_v

        # Convert y_coords to distance from box center in units of cloud radii
        # data['x2'] is in cm; compute center and cloud radius in cm
        center_y = 0.5 * (np.min(y_coords) + np.max(y_coords))
        if strat is not None:
            r_cl_cm = strat.r_cloud_inserted * strat.code_length_cgs
            y_in_radii = (y_coords - center_y) / r_cl_cm
        else:
            y_in_radii = (y_coords - center_y)

        result = {'file': f, 'hot_volume': hot_volume, 'vx_profile': mach_profile, 'y': y_in_radii}

        # save per-snapshot numeric results and figure immediately if outdir provided
        if outdir is not None:
            per_npz = outdir / f'snapshot_{snapshot_base}.npz'
            per_png = outdir / f'vx_profile_{snapshot_base}.png'
            try:
                np.savez_compressed(per_npz, snapshot_file=result['file'], hot_volume=result['hot_volume'], vx_profile=result['vx_profile'], y=result['y'])
            except Exception as e:
                print(f'WARNING: failed saving {per_npz}: {e}')
            try:
                plt.figure()
                plt.plot(result['vx_profile'], result['y'], '-o')
                plt.xlabel('Mach (v / c_s_hot)')
                plt.ylabel('y / R_cl (cloud radii from box center)')
                plt.title(Path(result['file']).name)
                plt.grid(alpha=0.3)
                plt.savefig(per_png, dpi=150)
                plt.close()
            except Exception as e:
                print(f'WARNING: failed saving figure {per_png}: {e}')

        results.append(result)

    return results


def save_and_plot(results, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # summary hot volume vs snapshot index
    hot_vols = [r['hot_volume'] for r in results]
    times = list(range(len(results)))
    plt.figure()
    plt.plot(times, hot_vols, '-o')
    plt.xlabel('snapshot index')
    plt.ylabel('hot volume [code length^3]')
    plt.grid(alpha=0.3)
    plt.savefig(outdir / 'hot_volume.png', dpi=150)
    plt.close()

    # save numeric results (aggregate)
    np.savez(outdir / 'snapshot_profiles.npz', results=results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', help='Run directory that contains snapshots (or pass path to input file dir)')
    parser.add_argument('--pattern', default='out/parthenon.prim.*.phdf', help='glob pattern for snapshots inside run_dir')
    parser.add_argument('--hot-temp', type=float, default=1e6, help='Temperature threshold (K) for hot gas')
    parser.add_argument('--n-jobs', type=int, default=4, help='parallel jobs for block reads')
    parser.add_argument('--outdir', default='snapshot_plots', help='output directory for plots')
    parser.add_argument('--vicinity-halfwidth', type=float, default=None,
                        help='half-width (in physical units) for vicinity box around domain center; if omitted uses full domain')
    args = parser.parse_args()

    vicinity = None
    if args.vicinity_halfwidth is not None:
        # center = domain center (will be computed inside process)
        h = args.vicinity_halfwidth
        vicinity = {'hx': h, 'hy': h, 'hz': h}

    results = process_snapshot(args.run_dir, args.pattern, args.hot_temp, vicinity=vicinity, n_jobs=args.n_jobs, outdir=args.outdir)
    save_and_plot(results, args.outdir)


if __name__ == '__main__':
    main()
