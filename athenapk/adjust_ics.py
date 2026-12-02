"""
Main script for adjusting AthenaK input files and initial conditions.

This script provides a command-line interface for adjusting cloud simulations,
including single cloud-wind interactions, stratified disks, and turbulent boxes.

Usage:
    Single Cloud (ism.in):
        python adjust_ics.py check
        python adjust_ics.py adjust <ratio>
        python adjust_ics.py enlarge_y [factor]
        python adjust_ics.py enlarge_x [factor]
        python adjust_ics.py res [factor]
        python adjust_ics.py mach_shock
    
    Stratified Box (strat.in):
        python adjust_ics.py check
        python adjust_ics.py enlarge_y [factor]
        python adjust_ics.py enlarge_x [factor]
        python adjust_ics.py rescale [factor]
        python adjust_ics.py set_t <target_ratio>

    Turbulent Box (turbulence.in):
        python adjust_ics.py check
        python adjust_ics.py enlarge_y [factor]
        python adjust_ics.py enlarge_x [factor]
        python adjust_ics.py rescale [factor]
        python adjust_ics.py set_t <target_ratio>
"""

import os
import sys
from single_cloud import SingleCloudCC
from stratified_box import StratifiedBox
from turbulent_box import TurbulentBox


def main():
    """Main entry point for the script."""
    localDir = os.getcwd()
    
    # Check which type of simulation this is
    if os.path.isfile(os.path.join(localDir, "ism.in")):
        sim = SingleCloudCC(os.path.join(localDir, 'ism.in'), dir=localDir)
        _handle_single_cloud_command(sim)
        
    elif os.path.isfile(os.path.join(localDir, "strat.in")):
        sim = StratifiedBox(os.path.join(localDir, 'strat.in'), dir=localDir)
        _handle_stratified_command(sim)

    elif os.path.isfile(os.path.join(localDir, "turbulence.in")):
        sim = TurbulentBox(os.path.join(localDir, 'turbulence.in'), dir=localDir)
        _handle_turbulence_command(sim)
    
    else:
        print("Error: None of 'ism.in', 'strat.in', or 'turbulence.in' found in current directory.")
        sys.exit(1)


def _handle_single_cloud_command(sim):
    """Handle commands for single cloud simulations."""
    if len(sys.argv) < 2:
        print("Error: No command provided. See help documentation.")
        sys.exit(1)
    
    command = str.lower(sys.argv[1])
    
    if command == "check":
        sim._modify_shock_mach()
        sim.state_ICs()
    elif command == "adjust":
        if len(sys.argv) < 3:
            print("Error: 'adjust' requires a ratio argument.")
            sys.exit(1)
        sim.reset_survival(float(sys.argv[2]), 8)
    elif command == "enlarge_y":
        factor = float(sys.argv[2]) if len(sys.argv) == 3 else 1
        sim.enlarge_dim(increase_factor=factor, axs=[2])
    elif command == "enlarge_x":
        factor = float(sys.argv[2]) if len(sys.argv) == 3 else 1
        sim.enlarge_dim(increase_factor=factor, axs=[1, 3])
    elif command == "res":
        factor = float(sys.argv[2]) if len(sys.argv) == 3 else 8
        sim.set_rin_res(resol_factor=factor)
    elif command == "mach_shock":
        sim._modify_shock_mach()
    else:
        print(f"Error: Unknown command '{command}'")
        print("Available commands: check, adjust, enlarge_y, enlarge_x, res, mach_shock")
        sys.exit(1)


def _handle_stratified_command(sim):
    """Handle commands for stratified box simulations."""
    if len(sys.argv) < 2:
        print("Error: No command provided. See help documentation.")
        sys.exit(1)
    
    command = str.lower(sys.argv[1])
    
    if command == "check":
        sim._enforce_cartesian_grid()
        sim.stateICs()
        sponge = sim.configure_turbulence_sponge(width_fraction=0.1, save_input=True)
        print(
            f"Updated turbulence sponge: width={sponge['sponge_width']:.6e}, "
            f"damp_rate={sponge['sponge_damp_rate']:.6e} (Ly={sponge['ly']:.6e})"
        )
        
    elif command == "enlarge_y":
        factor = float(sys.argv[2]) if len(sys.argv) == 3 else 1
        sim.enlarge_dim(increase_factor=factor, axs=[2])
    elif command == "enlarge_x":
        factor = float(sys.argv[2]) if len(sys.argv) == 3 else 1
        sim.enlarge_dim(increase_factor=factor, axs=[1, 3])
    elif command == "rescale":
        factor = float(sys.argv[2]) if len(sys.argv) == 3 else 8
        sim.set_rin_res(resol_factor=factor)
    elif command == "cooling":
        sim.compute_restart_cooling_time()
    elif command == "set_y":
        sim.set_y(float(sys.argv[2])*1000)
    elif command == "radius":
        sim.radius(float(sys.argv[2]))
    elif command == "set_t":
        if len(sys.argv) < 3:
            print("Error: 'set_t' requires a target ratio argument.")
            sys.exit(1)
        result = sim.set_y_from_tcool_mix_over_teddy(float(sys.argv[2]))
        print(
            f"set_t result: y={result['y']:.6e}, env_rho={result['env_rho']:.6e}, "
            f"achieved_ratio={result['achieved_ratio']:.6e}, abs_error={result['abs_error']:.6e}"
        )
    else:
        print(f"Error: Unknown command '{command}'")
        print("Available commands: check, enlarge_y, enlarge_x, rescale, cooling, set_y, radius, set_t")
        sys.exit(1)

def _handle_turbulence_command(sim):
    """Handle commands for stratified box simulations."""
    if len(sys.argv) < 2:
        print("Error: No command provided. See help documentation.")
        sys.exit(1)
    
    command = str.lower(sys.argv[1])
    
    if command == "check":
        sim._enforce_cartesian_grid()
        sim.state_ICs()
    elif command == "enlarge_y":
        factor = float(sys.argv[2]) if len(sys.argv) == 3 else 1
        sim.enlarge_dim(increase_factor=factor, axs=[2])
    elif command == "enlarge_x":
        factor = float(sys.argv[2]) if len(sys.argv) == 3 else 1
        sim.enlarge_dim(increase_factor=factor, axs=[1, 3])
    elif command == "rescale":
        factor = float(sys.argv[2]) if len(sys.argv) == 3 else 8
        sim.set_rin_res(resol_factor=factor)
    elif command == "cooling":
        sim.compute_restart_cooling_time()
    elif command in ("set_t", "sett"):
        if len(sys.argv) < 3:
            print("Error: 'set_t' requires a target ratio argument.")
            sys.exit(1)
        result = sim.set_tcoolmix_ratio(float(sys.argv[2]))
        print(
            f"set_t result: target_ratio={result['target_ratio']:.6e}, "
            f"old_ratio={result['old_ratio']:.6e}, new_radius={result['new_radius']:.6e}, "
            f"scale_factor={result['scale_factor']:.6e}"
        )
    elif command == "lshatter":
        factor = float(sys.argv[2]) if len(sys.argv) == 3 else 500
        sim.set_rcloud_lshatter(factor)
    else:
        print(f"Error: Unknown command '{command}'")
        print("Available commands: check, enlarge_y, enlarge_x, rescale, cooling, set_t, sett, lshatter")
        sys.exit(1)


if __name__ == "__main__":
    main()
