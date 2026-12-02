"""
Turbulent box simulation setup and utilities.

Handles initialization and adjustment of turbulent simulations.
"""

import math
import numpy as np
import utils as ut
from cooling import initialize_cooling_constants, get_l_shatter, load_cooling_table, get_t_cool_n
import os
import re
import astropy.units as u


class TurbulentBox:
    """
    Setup and management for turbulent box simulations.
    
    Handles turbulent simulations with and without stratification.
    """
    
    def __init__(self, filename_input, dir):
        """
        Initialize the TurbulentBox simulation.
        
        Parameters
        ----------
        filename_input : str
            Path to the input file
        dir : str
            Directory containing the input file
        """
        self.filename = filename_input
        self.dir = dir
        self.reader = ut.AthenaPKInputFileReader(filename_input)
        self._initialize_constants()
        self._load_cooling_table(dir)
        self._load_simulation_parameters()
        self._set_t_corr()

    def _initialize_constants(self):
        """Initialize physical constants from input file."""
        self.gamma = float(self.reader.get('hydro', 'gamma'))
        He_mass_fraction = float(self.reader.get('hydro', 'He_mass_fraction'))
        self.m_H = 1.0 / (1 - He_mass_fraction)
        self.mu = 1 / (2 * (1 - He_mass_fraction) + He_mass_fraction * 3 / 4)
        self.mbar = self.mu * ut.constants.uam

        self.code_length_cgs = float(self.reader.get('units', 'code_length_cgs'))
        self.code_time_cgs = float(self.reader.get('units', 'code_time_cgs'))
        self.code_mass_cgs = float(self.reader.get('units', 'code_mass_cgs'))
        
        # Initialize cooling module with these constants
        initialize_cooling_constants(self.gamma, self.mbar, self.mu, self.m_H)

    def _load_cooling_table(self, dir):
        """
        Load cooling table from file path specified in input.
        
        Parameters
        ----------
        dir : str
            Directory containing the cooling table
        """
        rel_path = self.reader.get('cooling', 'table_filename')
        cooling_table_path = os.path.abspath(os.path.join(dir, rel_path))
        load_cooling_table(cooling_table_path)

    def _lambda_units_from_slurm(self):
        slurm_paths = []
        for base_dir in (self.dir, os.path.dirname(self.filename)):
            if base_dir:
                path = os.path.join(base_dir, "slurm")
                if path not in slurm_paths:
                    slurm_paths.append(path)

        for slurm_file in slurm_paths:
            try:
                with open(slurm_file) as handle:
                    for line in handle:
                        stripped = line.lstrip()
                        if not stripped.startswith("srun "):
                            continue
                        match = re.search(r"(?:^|\s)cooling/lambda_units_cgs=([^\s]+)", stripped)
                        if match is not None:
                            return float(match.group(1))
            except FileNotFoundError:
                continue
        return None

    def _get_lambda_units(self):
        slurm_value = self._lambda_units_from_slurm()
        if slurm_value is not None:
            return slurm_value
        return float(self.reader.get("cooling", "lambda_units_cgs"))

    def _load_simulation_parameters(self):
        """Load stratified box parameters from input file."""
        self.r_cloud_inserted = float(self.reader.get('problem/turbulence', 'inject_blob_radius_0'))
        self.cloud_rho = float(self.reader.get('problem/turbulence', 'rho0')) * 100 
        self.T_cloud = 1e4
        self.chi = float(self.reader.get('problem/turbulence', 'chi_inserted_cloud', default=100))
        self.mach = float(self.reader.get('problem/turbulence', 'Mach_drive'))

        self.code_mass_cgs = float(self.reader.get('units', 'code_mass_cgs'))
        self.code_length_cgs = float(self.reader.get('units', 'code_length_cgs'))
        self.code_time_cgs = float(self.reader.get('units', 'code_time_cgs'))

    def _compute_t_r_eddy(self, T0):
        """Compute the cloud-scale eddy time, matching StratifiedBox."""
        Lxmin = float(self.reader.get('parthenon/mesh', 'x1min'))
        Lxmax = float(self.reader.get('parthenon/mesh', 'x1max'))
        mach = float(self.reader.get('problem/turbulence', 'Mach_drive'))
        vs = self._get_c_s(T0) * mach
        Lx_over_rcl = (Lxmax - Lxmin) / 2 / self.r_cloud_inserted
        return (
            self.r_cloud_inserted
            * self.code_length_cgs
            / vs
            / (Lx_over_rcl)**-0.333333
            * (self.chi)**0.5
        )

    def _get_c_s(self, T):
        """
        Calculate sound speed.
        
        Parameters
        ----------
        T : float
            Temperature in Kelvin
            
        Returns
        -------
        float
            Sound speed in cm/s
        """
        return np.sqrt(self.gamma * ut.constants.kb * T / self.mbar)

    def _scale_mesh(self, axis_scaling):
        """Scale mesh dimensions by a factor."""
        for axis in ['x1', 'x2', 'x3']:
            self.reader.change_aspect_xlim('parthenon/mesh', f'{axis}min', axis_scaling)
            self.reader.change_aspect_xlim('parthenon/mesh', f'{axis}max', axis_scaling)
        self.reader.save()

    def _enforce_cartesian_grid(self):
        """Enforce a Cartesian grid by adjusting y-axis to match x-axis cell size."""
        nx1 = int(self.reader.get('parthenon/mesh', 'nx1'))
        nx2 = int(self.reader.get('parthenon/mesh', 'nx2'))
        xmin1, xmax1 = float(self.reader.get('parthenon/mesh', 'x1min')), float(self.reader.get('parthenon/mesh', 'x1max'))
        xmin2, xmax2 = float(self.reader.get('parthenon/mesh', 'x2min')), float(self.reader.get('parthenon/mesh', 'x2max'))
        cell_size_x = (xmax1 - xmin1) / nx1
        cell_size_y = (xmax2 - xmin2) / nx2
        y_adjustment = cell_size_x * nx2 - (xmax2 - xmin2)
        self.reader.set_('parthenon/mesh', 'x2max', (xmax2 + abs(xmax2)/(xmax2 - xmin2)*y_adjustment))
        self.reader.set_('parthenon/mesh', 'x2min', (xmin2 - abs(xmin2)/(xmax2 - xmin2)*y_adjustment))
        self.reader.save()

    def _set_t_corr(self):
        """Set turbulence correlation time and output parameters (simple turbulence box)."""
        p0 = float(self.reader.get('problem/turbulence', 'p0')) * self.code_mass_cgs / self.code_length_cgs / self.code_time_cgs**2
        rho0 = float(self.reader.get('problem/turbulence', 'rho0')) * self.code_mass_cgs / self.code_length_cgs**3
        T0 = p0 / (rho0 * ut.constants.kb / self.mbar)  # Initial temperature in K
        mach = float(self.reader.get('problem/turbulence', 'Mach_drive'))
        k_peak = float(self.reader.get('problem/turbulence', 'kpeak'))
        Lymin, Lymax = float(self.reader.get('parthenon/mesh', 'x1min')), float(self.reader.get('parthenon/mesh', 'x1max'))
        code_velocity_cgs = self.code_length_cgs / self.code_time_cgs
        L_box = Lymax - Lymin
        cs = self._get_c_s(T0)  # Sound speed in the medium
        v_turb = cs * mach / code_velocity_cgs
        print("This is T0: ", T0)
        print("this is v_turb: ", v_turb)

        L_drive = L_box / k_peak
        t_eddy = L_drive / v_turb
        accel_rms = v_turb**2 / L_drive 

        tlim = 20 * t_eddy 
        dt_hst = 0.0001 * t_eddy
        dt_hdf = 0.5 * t_eddy
        dt_rst = 0.5 * t_eddy 
        t_injec = 3 * t_eddy
        
        self.reader.set_('problem/turbulence', 'inject_once_at_time',  t_injec)
        self.reader.set_('problem/turbulence', 'rescale_once_at_time',  t_injec)
        self.reader.set_('problem/turbulence', 'rescale_to_rms_Ms',  mach)
        self.reader.set_('cooling', 'start_time', t_injec)
        self.reader.set_('problem/turbulence', 'corr_time', t_eddy)
        self.reader.set_('problem/turbulence', 'accel_rms', accel_rms)
        self.reader.set_('parthenon/time', 'tlim', tlim)
        self.reader.set_('parthenon/output1', 'dt', dt_hst)
        self.reader.set_('parthenon/output2', 'dt', dt_hdf)
        self.reader.set_('parthenon/output3', 'dt', dt_rst)
        self.reader.save()

        print(f"Driving correlation time set to {t_eddy:.3e} Myr")

        self.t_eddy = t_eddy  # Store for external access
        self.t_cc = self._compute_t_r_eddy(T0)
        self.t_r_eddy = self.t_cc


    def _set_t_corr_stratified(self):
        """Set turbulence correlation time and output parameters (stratified turbulence box)."""
        T0 = float(self.reader.get('problem/stratified_box', 'T_base'))
        mach = float(self.reader.get('problem/turbulence', 'Mach_drive'))
        k_peak = float(self.reader.get('problem/turbulence', 'kpeak'))
        Lymin, Lymax = float(self.reader.get('parthenon/mesh', 'x2min')), float(self.reader.get('parthenon/mesh', 'x2max'))
        L_box = Lymax - Lymin
        cs = self._get_c_s(T0)  # Sound speed in the medium
        v_turb = cs * mach
        dfloor = 1e-24 * 0.01

        L_drive = L_box / k_peak
        t_eddy = L_drive / v_turb
        accel_rms = v_turb**2 / L_drive 

        t_injec = 4 * t_eddy
        self.t_inject = t_injec
        tlim =  10 * t_injec
        dt_hst = 0.001 * t_eddy
        dt_hdf = 0.1 * t_eddy
        dt_rst = 1 * t_eddy

        self.reader.set_('problem/turbulence', 'corr_time', t_injec)
        self.reader.set_('hydro', 'dfloor', dfloor)
        self.reader.set_('problem/turbulence', 'accel_rms', accel_rms)
        self.reader.set_('parthenon/time', 'tlim', tlim)
        self.reader.set_('parthenon/output1', 'dt', dt_hst)
        self.reader.set_('parthenon/output2', 'dt', dt_hdf)
        self.reader.set_('parthenon/output3', 'dt', dt_rst)
        self.reader.save()
        print("this is dt_hdf: ", dt_hdf)
        print(f"Driving correlation time set to {t_eddy:.3e} s")


    def state_ICs(self):
        """Print the current state of the initial conditions."""
        Lambda_units = self._get_lambda_units()
        print(f"Cooling function units: {Lambda_units:.3e} erg cm^3 / s")
        Lx = float(self.reader.get('parthenon/mesh', 'x1max')) - float(self.reader.get('parthenon/mesh', 'x1min'))
        p0 = float(self.reader.get('problem/turbulence', 'p0')) * self.code_mass_cgs / self.code_length_cgs / self.code_time_cgs**2
        rho0 = float(self.reader.get('problem/turbulence', 'rho0')) * self.code_mass_cgs / self.code_length_cgs**3
        chi_inserted_cloud = float(self.reader.get('problem/turbulence', 'chi_inserted_cloud'))
        T0 = p0 / (rho0 * ut.constants.kb / self.mbar)  # Initial temperature in K
        mach = float(self.reader.get('problem/turbulence', 'Mach_drive'))
        dx = (float(self.reader.get('parthenon/mesh', 'x1max')) - float(self.reader.get('parthenon/mesh', 'x1min'))) / int(self.reader.get('parthenon/mesh', 'nx1'))
        rcl = float(self.reader.get('problem/turbulence', 'inject_blob_radius_0'))
        cloud_position = list(float(i) for i in self.reader.get('problem/turbulence', 'inject_blob_loc_0')[1:-1].split(","))
        cs = self._get_c_s(T0)  # Sound speed in the medium
        v_turb = cs * mach
        tgrow = chi_inserted_cloud * np.sqrt(get_t_cool_n(T0 / (chi_inserted_cloud), rho0 * chi_inserted_cloud / self.mbar, self.mbar)*Lambda_units * rcl * self.code_length_cgs / v_turb) 

        print("Current Initial Conditions:")
        print(f"  Density: {rho0:.3e} g/cm^3")
        print(f"  Pressure: {p0:.3e} dyne/cm^2")
        print(f"  Temperature: {T0:.3e} K")
        print(f"  Mean Molecular Weight: {self.mbar:.3e} g")
        print(f"  Sound Speed: {cs:.3e} cm/s")
        print(f"  Turbulent Velocity: {v_turb:.3e} cm/s (Mach {mach}) \n")

        print(f"  Density of the cloud: {rho0/self.mbar * 100:.3e} cm^-3")
        print(f" This is l_shatter: {get_l_shatter(p0, self.mbar)[0] / ut.constants.pc_to_cm:.3e} pc")
        print(f"  Cooling Time: {get_t_cool_n(T0 / (chi_inserted_cloud), rho0 * (chi_inserted_cloud) / self.mbar, self.mbar) * ut.constants.s_to_Myrs * Lambda_units:.3e} Myr")
        print(f"  t_cool,mix / t_eddy = {get_t_cool_n(T0 / (chi_inserted_cloud)**0.5 , rho0 * (chi_inserted_cloud)**0.5  / self.mbar, self.mbar)*Lambda_units / self.t_cc:.3e}")
        print(f"  Cloud radius: {rcl:.3e} pc")
        print(f"  Cloud / Lshatter: {rcl * ut.constants.pc_to_cm / get_l_shatter(p0)[0] / Lambda_units:.3e} ")
        print(f"  Cloud radius / cell resolution: {rcl /dx:.3e} ")
        print(f"  Ly/cloud_r: {Lx * self.code_length_cgs / (rcl * ut.constants.pc_to_cm)}")
        print(f"  Centre - rx: {float(cloud_position[0]) - rcl}")

        print(f"  g tgrow (kms^-1):", 1e-8*tgrow / 1e5)


    def enlarge_dim(self, increase_factor, axs):
        """
        Enlarge domain dimensions.
        
        Parameters
        ----------
        increase_factor : float
            Factor by which to enlarge
        axs : list
            Axes to enlarge (1, 2, or 3)
        """
        for axis in axs:
            if axis == 2: fmin = 0; fmax = 1
            else: fmin = 0; fmax = 1
            xmin2, xmax2 = float(self.reader.get('parthenon/mesh', f'x{axis}min')), float(self.reader.get('parthenon/mesh', f'x{axis}max'))
            nx2_per_m = int(self.reader.get('parthenon/meshblock', f'nx{axis}'))
            meshblocks = int(self.reader.get('parthenon/mesh', f'nx{axis}')) / nx2_per_m
            if increase_factor > 1:
                enlarge_by = math.ceil(increase_factor * meshblocks)
            elif increase_factor <= 1:           
                enlarge_by = math.floor(increase_factor * meshblocks)
            cell_size = (xmax2 - xmin2) / int(self.reader.get('parthenon/mesh', f'nx{axis}'))
            self.reader.set_('parthenon/mesh', f'nx{axis}', nx2_per_m * enlarge_by)
            self.reader.set_('parthenon/mesh', f'x{axis}max', fmax*cell_size * nx2_per_m * enlarge_by)
            self.reader.set_('parthenon/mesh', f'x{axis}min', fmin*cell_size * nx2_per_m * enlarge_by)
            self.reader.save()
        self._enforce_cartesian_grid()

    def compute_restart_cooling_time(self):
        """Compute cooling time for restart conditions."""
        import re

        baseDir = self.filename.rsplit('/turbulence', 1)[0]
        print("Base dir: ", baseDir)
        slurm_file = os.path.join(baseDir, 'slurm')

        text = open(slurm_file).read()

        p0 = float(self.reader.get('problem/turbulence', 'p0')) * self.code_mass_cgs / self.code_length_cgs / self.code_time_cgs**2
        rho0 = float(self.reader.get('problem/turbulence', 'rho0')) * self.code_mass_cgs / self.code_length_cgs**3
        T0 = p0 / (rho0 * ut.constants.kb / self.mbar) 
        rcl = float(self.reader.get('problem/turbulence', 'inject_blob_radius_0'))
        chi = float(self.reader.get('problem/turbulence', 'inject_blob_chi_0'))
        mach = float(self.reader.get('problem/turbulence', 'Mach_drive'))

        tlim = re.search(r"parthenon/time/tlim=([0-9.eE+-]+)", text)
        lambda_units = self._get_lambda_units()
        t_cool_restart = get_t_cool_n(T0 / 10, rho0 * 10 / self.mbar) * lambda_units * ut.constants.s_to_Myrs
        print(f"Cooling time at restart conditions: {t_cool_restart:.3e} Myrs")
        print(f"tcool,mix / tcc at restart conditions: {get_t_cool_n(T0 / 10, rho0 * 10 / self.mbar)*lambda_units / (rcl * ut.constants.pc_to_cm * 10 /(mach * self._get_c_s(T0))):.3e}")
        lshatter = get_l_shatter(rho0/self.mbar * ut.constants.kb *1e6)[0] * lambda_units / ut.constants.pc_to_cm
        print(f"  Cloud / Lshatter: {rcl* ut.constants.pc_to_cm / get_l_shatter(rho0 / self.mbar * ut.constants.kb * T0)[0]/ lambda_units:.3e} ")
        print(f"lshatter at restart conditions: {lshatter:.3e} pc")
        return t_cool_restart
    
    def _parse_vector(self, value):
        if isinstance(value, (list, tuple)):
            return [float(v) for v in value]
        return [float(v.strip()) for v in str(value).strip().strip("[]").split(",") if v.strip()]

    def _format_vector(self, values):
        return ",".join(f"{value:.16g}" for value in values)

    def _scale_turbulent_geometry(self, scale_factor):
        self.reader.set_(
            "problem/turbulence",
            "inject_blob_radius_0",
            float(self.reader.get("problem/turbulence", "inject_blob_radius_0")) * scale_factor,
        )

        for dim in ["x1", "x2", "x3"]:
            self.reader.change_aspect_xlim("parthenon/mesh", f"{dim}max", scale_factor)
            self.reader.change_aspect_xlim("parthenon/mesh", f"{dim}min", scale_factor)

        n_blobs = int(self.reader.get("problem/turbulence", "inject_n_blobs", default=1))
        for i in range(n_blobs):
            key = f"inject_blob_loc_{i}"
            loc = self.reader.get("problem/turbulence", key, default=None)
            if loc is None:
                continue
            scaled_loc = [coord * scale_factor for coord in self._parse_vector(loc)]
            self.reader.set_("problem/turbulence", key, self._format_vector(scaled_loc))

    def set_tcoolmix_ratio(self, target_ratio):
        """
        Adjust cloud radius to achieve a target t_cool,mix / t_cc (eddy time),
        while scaling the box to keep resolution (dx) constant.
        """

        # --- Load current parameters ---
        Lambda_units = self._get_lambda_units()

        x1min = float(self.reader.get('parthenon/mesh', 'x1min'))
        x1max = float(self.reader.get('parthenon/mesh', 'x1max'))
        nx1   = int(self.reader.get('parthenon/mesh', 'nx1'))

        Lx = x1max - x1min
        dx = Lx / nx1

        p0 = float(self.reader.get('problem/turbulence', 'p0')) * self.code_mass_cgs / self.code_length_cgs / self.code_time_cgs**2
        rho0 = float(self.reader.get('problem/turbulence', 'rho0')) * self.code_mass_cgs / self.code_length_cgs**3
        chi = float(self.reader.get('problem/turbulence', 'chi_inserted_cloud'))
        mach = float(self.reader.get('problem/turbulence', 'Mach_drive'))

        rcl = float(self.reader.get('problem/turbulence', 'inject_blob_radius_0'))

        # --- Derived quantities ---
        T0 = p0 / (rho0 * ut.constants.kb / self.mbar)
        cs = self._get_c_s(T0)
        v_turb = cs * mach

        # --- Current ratio ---
        tcool_mix = get_t_cool_n(
            T0 / (chi)**0.5,
            rho0 * (chi)**0.5 / self.mbar,
            self.mbar
        ) * Lambda_units

        t_eddy = rcl * self.code_length_cgs * (chi)**0.5 / v_turb

        current_ratio = tcool_mix / t_eddy

        # --- Compute new radius ---
        rcl_new = rcl * (current_ratio / target_ratio)

        # --- Scale box to keep dx constant ---
        scale_factor = rcl_new / rcl

        # --- Update geometry while preserving aspect ratio and cloud resolution ---
        self._scale_turbulent_geometry(scale_factor)
        self.reader.save()

        # --- Print summary ---
        print("Updated parameters:")
        print(f"  Target ratio: {target_ratio:.3e}")
        print(f"  Old ratio: {current_ratio:.3e}")
        print(f"  New radius: {rcl_new:.3e}")

        return {
            "target_ratio": float(target_ratio),
            "old_ratio": float(current_ratio),
            "new_radius": float(rcl_new),
            "scale_factor": float(scale_factor),
        }

    def set_rcloud_lshatter(self, target_ratio):
        """
        Adjust cloud radius to achieve a target r_cloud / l_shatter,
        while scaling the box to keep resolution constant.
        """

        # --- Load parameters ---
        Lambda_units = self._get_lambda_units()

        p0 = float(self.reader.get('problem/turbulence', 'p0')) * self.code_mass_cgs / self.code_length_cgs / self.code_time_cgs**2

        rcl = float(self.reader.get('problem/turbulence', 'inject_blob_radius_0'))

        # --- Compute l_shatter ---
        l_shatter = get_l_shatter(p0)[0]  # in cm

        # --- Current ratio ---
        current_ratio = rcl * ut.constants.pc_to_cm / l_shatter / Lambda_units

        # --- New radius ---
        rcl_new = rcl * (target_ratio / current_ratio)

        # --- Scale factor ---
        scale_factor = rcl_new / rcl

        # --- Update radius ---
        self.reader.set_('problem/turbulence', 'inject_blob_radius_0', rcl_new)

        # --- Scale ALL box dimensions consistently ---
        for dim in ['x1', 'x2', 'x3']:
            self.reader.change_aspect_xlim('parthenon/mesh', f'{dim}max', scale_factor)
            self.reader.change_aspect_xlim('parthenon/mesh', f'{dim}min', scale_factor)

        self.reader.save()

        # --- Print summary ---
        print("Updated r_cloud / l_shatter:")
        print(f"  Target: {target_ratio:.3e}")
        print(f"  Old:    {current_ratio:.3e}")
        print(f"  New radius: {rcl_new:.3e}")
        print(f"  Scale factor: {scale_factor:.3e}")