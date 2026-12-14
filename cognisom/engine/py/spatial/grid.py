"""
Spatial Grid
============

3D grid for cell positions and molecular diffusion.

Features:
- 3D voxel grid
- Diffusible fields (O2, glucose, cytokines)
- PDE solvers for diffusion
- Cell-environment interactions
"""

import logging

import numpy as np
from typing import Tuple, List, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

log = logging.getLogger(__name__)


def _no_flux_laplacian(field: np.ndarray) -> np.ndarray:
    """The unscaled 7-point Laplacian with a genuine no-flux boundary.

    ``mode="edge"`` sets each ghost cell equal to the boundary cell it
    borders, so the difference across every outer face is exactly zero: no
    material crosses the boundary, and summing the result over the domain
    telescopes to zero. That is what makes the caller's update conserve
    mass, as opposed to computing a periodic update with ``np.roll`` and
    then overwriting the faces, which is what this replaced.

    In the INTERIOR the stencil is the same as
    ``gpu/diffusion.py::_laplacian_cpu`` -- neighbours minus six times the
    centre, with no ``dx**2`` -- so the two take the same coefficient. They
    differ at the boundary on purpose: that one writes zero on all six
    faces, freezing them, which lets material cross into a boundary whose
    own value never changes. This one is no-flux, so nothing crosses.
    """
    p = np.pad(field, 1, mode="edge")
    return (
        p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1] +
        p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1] +
        p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2] -
        6.0 * p[1:-1, 1:-1, 1:-1]
    )


@dataclass
class GridConfig:
    """Configuration for spatial grid"""
    size: Tuple[int, int, int] = (100, 100, 100)  # voxels
    resolution: float = 10.0  # μm per voxel
    
    # Diffusion coefficients (μm²/s)
    D_oxygen: float = 2000.0
    D_glucose: float = 600.0
    D_cytokine: float = 100.0
    
    # Initial concentrations
    oxygen_init: float = 0.21  # 21% O2
    glucose_init: float = 5.0  # 5 mM


class SpatialGrid:
    """
    3D spatial grid for cell simulation
    
    Manages:
    - Cell positions
    - Diffusible molecules (O2, glucose, cytokines)
    - Diffusion dynamics
    - Cell-environment interactions
    """
    
    def __init__(self, config: Optional[GridConfig] = None):
        if config is None:
            config = GridConfig()
        
        self.config = config
        self.size = config.size
        self.resolution = config.resolution
        
        # Physical dimensions (μm)
        self.dimensions = tuple(s * config.resolution for s in config.size)
        
        # Cell occupancy grid (cell IDs, -1 = empty)
        self.cells = np.full(config.size, -1, dtype=np.int32)
        
        # Diffusible fields
        self.oxygen = np.ones(config.size, dtype=np.float32) * config.oxygen_init
        self.glucose = np.ones(config.size, dtype=np.float32) * config.glucose_init
        self.growth_factors = np.zeros(config.size, dtype=np.float32)
        self.cytokines = np.zeros(config.size, dtype=np.float32)
        
        # Cell positions (for tracking)
        self.cell_positions = {}  # cell_id -> (x, y, z)

        # Rate limit for the under-diffusion warning, per grid. Both
        # reference solvers carry one (``_under_diffused_warned`` in
        # gpu/diffusion.py, ``_cfl_warned`` in SpatialField) because the
        # condition is a property of the parameters, not of the step: once
        # it holds it holds for every call, and the shipped dt=0.01 h is
        # over the cap, so an unguarded warning would print four lines per
        # step for the whole run.
        self._under_diffused_warned = False

        print(f"Created spatial grid:")
        print(f"  Size: {config.size} voxels")
        print(f"  Resolution: {config.resolution} μm/voxel")
        print(f"  Physical size: {self.dimensions[0]:.0f} × {self.dimensions[1]:.0f} × {self.dimensions[2]:.0f} μm")
        print(f"  Volume: {self.dimensions[0] * self.dimensions[1] * self.dimensions[2] / 1e9:.2f} mm³")
    
    def add_cell(self, cell_id: int, position: Tuple[float, float, float]):
        """Add cell at physical position (μm)"""
        # Convert to voxel coordinates
        voxel = self.position_to_voxel(position)
        
        if self.is_valid_voxel(voxel):
            x, y, z = voxel
            self.cells[x, y, z] = cell_id
            self.cell_positions[cell_id] = position
    
    def remove_cell(self, cell_id: int):
        """Remove cell from grid"""
        if cell_id in self.cell_positions:
            position = self.cell_positions[cell_id]
            voxel = self.position_to_voxel(position)
            x, y, z = voxel
            self.cells[x, y, z] = -1
            del self.cell_positions[cell_id]
    
    def position_to_voxel(self, position: Tuple[float, float, float]) -> Tuple[int, int, int]:
        """Convert physical position (μm) to voxel indices"""
        return tuple(int(p / self.resolution) for p in position)
    
    def voxel_to_position(self, voxel: Tuple[int, int, int]) -> Tuple[float, float, float]:
        """Convert voxel indices to physical position (μm)"""
        return tuple((v + 0.5) * self.resolution for v in voxel)
    
    def is_valid_voxel(self, voxel: Tuple[int, int, int]) -> bool:
        """Check if voxel is within grid bounds"""
        return all(0 <= v < s for v, s in zip(voxel, self.size))
    
    def diffuse_field(self, field: np.ndarray, D: float, dt: float) -> np.ndarray:
        """Solve ∂C/∂t = D∇²C by explicit finite difference. ``dt`` is HOURS.

        Two defects lived here. Only the first has an analogue in the
        product's own solver, and it is worth being exact about that, since
        an earlier draft of this docstring overstated it:

        The product diffuses through ``SpatialField.update`` in
        ``cognisom/modules/spatial_module.py`` -- that is what the dashboard
        builds. ``cognisom/gpu/diffusion.py`` is a GPU stand-in installed
        over it by ``GPUOrchestrator._patch_spatial``, and only when
        ``config.use_gpu`` is set and the orchestrator succeeds. Both of
        those carry a sub-division policy and a comment about having once
        lacked one; neither says anything about a boundary defect, and
        ``gpu/diffusion.py::_laplacian_cpu`` in fact still zeroes all six
        faces -- a frozen boundary, which does not conserve mass either.
        Defect 2 below was therefore never diagnosed anywhere in this tree.

        Defect 1's analogue is also not identical: the product solver's old
        code took ONE step at the full requested dt and was UNSTABLE ("a
        diffusion number of 2.0 against a limit of 1/6", whose oscillation
        the non-negative clamp turned into 12x mass creation per call). The
        code here discarded dt instead, and was stable.

        1. An over-limit step was REPLACED by a stable one instead of being
           SUB-CYCLED, so the field advanced ``dt_stable * 0.5`` seconds no
           matter what was asked. Measured: ``dt=0.0005`` h and ``dt=24`` h
           returned BYTE-IDENTICAL arrays, as did every value between. The
           caller's time step did nothing at all.

        2. The interior was updated with ``np.roll``, which WRAPS -- a
           periodic boundary -- and the six faces were then OVERWRITTEN with
           copies of their neighbours, a Neumann boundary applied by
           assignment. Two incompatible conditions in one function, the
           second of which does not conserve mass. Measured: a field loaded
           on the index-0 face lost 83.3% of it in a SINGLE call (1000.0 ->
           166.67), and an interior blob GREW past its initial mass by the
           fourth call.

        The no-flux condition now lives in the stencil instead: ``np.pad``
        with ``mode="edge"`` makes each ghost cell equal its boundary cell,
        so the gradient across every face is exactly zero and the discrete
        Laplacian sums to zero over the domain. Mass is then conserved to
        rounding rather than by overwriting afterwards.

        The CFL policy is deliberately NOT restated here. ``SpatialField``
        owns it; a second copy is how two solvers drift apart, which is the
        very thing that left this function wrong while its twin was fixed.
        """
        # Imported inside the function, not at module scope: this keeps
        # `import grid` from pulling in the modules package (and Warp) for
        # callers that only want the occupancy grid.
        from cognisom.modules.spatial_module import SpatialField

        dt_seconds = dt * SpatialField.SECONDS_PER_HOUR
        if D <= 0.0 or dt_seconds <= 0.0:
            return np.array(field, dtype=float, copy=True)

        # An all-zero field is an exact fixed point of pure diffusion: there
        # is no source or sink term here, so the loop below would spend up
        # to MAX_SUBSTEPS Laplacians returning zeros. Both reference solvers
        # short-circuit this for the same reason, and SpatialField's comment
        # names the case exactly -- the cytokine field is driven by nobody.
        # ``cytokines`` and ``growth_factors`` are allocated as zeros here
        # and neither shipped caller ever secretes into them, so without
        # this guard half of every step_diffusion is spent diffusing zeros
        # and warning about having under-diffused them.
        if not field.any():
            return np.array(field, dtype=float, copy=True)

        dx = self.resolution
        # Dimensionless diffusion number: the stencil below is the UNSCALED
        # 7-point Laplacian, so dx**2 is divided out here once.
        diffusion_number = D * dt_seconds / (dx ** 2)
        max_stable = SpatialField.CFL_LIMIT_3D * SpatialField.CFL_SAFETY

        n_sub = max(1, int(np.ceil(diffusion_number / max_stable)))
        coeff = diffusion_number / n_sub

        if n_sub > SpatialField.MAX_SUBSTEPS:
            # Degrade numerically as SpatialField and gpu/diffusion.py do:
            # run the cap's worth of STABLE sub-steps and under-diffuse,
            # rather than spreading an over-limit coefficient across capped
            # sub-steps, which would leave every one of them unstable.
            #
            # Warn ONCE per grid, as both of those also do. Whether the cap
            # binds is fixed by D, dx and dt, so it either never holds or
            # holds on every call; the shipped dt=0.01 h is over it for
            # oxygen and glucose both, which is four lines a step for the
            # length of the run if this is not guarded.
            if not self._under_diffused_warned:
                self._under_diffused_warned = True
                log.warning(
                    "diffuse_field under-diffused: dt=%.4g h needs %d "
                    "sub-steps at D=%.4g um^2/s and dx=%.4g um, capped at "
                    "%d, so this call advances %.2f%% of the requested time. "
                    "Ask for a smaller dt. (Warned once per grid.)",
                    dt, n_sub, D, dx, SpatialField.MAX_SUBSTEPS,
                    100.0 * SpatialField.MAX_SUBSTEPS * max_stable
                    / diffusion_number,
                )
            n_sub = SpatialField.MAX_SUBSTEPS
            coeff = max_stable

        out = np.array(field, dtype=float, copy=True)
        for _ in range(n_sub):
            out += coeff * _no_flux_laplacian(out)

        return out

    def step_diffusion(self, dt: float = 0.01):
        """Update all diffusible fields"""
        self.oxygen = self.diffuse_field(self.oxygen, self.config.D_oxygen, dt)
        self.glucose = self.diffuse_field(self.glucose, self.config.D_glucose, dt)
        self.cytokines = self.diffuse_field(self.cytokines, self.config.D_cytokine, dt)
        self.growth_factors = self.diffuse_field(self.growth_factors, self.config.D_cytokine, dt)
    
    def consume_at_position(self, position: Tuple[float, float, float], 
                           amount_o2: float, amount_glucose: float):
        """Cell consumes nutrients at position"""
        voxel = self.position_to_voxel(position)
        if self.is_valid_voxel(voxel):
            x, y, z = voxel
            self.oxygen[x, y, z] = max(0, self.oxygen[x, y, z] - amount_o2)
            self.glucose[x, y, z] = max(0, self.glucose[x, y, z] - amount_glucose)
    
    def secrete_at_position(self, position: Tuple[float, float, float],
                           cytokine_amount: float = 0.0,
                           growth_factor_amount: float = 0.0):
        """Cell secretes molecules at position"""
        voxel = self.position_to_voxel(position)
        if self.is_valid_voxel(voxel):
            x, y, z = voxel
            self.cytokines[x, y, z] += cytokine_amount
            self.growth_factors[x, y, z] += growth_factor_amount
    
    def get_concentration_at_position(self, position: Tuple[float, float, float],
                                     field: str = 'oxygen') -> float:
        """Get concentration of field at position"""
        voxel = self.position_to_voxel(position)
        if not self.is_valid_voxel(voxel):
            return 0.0
        
        x, y, z = voxel
        
        if field == 'oxygen':
            return self.oxygen[x, y, z]
        elif field == 'glucose':
            return self.glucose[x, y, z]
        elif field == 'cytokines':
            return self.cytokines[x, y, z]
        elif field == 'growth_factors':
            return self.growth_factors[x, y, z]
        else:
            return 0.0
    
    def get_statistics(self) -> dict:
        """Get grid statistics"""
        return {
            'n_cells': len(self.cell_positions),
            'oxygen_mean': float(np.mean(self.oxygen)),
            'oxygen_min': float(np.min(self.oxygen)),
            'oxygen_max': float(np.max(self.oxygen)),
            'glucose_mean': float(np.mean(self.glucose)),
            'glucose_min': float(np.min(self.glucose)),
            'cytokines_total': float(np.sum(self.cytokines)),
        }
    
    def plot_slice(self, z_slice: int, field: str = 'oxygen', save_path: Optional[str] = None):
        """Plot 2D slice of field"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if field == 'oxygen':
            data = self.oxygen[:, :, z_slice]
            title = f'Oxygen Concentration (z={z_slice})'
            cmap = 'viridis'
        elif field == 'glucose':
            data = self.glucose[:, :, z_slice]
            title = f'Glucose Concentration (z={z_slice})'
            cmap = 'plasma'
        elif field == 'cytokines':
            data = self.cytokines[:, :, z_slice]
            title = f'Cytokine Concentration (z={z_slice})'
            cmap = 'hot'
        else:
            data = self.cells[:, :, z_slice]
            title = f'Cell Occupancy (z={z_slice})'
            cmap = 'tab20'
        
        im = ax.imshow(data.T, origin='lower', cmap=cmap, interpolation='nearest')
        ax.set_xlabel('X (voxels)')
        ax.set_ylabel('Y (voxels)')
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label(field.capitalize())
        
        # Mark cell positions
        if field != 'cells':
            for cell_id, pos in self.cell_positions.items():
                voxel = self.position_to_voxel(pos)
                if voxel[2] == z_slice:
                    ax.plot(voxel[0], voxel[1], 'r.', markersize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        return fig
    
    def plot_3d_cells(self, save_path: Optional[str] = None):
        """Plot 3D visualization of cell positions"""
        if not self.cell_positions:
            print("No cells to plot")
            return None
        
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Extract positions
        positions = np.array(list(self.cell_positions.values()))
        
        # Plot cells
        ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
                  c='red', marker='o', s=100, alpha=0.6)
        
        ax.set_xlabel('X (μm)')
        ax.set_ylabel('Y (μm)')
        ax.set_zlabel('Z (μm)')
        ax.set_title(f'Cell Positions (n={len(self.cell_positions)})',
                    fontsize=14, fontweight='bold')
        
        # Set equal aspect ratio
        max_range = max(self.dimensions) / 2
        mid_x = self.dimensions[0] / 2
        mid_y = self.dimensions[1] / 2
        mid_z = self.dimensions[2] / 2
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        return fig
