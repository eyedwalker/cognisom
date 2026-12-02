"""
Tissue Fidelity Evaluator (Phase 5)
===================================

Compare digital twin simulations to histology and imaging data
to measure how accurately the simulation reproduces tissue structure.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import metrics

log = logging.getLogger(__name__)


def _fmt(value: Optional[float], digits: int) -> str:
    """Render an optional metric. "not measured" is not a number, and
    printing 0.000 for it is how absence passed as agreement."""
    return "not measured" if value is None else f"{value:.{digits}f}"


@dataclass
class SpatialMetrics:
    """Spatial distribution metrics."""
    cell_density: float = 0.0           # cells per mm^2
    density_correlation: Optional[float] = None  # vs reference; None = not measured
    cluster_count: int = 0
    mean_cluster_size: float = 0.0
    nearest_neighbor_dist: float = 0.0
    ripley_k_deviation: Optional[float] = None   # None = not measured;
    #: a deviation of 0.0 is PERFECT spatial agreement, which is what
    #: the old default silently claimed on zero cells.


@dataclass
class CompositionMetrics:
    """Tissue composition metrics."""
    cell_type_distribution: Dict[str, float] = field(default_factory=dict)
    distribution_error: Optional[float] = None   # KL vs reference;
    #: None = not measured. 0.0 is a PERFECT match, so the old default
    #: scored 40 of 40 for composition on no cells at all.
    ar_positive_fraction: float = 0.0
    ki67_positive_fraction: float = 0.0
    necrotic_fraction: float = 0.0
    immune_infiltrate: float = 0.0


@dataclass
class MorphologyMetrics:
    """Morphological metrics."""
    mean_cell_diameter: Optional[float] = None   # None = not measured
    cell_diameter_std: float = 0.0
    circularity: float = 0.0            # Mean cell circularity
    aspect_ratio: float = 0.0           # Mean aspect ratio
    gland_area_fraction: float = 0.0    # For prostate tissue


@dataclass
class FidelityReport:
    """Tissue fidelity evaluation report."""
    timestamp: float = 0.0
    reference_source: str = ""          # e.g., "TCGA-PRAD-001"
    spatial_metrics: SpatialMetrics = field(default_factory=SpatialMetrics)
    composition_metrics: CompositionMetrics = field(default_factory=CompositionMetrics)
    morphology_metrics: MorphologyMetrics = field(default_factory=MorphologyMetrics)
    overall_fidelity: Optional[float] = None
    #: None when the inputs were never measured. NOT bounded to 0-100:
    #: density_correlation is unbounded below, so a badly over-dense
    #: tissue measured -147.9. See _calculate_overall_score.
    grade: str = ""                     # A-F, or "" when not gradeable
    issues: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    elapsed_sec: float = 0.0

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.time()

    def to_dict(self) -> Dict[str, Any]:
        """Export the metrics, not just the grade.

        This did not exist, and workflow/run_manager.py guarded on
        `hasattr(fidelity, "to_dict")` -- which was False -- so the saved
        eval report's "fidelity" entry was ALWAYS {} and every per-metric
        number was discarded. Only the grade survived, and the grade was
        the one value that could not vary.
        """
        def _opt(value, digits=4):
            return None if value is None else round(value, digits)

        return {
            "reference_source": self.reference_source,
            "overall_fidelity": _opt(self.overall_fidelity, 3),
            "grade": self.grade or None,
            "evaluable": self.overall_fidelity is not None,
            "spatial": {
                "cell_density": _opt(self.spatial_metrics.cell_density, 1),
                "density_correlation": _opt(
                    self.spatial_metrics.density_correlation),
                "cluster_count": self.spatial_metrics.cluster_count,
                "nearest_neighbor_dist": _opt(
                    self.spatial_metrics.nearest_neighbor_dist, 2),
                "ripley_k_deviation": _opt(
                    self.spatial_metrics.ripley_k_deviation),
            },
            "composition": {
                "cell_type_distribution":
                    self.composition_metrics.cell_type_distribution,
                "distribution_error": _opt(
                    self.composition_metrics.distribution_error),
                "immune_infiltrate": _opt(
                    self.composition_metrics.immune_infiltrate),
            },
            "morphology": {
                "mean_cell_diameter": _opt(
                    self.morphology_metrics.mean_cell_diameter, 2),
                "gland_area_fraction": _opt(
                    self.morphology_metrics.gland_area_fraction),
            },
            "issues": list(self.issues),
            "recommendations": list(self.recommendations),
            "elapsed_sec": round(self.elapsed_sec, 3),
        }

    def summary(self) -> str:
        if self.overall_fidelity is None:
            head = ("Tissue Fidelity Report (NOT EVALUABLE -- nothing was "
                    "measured; see issues below)")
        else:
            head = (f"Tissue Fidelity Report (Score: "
                    f"{self.overall_fidelity:.1f}/100, Grade: {self.grade})")
        lines = [
            head,
            f"=" * 60,
            f"Reference: {self.reference_source}",
            "",
            "Spatial Metrics:",
            f"  Cell density: {self.spatial_metrics.cell_density:.0f} cells/mm²",
            f"  Density correlation: {_fmt(self.spatial_metrics.density_correlation, 3)}",
            f"  Cluster count: {self.spatial_metrics.cluster_count}",
            "",
            "Composition:",
            f"  Distribution error (KL): {_fmt(self.composition_metrics.distribution_error, 4)}",
            f"  AR+ fraction: {self.composition_metrics.ar_positive_fraction:.1%}",
            f"  Ki67+ fraction: {self.composition_metrics.ki67_positive_fraction:.1%}",
            f"  Immune infiltrate: {self.composition_metrics.immune_infiltrate:.1%}",
            "",
            "Morphology:",
            f"  Mean cell diameter: {_fmt(self.morphology_metrics.mean_cell_diameter, 1)} µm",
            f"  Gland area fraction: {self.morphology_metrics.gland_area_fraction:.1%}",
        ]

        if self.issues:
            lines.append("")
            lines.append("Issues:")
            for issue in self.issues[:5]:
                lines.append(f"  - {issue}")

        return "\n".join(lines)


class TissueFidelityEvaluator:
    """Evaluates simulation fidelity against histology data.

    Compares spatial distributions, cell compositions, and morphology
    to reference tissue samples.
    """

    # Reference values for prostate tissue (from literature)
    PROSTATE_REFERENCE = {
        "cell_density": 2500,           # cells per mm^2
        "cell_types": {
            "luminal": 0.60,
            "basal": 0.15,
            "stromal": 0.20,
            "immune": 0.05,
        },
        "ar_positive": 0.75,
        "ki67_positive": 0.15,
        "mean_cell_diameter": 15.0,     # µm
        "gland_area_fraction": 0.40,
    }

    def __init__(
        self,
        reference_dir: str = "data/histology",
        results_dir: str = "data/eval_results"
    ) -> None:
        """Initialize the evaluator.

        Args:
            reference_dir: Directory with reference histology data
            results_dir: Directory to save results
        """
        self._reference_dir = Path(reference_dir)
        self._results_dir = Path(results_dir)
        self._results_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self,
        simulation_state: Dict,
        reference: Optional[Dict] = None,
        reference_name: str = "prostate_default"
    ) -> FidelityReport:
        """Evaluate simulation fidelity against reference.

        Args:
            simulation_state: Current simulation state
                {"cells": [...], "dimensions": [x, y, z], ...}
            reference: Reference tissue data (uses defaults if None)
            reference_name: Name of reference for reporting

        Returns:
            Fidelity report
        """
        t0 = time.time()
        report = FidelityReport(reference_source=reference_name)

        ref = reference or self.PROSTATE_REFERENCE

        # REFUSE TO GRADE WHAT WAS NEVER PASSED IN. All three
        # sub-evaluators read `state["cells"]`, and the only production
        # caller (workflow/run_manager.py) hands this
        # SimulationEngine.get_state(), which emits
        # {time, step_count, running} plus one key per registered module
        # and never a `cells` key at all. So every run that has ever been
        # evaluated scored 60.0 and graded "D", whatever the simulation
        # did -- see _calculate_overall_score for where the 60 came from.
        # A missing key must be louder than a bad score.
        cells = simulation_state.get("cells")
        if not cells:
            report.overall_fidelity = None
            report.grade = ""
            report.issues = [
                "NOT EVALUABLE: no cells were supplied. This evaluator reads "
                "simulation_state['cells'] as a list of dicts carrying at "
                "least 'position'; the state passed had keys "
                f"{sorted(simulation_state)[:12]}. An engine state keyed by "
                "module name does not satisfy that contract, so nothing was "
                "measured."
            ]
            report.recommendations = [
                "Convert the cellular module's cells to the documented shape "
                "before evaluating, or stop calling this on a raw engine "
                "state. A fidelity grade computed from no cells is not a "
                "measurement of the tissue."
            ]
            report.elapsed_sec = time.time() - t0
            return report

        # Evaluate spatial distribution
        report.spatial_metrics = self._evaluate_spatial(simulation_state, ref)

        # Evaluate composition
        report.composition_metrics = self._evaluate_composition(simulation_state, ref)

        # Evaluate morphology
        report.morphology_metrics = self._evaluate_morphology(simulation_state, ref)

        # Calculate overall fidelity score
        report.overall_fidelity = self._calculate_overall_score(report)
        report.grade = self._score_to_grade(report.overall_fidelity)

        # Generate recommendations
        report.issues, report.recommendations = self._analyze_issues(report, ref)

        report.elapsed_sec = time.time() - t0
        return report

    def evaluate_from_image(
        self,
        simulation_state: Dict,
        image_path: str,
        segmentation_path: Optional[str] = None
    ) -> FidelityReport:
        """Evaluate against histology image.

        Args:
            simulation_state: Simulation state
            image_path: Path to histology image
            segmentation_path: Optional cell segmentation mask

        Returns:
            Fidelity report
        """
        # Extract features from histology image
        reference = self._extract_image_features(image_path, segmentation_path)
        return self.evaluate(simulation_state, reference, reference_name=image_path)

    # ── Spatial Evaluation ──────────────────────────────────────────────

    def _evaluate_spatial(
        self,
        state: Dict,
        reference: Dict
    ) -> SpatialMetrics:
        """Evaluate spatial distribution."""
        metrics_out = SpatialMetrics()

        cells = state.get("cells", [])
        dimensions = state.get("dimensions", [1000, 1000, 100])  # µm

        if not cells:
            return metrics_out

        # Calculate cell density
        area_mm2 = (dimensions[0] * dimensions[1]) / 1e6
        metrics_out.cell_density = len(cells) / max(area_mm2, 0.001)

        # Compare to reference density
        ref_density = reference.get("cell_density", 2500)
        density_ratio = metrics_out.cell_density / ref_density
        metrics_out.density_correlation = 1.0 - abs(1.0 - density_ratio)

        # Analyze clustering
        positions = np.array([c.get("position", [0, 0, 0])[:2] for c in cells])
        if len(positions) > 1:
            metrics_out.cluster_count, metrics_out.mean_cluster_size = \
                self._analyze_clusters(positions)
            metrics_out.nearest_neighbor_dist = self._mean_nearest_neighbor(positions)
            metrics_out.ripley_k_deviation = self._ripley_k_deviation(
                positions, dimensions[:2]
            )

        return metrics_out

    def _analyze_clusters(
        self,
        positions: np.ndarray,
        eps: float = 50.0
    ) -> Tuple[int, float]:
        """Analyze cell clusters using DBSCAN."""
        try:
            from sklearn.cluster import DBSCAN

            clustering = DBSCAN(eps=eps, min_samples=5).fit(positions)
            labels = clustering.labels_
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

            if n_clusters > 0:
                cluster_sizes = [np.sum(labels == i) for i in range(n_clusters)]
                mean_size = np.mean(cluster_sizes)
            else:
                mean_size = 0.0

            return n_clusters, mean_size

        except ImportError:
            return 0, 0.0

    def _mean_nearest_neighbor(self, positions: np.ndarray) -> float:
        """Calculate mean nearest neighbor distance."""
        from scipy.spatial import distance

        if len(positions) < 2:
            return 0.0

        dists = distance.cdist(positions, positions)
        np.fill_diagonal(dists, np.inf)
        nn_dists = dists.min(axis=1)

        return float(np.mean(nn_dists))

    def _ripley_k_deviation(
        self,
        positions: np.ndarray,
        bounds: List[float],
        r: float = 100.0
    ) -> float:
        """Calculate deviation from expected Ripley's K function."""
        n = len(positions)
        if n < 2:
            return 0.0

        area = bounds[0] * bounds[1]

        # Count pairs within distance r
        from scipy.spatial import distance
        dists = distance.pdist(positions)
        pairs_within_r = np.sum(dists <= r)

        # Observed K
        k_observed = (area / (n * (n - 1))) * 2 * pairs_within_r

        # Expected K for random distribution
        k_expected = np.pi * r ** 2

        return abs(k_observed - k_expected) / k_expected

    # ── Composition Evaluation ──────────────────────────────────────────

    def _evaluate_composition(
        self,
        state: Dict,
        reference: Dict
    ) -> CompositionMetrics:
        """Evaluate tissue composition."""
        metrics_out = CompositionMetrics()

        cells = state.get("cells", [])
        if not cells:
            return metrics_out

        # Count cell types
        type_counts: Dict[str, int] = {}
        ar_positive = 0
        ki67_positive = 0
        necrotic = 0
        immune = 0

        for cell in cells:
            cell_type = cell.get("type", cell.get("cell_type", "unknown"))
            type_counts[cell_type] = type_counts.get(cell_type, 0) + 1

            if cell.get("ar_positive", False):
                ar_positive += 1
            if cell.get("ki67_positive", cell.get("dividing", False)):
                ki67_positive += 1
            if cell.get("state") == "necrotic":
                necrotic += 1
            if cell_type in ("immune", "tcd8", "macrophage", "nk"):
                immune += 1

        total = len(cells)
        metrics_out.cell_type_distribution = {
            k: v / total for k, v in type_counts.items()
        }
        metrics_out.ar_positive_fraction = ar_positive / total
        metrics_out.ki67_positive_fraction = ki67_positive / total
        metrics_out.necrotic_fraction = necrotic / total
        metrics_out.immune_infiltrate = immune / total

        # Calculate KL divergence from reference
        ref_dist = reference.get("cell_types", {})
        if ref_dist:
            metrics_out.distribution_error = self._kl_divergence(
                metrics_out.cell_type_distribution,
                ref_dist
            )

        return metrics_out

    def _kl_divergence(self, p: Dict[str, float], q: Dict[str, float]) -> float:
        """Calculate KL divergence between distributions."""
        all_keys = set(p.keys()) | set(q.keys())
        epsilon = 1e-10

        kl = 0.0
        for key in all_keys:
            p_val = p.get(key, epsilon)
            q_val = q.get(key, epsilon)
            if p_val > 0:
                kl += p_val * np.log(p_val / q_val)

        return float(kl)

    # ── Morphology Evaluation ───────────────────────────────────────────

    def _evaluate_morphology(
        self,
        state: Dict,
        reference: Dict
    ) -> MorphologyMetrics:
        """Evaluate cell morphology."""
        metrics_out = MorphologyMetrics()

        cells = state.get("cells", [])
        if not cells:
            return metrics_out

        # Extract radii/diameters
        diameters = []
        for cell in cells:
            radius = cell.get("radius", 7.5)
            diameters.append(radius * 2)

        metrics_out.mean_cell_diameter = float(np.mean(diameters))
        metrics_out.cell_diameter_std = float(np.std(diameters))

        # Circularity and aspect ratio (if available)
        circularities = [c.get("circularity", 1.0) for c in cells]
        aspect_ratios = [c.get("aspect_ratio", 1.0) for c in cells]

        metrics_out.circularity = float(np.mean(circularities))
        metrics_out.aspect_ratio = float(np.mean(aspect_ratios))

        # Gland area (estimated from luminal cells)
        luminal_count = sum(
            1 for c in cells
            if c.get("type", c.get("cell_type", "")) == "luminal"
        )
        if luminal_count > 0 and len(cells) > 0:
            # Rough estimate
            metrics_out.gland_area_fraction = luminal_count / len(cells) * 0.7

        return metrics_out

    # ── Overall Score ───────────────────────────────────────────────────

    def _calculate_overall_score(self, report: FidelityReport) -> Optional[float]:
        """Overall fidelity, or None when the inputs were never measured.

        ABSENCE USED TO SCORE AS AGREEMENT, and that is why a run with no
        cells came out at a respectable-looking 60 rather than an F that
        somebody would have questioned. With every metric at its dataclass
        default of 0.0:

            spatial     0.0 * 50 + max(0, 50 - 0.0 * 50) = 50  -> 20/40
            composition max(0, 100 - 0.0 * 100)          = 100 -> 40/40
            morphology  |0.0 - 15| / 15 = 1.0            = 0   ->  0/20
                                                            total 60.0 'D'

        Two of the three components paid FULL MARKS for having no data:
        a Ripley's K deviation of zero reads as perfect spatial agreement,
        and a KL divergence of zero reads as a perfect composition match.
        Those two fields are None until something computes them now, and
        this returns None if any of them is still None.

        The old docstring said "0-100". It was wrong in both directions:
        unreachable except at 60 on the live path, and unbounded BELOW in
        principle, because `density_correlation` is `1 - |1 - ratio|`
        (line 226) which has no lower bound -- at ten times the reference
        density it is -8.0, and the total measured -147.9. The sum is not
        clamped even though each component is.
        """
        spatial = report.spatial_metrics
        composition = report.composition_metrics
        morphology = report.morphology_metrics

        if (spatial.density_correlation is None
                or spatial.ripley_k_deviation is None
                or composition.distribution_error is None
                or morphology.mean_cell_diameter is None):
            return None

        spatial_score = (
            spatial.density_correlation * 50 +
            max(0, 50 - spatial.ripley_k_deviation * 50)
        )
        kl_score = max(0, 100 - composition.distribution_error * 100)
        ref_diameter = self.PROSTATE_REFERENCE.get("mean_cell_diameter", 15)
        diameter_error = abs(
            morphology.mean_cell_diameter - ref_diameter) / ref_diameter
        morph_score = max(0, 100 - diameter_error * 100)

        return spatial_score * 0.4 + kl_score * 0.4 + morph_score * 0.2

    def _score_to_grade(self, score: Optional[float]) -> str:
        """Letter grade, or "" when there is no score to grade."""
        if score is None:
            return ""
        if score >= 90:
            return "A"
        elif score >= 80:
            return "B"
        elif score >= 70:
            return "C"
        elif score >= 60:
            return "D"
        else:
            return "F"

    def _analyze_issues(
        self,
        report: FidelityReport,
        reference: Dict
    ) -> Tuple[List[str], List[str]]:
        """Analyze issues and generate recommendations."""
        issues = []
        recommendations = []

        # Check density
        ref_density = reference.get("cell_density", 2500)
        if report.spatial_metrics.cell_density < ref_density * 0.5:
            issues.append("Cell density significantly below reference")
            recommendations.append("Increase initial cell seeding or growth rate")
        elif report.spatial_metrics.cell_density > ref_density * 1.5:
            issues.append("Cell density significantly above reference")
            recommendations.append("Increase cell death rate or reduce proliferation")

        # Check composition
        if report.composition_metrics.distribution_error > 0.5:
            issues.append("Cell type distribution differs significantly from reference")
            recommendations.append("Adjust cell type initialization ratios")

        # Check AR expression
        ref_ar = reference.get("ar_positive", 0.75)
        if abs(report.composition_metrics.ar_positive_fraction - ref_ar) > 0.2:
            issues.append(f"AR+ fraction ({report.composition_metrics.ar_positive_fraction:.0%}) "
                        f"differs from reference ({ref_ar:.0%})")

        # Check morphology
        ref_diameter = reference.get("mean_cell_diameter", 15)
        if abs(report.morphology_metrics.mean_cell_diameter - ref_diameter) > 5:
            issues.append("Mean cell diameter outside expected range")
            recommendations.append("Adjust cell size parameters")

        return issues, recommendations

    def _extract_image_features(
        self,
        image_path: str,
        segmentation_path: Optional[str]
    ) -> Dict:
        """Extract features from histology image."""
        # This would use image analysis tools in production
        # For now, return default reference
        log.info("Image feature extraction not implemented, using defaults")
        return self.PROSTATE_REFERENCE
