"""Numerical and ownership gates for spawn-based single-BRep execution."""

from dataclasses import replace
from importlib.resources import files

import numpy as np
import pytest

pytest.importorskip("OCP")

from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_NurbsConvert
from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeTorus
from OCP.gp import gp_Pln, gp_Trsf, gp_Vec
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Compound

from hullprod.api import assess_hull
from hullprod.brep_geometry import model_from_shape
from hullprod.brep_metrics import compute_brep_metrics
from hullprod.brep_parallel import BRepWorkerPool
from hullprod.brep_quadrature import integrate_brep_metrics
from hullprod.cache import brep_cache_key
from hullprod.cli import build_parser
from hullprod.types import ProducibilityConfig


def assert_equivalent(left, right):
    """Compare scientific metadata recursively; timings/execution are intentionally different."""
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            if key not in {"execution", "timing_seconds", "phase_timings",
                           "field_evaluation_seconds", "dominant_cells"}:
                assert_equivalent(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            assert_equivalent(a, b)
    elif isinstance(left, float):
        assert right == pytest.approx(left, rel=1e-12, abs=1e-12, nan_ok=True)
    else:
        assert left == right


@pytest.mark.parametrize("workers", [2, 4])
@pytest.mark.parametrize("nurbs", [False, True])
def test_one_face_adaptive_integration_and_fields_match_serial(workers, nurbs):
    # One face with both K signs, nonuniform curvature and adaptive refinement.
    shape = BRepPrimAPI_MakeTorus(3, 1).Face()
    if nurbs:
        shape = BRepBuilderAPI_NurbsConvert(shape, True).Shape()
    model = model_from_shape(shape)
    config = ProducibilityConfig(
        length_ref=8, brep_quadrature_base_subdivisions=2,
        brep_quadrature_max_depth=2, brep_compute_fairness=True,
        brep_display_quality="draft", brep_cache=False,
    )
    serial = compute_brep_metrics(model, config)
    parallel = compute_brep_metrics(model, replace(config, workers=workers))
    assert_equivalent(serial.result.metrics, parallel.result.metrics)
    assert_equivalent(serial.result.curvature_classes, parallel.result.curvature_classes)
    assert_equivalent(serial.result.validity, parallel.result.validity)
    assert_equivalent(serial.result.metadata["quadrature"], parallel.result.metadata["quadrature"])
    np.testing.assert_array_equal(serial.display_mesh.faces, parallel.display_mesh.faces)
    np.testing.assert_allclose(serial.display_mesh.vertices, parallel.display_mesh.vertices,
                               rtol=0, atol=1e-12)
    for name, values in serial.result.local_fields.items():
        np.testing.assert_allclose(parallel.result.local_fields[name], values,
                                   rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=name)
    execution = parallel.result.metadata["execution"]
    assert execution["task_counts"]["integration"] >= 4
    assert execution["task_counts"]["fields"] >= 1
    assert execution["executor"] == "spawn_processes"


def test_selected_face_order_placement_orientation_and_invalid_poles():
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    transform = gp_Trsf()
    transform.SetTranslation(gp_Vec(4, 2, 1))
    sphere = BRepPrimAPI_MakeSphere(1).Face().Moved(TopLoc_Location(transform)).Reversed()
    builder.Add(compound, sphere)
    builder.Add(compound, BRepBuilderAPI_MakeFace(gp_Pln(), -2, 2, -1, 1).Face())
    model = model_from_shape(compound)
    config = ProducibilityConfig(length_ref=5, brep_quadrature_max_depth=1,
                                brep_quadrature_base_subdivisions=2,
                                brep_display_quality="draft")
    serial = compute_brep_metrics(model, config)
    parallel = compute_brep_metrics(model, replace(config, workers=2))
    assert_equivalent(serial.result.metrics, parallel.result.metrics)
    assert_equivalent(serial.result.validity, parallel.result.validity)
    for name, values in serial.result.local_fields.items():
        np.testing.assert_allclose(parallel.result.local_fields[name], values,
                                   rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=name)
    assert np.any(serial.result.local_fields["K_valid"] == 0)
    assert set(parallel.result.local_fields["brep_face_index"]) == {0, 1}


def test_repeated_parallel_reduction_is_deterministic():
    model = model_from_shape(BRepPrimAPI_MakeTorus(3, 1).Face())
    config = ProducibilityConfig(workers=2, brep_quadrature_base_subdivisions=3,
                                brep_quadrature_max_depth=1)
    first = integrate_brep_metrics(model, config, length_ref=8)
    second = integrate_brep_metrics(model, config, length_ref=8)
    assert first.values == second.values
    assert first.class_areas == second.class_areas
    for mode in ("core", "fairness"):
        assert (first.metadata["regularity_evidence"][mode]
                == second.metadata["regularity_evidence"][mode])


def test_single_initial_cell_distributes_only_existing_adaptive_subtrees():
    model = model_from_shape(BRepPrimAPI_MakeTorus(3, 1).Face())
    config = ProducibilityConfig(brep_quadrature_base_subdivisions=1,
                                brep_quadrature_max_depth=3,
                                brep_quadrature_tolerance=1e-5)
    serial = integrate_brep_metrics(model, config, length_ref=8)
    parallel = integrate_brep_metrics(model, replace(config, workers=2), length_ref=8)
    assert serial.metadata["face_audit"][0]["core_initial_cells"] == 1
    assert parallel.metadata["execution"]["task_counts"]["integration"] > 1
    assert_equivalent(serial.values, parallel.values)
    assert_equivalent(serial.class_areas, parallel.class_areas)
    assert_equivalent(serial.metadata, parallel.metadata)


def test_worker_failure_is_propagated_and_pool_joined():
    model = model_from_shape(BRepPrimAPI_MakeSphere(1).Face())
    pool = BRepWorkerPool(model, ProducibilityConfig(workers=2))
    with pytest.raises(RuntimeError, match="face 999"):
        with pool:
            list(pool.ordered("integration", [(999, (0, 1, 0, 1), {})]))
    # A failed assessment releases all workers; it does not fall back to partial values.
    assert pool.executor._processes is None


@pytest.mark.parametrize("workers", [0, -1, 62, True, 1.5])
def test_invalid_worker_configuration(workers):
    with pytest.raises(ValueError, match="workers"):
        ProducibilityConfig(workers=workers)


def test_cli_and_cache_record_execution_choice():
    assert build_parser().parse_args(["hull.iges", "--parallel", "4"]).workers == 4
    config = ProducibilityConfig()
    # Keep execution-specific provenance honest; cold benchmarking disables cache entirely.
    assert brep_cache_key("source", config) != brep_cache_key("source", replace(config, workers=2))


def test_cli_rejects_invalid_workers_without_a_traceback(capsys):
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["hull.iges", "--parallel", "0"])
    assert error.value.code == 2
    assert "--parallel" in capsys.readouterr().err


def test_parallel_cache_hit_regenerates_ordered_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("HULLPROD_CACHE_DIR", str(tmp_path / "cache"))
    geometry = files("hullprod.examples").joinpath("simple_sphere.iges")
    config = ProducibilityConfig(workers=2, brep_quadrature_max_depth=0,
                                brep_display_quality="draft")
    cold = assess_hull(str(geometry), config=config)
    warm = assess_hull(str(geometry), config=config)
    assert not cold.metadata["cache"]["hit"]
    assert warm.metadata["cache"]["hit"]
    assert_equivalent(cold.signature, warm.signature)
    assert_equivalent(cold.validity, warm.validity)
    for name, values in cold.local_fields.items():
        np.testing.assert_allclose(warm.local_fields[name], values, rtol=0, atol=0, equal_nan=True)
    assert warm.metadata["display_mesh"]["execution"]["task_counts"]["fields"] > 0
    assert len(list((tmp_path / "cache").glob("*.json"))) == 1
    assert not list((tmp_path / "cache").glob("*.tmp"))


def test_interrupted_consumer_joins_workers():
    model = model_from_shape(BRepPrimAPI_MakeSphere(1).Face())
    pool = BRepWorkerPool(model, ProducibilityConfig(workers=2))
    with pytest.raises(KeyboardInterrupt):
        with pool:
            results = pool.ordered("fields", [([(0.3, 0.2)], [0], False)] * 20)
            next(results)
            results.close()
            raise KeyboardInterrupt
    assert pool.executor._processes is None
