"""Scientific equivalence and thread lifecycle for the public mesh backend."""

import json
import threading

import numpy as np
import pytest
import trimesh

from hullprod import assess_hull, cli
from hullprod.curvature import estimate_mesh_curvature
from hullprod.mesh_ops import boundary_vertices, edge_neighbor_data
from hullprod.mesh_parallel import MeshThreadPool
from hullprod.metrics import compute_metrics
from hullprod.types import ProducibilityConfig


def assert_science_equal(first, second):
    if isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_science_equal(first[key], second[key])
    elif isinstance(first, float):
        np.testing.assert_allclose(second, first, rtol=1e-11, atol=1e-12, equal_nan=True)
    else:
        assert first == second


@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("workers", [2, 4])
def test_block_boundaries_preserve_full_neighborhoods(opened, workers):
    mesh = trimesh.creation.icosphere(subdivisions=5)
    if opened:
        mesh.update_faces(mesh.triangles_center[:, 2] > -0.4)
        mesh.remove_unreferenced_vertices()
        mesh.vertices[:, 2] = mesh.vertices[:, 0] ** 2 - mesh.vertices[:, 1] ** 2
    before_vertices, before_faces = mesh.vertices.copy(), mesh.faces.copy()
    serial = compute_metrics(mesh.copy(), ProducibilityConfig(length_ref=2))
    parallel = compute_metrics(mesh, ProducibilityConfig(length_ref=2, workers=workers))
    for attribute in ("signature", "metrics", "curvature_classes", "validity"):
        assert_science_equal(getattr(serial, attribute), getattr(parallel, attribute))
    for name, values in serial.local_fields.items():
        np.testing.assert_allclose(parallel.local_fields[name], values,
                                   rtol=1e-11, atol=1e-12, equal_nan=True)
    assert parallel.metadata["execution"]["task_counts"]["face_tensors"] > 1
    np.testing.assert_array_equal(mesh.vertices, before_vertices)
    np.testing.assert_array_equal(mesh.faces, before_faces)
    assert mesh.vertices.flags.writeable
    repeated = estimate_mesh_curvature(mesh, workers=workers)
    original = estimate_mesh_curvature(mesh, workers=workers)
    np.testing.assert_array_equal(repeated.mean, original.mean)
    np.testing.assert_array_equal(repeated.gaussian, original.gaussian)


def test_degenerate_faces_keep_invalid_samples():
    mesh = trimesh.creation.icosphere(subdivisions=1)
    mesh.faces = np.vstack([mesh.faces, [0, 0, 1]])
    serial = estimate_mesh_curvature(mesh)
    parallel = estimate_mesh_curvature(mesh, workers=2)
    np.testing.assert_array_equal(serial.valid, parallel.valid)
    assert not parallel.valid[0]
    for name in ("mean", "gaussian"):
        np.testing.assert_allclose(getattr(parallel, name), getattr(serial, name),
                                   rtol=1e-11, atol=1e-12, equal_nan=True)


def test_topology_boundary_and_nonmanifold_edge_policy():
    # Three faces share (0,1); exactly two share (0,2). Only the latter is a pair.
    mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0],
                                    [0, -1, 0], [0, 0, 1]],
                           faces=[[0, 1, 2], [1, 0, 3], [0, 1, 4], [2, 0, 4]],
                           process=False)
    edges, neighbors = edge_neighbor_data(mesh)
    np.testing.assert_array_equal(edges, [[0, 2], [0, 4]])
    np.testing.assert_array_equal(neighbors, [[0, 3], [2, 3]])
    np.testing.assert_array_equal(boundary_vertices(mesh), np.ones(5, dtype=bool))


def test_workers_actually_overlap_and_results_follow_input_order():
    barrier = threading.Barrier(2)
    def task(value):
        barrier.wait(timeout=10)
        return value, threading.get_ident()
    with MeshThreadPool(2) as pool:
        results = list(pool.ordered("test", task, range(4)))
    assert [value for value, _ in results] == list(range(4))
    assert len({identity for _, identity in results}) == 2
    assert not any(t.name.startswith("hullprod-mesh") for t in threading.enumerate())


@pytest.mark.parametrize("interrupted", [False, True])
def test_failure_and_interruption_join_threads(interrupted):
    def task(value):
        if not interrupted and value == 1:
            raise RuntimeError("broken mesh block")
        return value
    expected = KeyboardInterrupt if interrupted else RuntimeError
    with pytest.raises(expected), MeshThreadPool(2) as pool:
        for _ in pool.ordered("test", task, range(10)):
            if interrupted:
                raise KeyboardInterrupt()
    assert not any(t.name.startswith("hullprod-mesh") for t in threading.enumerate())


def test_numpy_error_policy_reaches_worker():
    def divide(_):
        return np.divide(1.0, 0.0)
    with np.errstate(divide="raise"), MeshThreadPool(2) as pool:
        with pytest.raises(FloatingPointError):
            list(pool.ordered("test", divide, [0]))


@pytest.mark.parametrize("extension", ["stl", "obj", "ply"])
def test_mesh_cli_auto_parallel_exports_same_signature(tmp_path, monkeypatch, extension):
    path = tmp_path / f"sphere.{extension}"
    trimesh.creation.icosphere(subdivisions=2).export(path)
    serial = assess_hull(path, ProducibilityConfig(length_ref=2))
    monkeypatch.setattr(cli, "_automatic_worker_count", lambda: 2)
    output = tmp_path / "parallel"
    assert cli.main([str(path), "--parallel", "--lref", "2", "--out", str(output),
                     "--quiet"]) == 0
    signature = json.loads((output / "signature.json").read_text())
    assert_science_equal(serial.signature, signature["recommended_signature"])
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["execution"]["requested_workers"] == 2
    assert provenance["execution"]["executor"] == "numpy_threads"
