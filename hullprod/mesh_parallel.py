"""Bounded NumPy thread tasks with read-only global mesh context."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np

from .experimental_standard_curvature import (
    DifferentialEstimate,
    _rusinkiewicz_accumulate,
    _rusinkiewicz_face_contributions,
    _rusinkiewicz_finish,
    _rusinkiewicz_frame,
)
from .types import ProducibilityConfig

BLOCK_SIZE = 8192


def _run_task(function, task, error_policy, error_callback):
    previous_callback = np.geterrcall()
    try:
        np.seterrcall(error_callback)
        with np.errstate(**error_policy):
            return function(task)
    finally:
        np.seterrcall(previous_callback)


class MeshThreadPool:
    """Join all running work on success, failure or interrupted consumption."""

    def __init__(self, workers):
        ProducibilityConfig(workers=workers)
        self.workers = workers
        self.executor = None
        self.task_counts = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)

    def ordered(self, kind, function, tasks):
        if self.executor is None:
            self.executor = ThreadPoolExecutor(
                max_workers=self.workers, thread_name_prefix="hullprod-mesh",
            )
        tasks = iter(tasks)
        pending = deque()
        error_policy, error_callback = np.geterr(), np.geterrcall()

        def submit_one():
            try:
                task = next(tasks)
            except StopIteration:
                return False
            pending.append(self.executor.submit(
                _run_task, function, task, error_policy, error_callback,
            ))
            self.task_counts[kind] = self.task_counts.get(kind, 0) + 1
            return True

        try:
            for _ in range(2 * self.workers):
                if not submit_one():
                    break
            while pending:
                value = pending.popleft().result()
                submit_one()
                yield value
        finally:
            for future in pending:
                future.cancel()

    def metadata(self):
        return {
            "requested_workers": self.workers,
            "executor": "numpy_threads" if self.executor is not None else "serial",
            "task_counts": dict(self.task_counts),
            "maximum_in_flight_tasks": 2 * self.workers,
            "block_size": BLOCK_SIZE,
            "shared_inputs": "read_only_global_vertex_context",
            "reduction_order": "corner_then_source_face",
        }


def _blocks(count):
    return ((start, min(start + BLOCK_SIZE, count)) for start in range(0, count, BLOCK_SIZE))


def _face_block(bounds, *, frame):
    start, stop = bounds
    faces, vertices, normals, corner_area, point_area, direction_u, direction_v = frame
    regular, contributions = _rusinkiewicz_face_contributions(
        faces[start:stop], vertices, normals, corner_area[start:stop],
        point_area, direction_u, direction_v,
    )
    return start, stop, regular, contributions


def _vertex_block(bounds, *, accumulated):
    start, stop = bounds
    # The finishing kernel updates its own validity mask, never the shared input.
    ku, kuv, kv, valid = accumulated
    result = _rusinkiewicz_finish(
        ku[start:stop], kuv[start:stop], kv[start:stop], valid[start:stop].copy(),
    )
    return start, stop, result


def parallel_mesh_curvature(mesh, workers, *, execution=None):
    """Partition face fits and vertex eigenproblems, retaining full neighborhoods."""
    frame = tuple(array.view() for array in _rusinkiewicz_frame(mesh))
    for array in frame:
        array.flags.writeable = False
    faces, vertices = frame[:2]
    regular = np.empty(len(faces), dtype=bool)
    contributions = np.empty((len(faces), 3, 3), dtype=float)
    with MeshThreadPool(workers) as pool:
        for start, stop, good, values in pool.ordered(
            "face_tensors", partial(_face_block, frame=frame), _blocks(len(faces)),
        ):
            regular[start:stop] = good
            contributions[start:stop] = values
        accumulated = _rusinkiewicz_accumulate(faces, len(vertices), regular, contributions)
        del contributions
        for array in accumulated:
            array.flags.writeable = False
        mean = np.empty(len(vertices))
        gaussian = np.empty(len(vertices))
        valid = np.empty(len(vertices), dtype=bool)
        for start, stop, result in pool.ordered(
            "vertex_invariants", partial(_vertex_block, accumulated=accumulated),
            _blocks(len(vertices)),
        ):
            mean[start:stop] = result.mean
            gaussian[start:stop] = result.gaussian
            valid[start:stop] = result.valid
        if execution is not None:
            execution.update(pool.metadata())
    return DifferentialEstimate(mean, gaussian, None, valid)
