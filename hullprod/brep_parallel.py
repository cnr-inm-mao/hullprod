"""Spawn-safe, bounded CPU work on worker-local copies of the selected CAD faces."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from multiprocessing import get_context
from time import perf_counter

_worker_faces = None
_worker_surfaces = None
_worker_classifiers = None
_worker_field_surfaces = None


def _initialize_faces(payloads, classifier_tolerance):
    from OCP.BRep import BRep_Builder
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
    from OCP.TopoDS import TopoDS, TopoDS_Shape

    global _worker_faces, _worker_surfaces, _worker_classifiers, _worker_field_surfaces
    faces = []
    for payload in payloads:
        shape = TopoDS_Shape()
        BRepTools.Read_s(shape, BytesIO(payload), BRep_Builder())
        if shape.IsNull():
            raise RuntimeError("Could not reconstruct a selected BRep face in worker")
        faces.append(TopoDS.Face_s(shape))
    _worker_faces = faces
    _worker_surfaces = [BRepAdaptor_Surface(face, True) for face in faces]
    _worker_classifiers = [
        BRepTopAdaptor_FClass2d(face, classifier_tolerance) for face in faces
    ]
    _worker_field_surfaces = None


def _integrate_task(task):
    from .brep_quadrature import _adaptive_cell, _Statistics

    face_index, bounds, settings = task
    statistics = _Statistics()
    try:
        values = _adaptive_cell(
            _worker_faces[face_index], _worker_surfaces[face_index],
            _worker_classifiers[face_index], bounds, statistics=statistics,
            face_index=face_index, **settings,
        )
    except Exception as error:
        raise RuntimeError(
            f"BRep integration failed on face {face_index}, UV cell {bounds}"
        ) from error
    return values, statistics


def _field_task(task):
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    from .brep_display import _evaluate_field_block

    global _worker_field_surfaces
    if _worker_field_surfaces is None:
        # Match the serial field phase: fresh adaptors, independent of the UV
        # history of quadrature tasks assigned to this process. BSpline adaptor
        # evaluation caches must not carry over between these two phases.
        _worker_field_surfaces = [BRepAdaptor_Surface(face, True) for face in _worker_faces]
    uv_values, face_indices, need_third = task
    return _evaluate_field_block(
        _worker_faces, _worker_field_surfaces, uv_values, face_indices, need_third=need_third,
    )


class BRepWorkerPool:
    """One lazy pool per assessment, reused for quadrature and ordered field blocks.

    Only serialized individual faces cross process boundaries. Their list order,
    placement and orientation are preserved, including selected/in-memory models.
    No worker imports the original IGES again or writes results/cache files.
    """

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.executor = None
        self.task_counts = {"integration": 0, "fields": 0}
        self.serialization_seconds = 0.0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.executor is not None:
            # Cancel work not yet started, then join active bounded tasks before
            # releasing the pool. A failure must never produce a partial result.
            self.executor.shutdown(wait=True, cancel_futures=True)

    def _start(self):
        if self.executor is not None:
            return
        from OCP.BRepTools import BRepTools
        from OCP.TopTools import TopTools_FormatVersion_VERSION_3

        started = perf_counter()
        payloads = []
        for face in self.model.faces:
            stream = BytesIO()
            BRepTools.Write_s(face, stream, False, False, TopTools_FormatVersion_VERSION_3)
            payloads.append(stream.getvalue())
        self.serialization_seconds = perf_counter() - started
        self.executor = ProcessPoolExecutor(
            max_workers=self.config.workers, mp_context=get_context("spawn"),
            initializer=_initialize_faces,
            initargs=(payloads, self.config.brep_classifier_tolerance),
        )

    def ordered(self, kind, tasks):
        """Keep at most twice the worker count in flight; yield in source order."""
        self._start()
        function = {"integration": _integrate_task, "fields": _field_task}[kind]
        tasks = iter(tasks)
        pending = deque()

        def submit_one():
            try:
                task = next(tasks)
            except StopIteration:
                return False
            pending.append(self.executor.submit(function, task))
            self.task_counts[kind] += 1
            return True

        try:
            for _ in range(2 * self.config.workers):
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
            "requested_workers": self.config.workers,
            "executor": "spawn_processes" if self.executor is not None else "serial",
            "task_counts": dict(self.task_counts),
            "maximum_in_flight_tasks": 2 * self.config.workers,
            "face_serialization_seconds": self.serialization_seconds,
            "reduction_order": "source_face_then_initial_uv_cell",
        }
