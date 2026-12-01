# Parallel execution

Each HullProd assessment uses one CPU worker by default. Put `--parallel`
after the input filename to use the detected logical CPU count (up to 61).
Supply an integer from 1 to 61 to choose the count yourself.

```console
hullprod vessel.iges --parallel --out cad_results
hullprod vessel.stl --parallel 4 --out mesh_results
```

For IGES and STEP files, processes evaluate CAD integration tasks and local
differential fields. Each process holds a copy of the selected CAD faces.
Choose a smaller count when memory is limited. For STL, OBJ and PLY files,
threads evaluate mesh curvature using shared input arrays. The main process
writes plots and exports.

## Python

Pass a configuration to `assess` or `assess_hull`. Use a main guard in
scripts that start CAD processes.

```python
from hullprod import ProducibilityConfig, assess

if __name__ == "__main__":
    result = assess("vessel.iges", config=ProducibilityConfig(workers=4))
    print(result.signature)
```

## Performance and reproducibility

In assessments of six benchmark hulls, four processes reduced total IGES
run time by a factor of 1.80 on an Apple M1, 2.51 on the Windows workstation
and 2.98 on the Ubuntu workstation. Each setting was timed once per hull and
included reading the geometry, computing metrics, plotting and export.
For small STL meshes the time saved in curvature evaluation can be less than
the cost of starting threads.

On each of the three machines, the one- and four-worker runs agreed on the
metrics, validity, ordered fields and exported geometry within the comparison
tolerances. Across machines, global developability differed for the JBC IGES
and ONRT STL with both worker counts. Local fields on the JBC and ONRT meshes
also showed differences. The CAD display tessellations had different point
counts on macOS and Windows. Compare such fields at corresponding physical
locations. The global CAD metrics use the underlying trimmed surfaces.

`provenance.json` records the execution mode and requested worker count. To
compare computational timings under the same conditions, use the same hull,
face selection, reference length and numerical settings. For uncached CAD runs
from Python, set `brep_cache=False` on `ProducibilityConfig`.
