# Python API

The stable `assess` entry point uses the same backend dispatch, numerical
pipeline, and output writers as the command line:

```python
from hullprod import assess

result = assess("myvessel.iges")

print(result.signature)
print(result.validity)
print(result.provenance)
print(result.output_paths)
```

Write the complete result directory and plots:

```python
result = assess(
    "myvessel.iges",
    out_dir="myvessel_hullprod",
    plots=True,
)
```

Supply an authoritative reference length, or disable plots while still writing
fields and reports:

```python
result = assess(
    "myvessel.iges",
    lref=142.0,
    out_dir="results",
    plots=False,
)
```

Use `overwrite=True` only when intentionally writing into an existing nonempty
directory.

## CPU workers

Pass a `ProducibilityConfig` to `assess` to choose a worker count. Place native
CAD assessments called from a parallel script inside a main guard so that each
worker can import the script safely.

```python
from hullprod import ProducibilityConfig, assess

if __name__ == "__main__":
    result = assess("myvessel.iges", config=ProducibilityConfig(workers=4))
    print(result.signature)
```

The same configuration is accepted by `assess_hull`.
[Parallel execution](parallel-execution.md) describes the two backends.
