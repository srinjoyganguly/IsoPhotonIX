# The offline source distribution

The source archive contains the application Python and TypeScript, its compiled interface, a local regression suite, principal user guides, security and contribution policies, machine-readable citation, CI workflow and its check programs. It includes the exact protocol and result JSON named by the benchmark index. Its numerical workers and optional historical raw arrays have separate installers and inventories. [Installation and worker setup](PACKAGING.md) · [Benchmark index](benchmarks.json) · [Historical data inventory](datasets/README.md)

After extracting the source archive, the following checks read local files. Run them with Python 3.11 and the controller dependencies installed.

```sh
python scripts/check_sdist_contents.py --tree .
python scripts/check_benchmark_manifest.py
PYTHONPATH=src:. python -m unittest discover -s tests -v
```

The source suite exercises the packaged application and numerical interfaces. The public CI workflow additionally checks an actual Git checkout, restores optional pinned regression inputs, and runs the repository's wider test suite. Individual tests report missing optional runtimes as skips. A read-only package inspection does not run a photonic simulation.

The canonical `DEVELOPMENT_STATUS.md` lives in the development checkout alongside its Git history. Its checkpoint links in the contributor guides refer to that checkout. The source distribution omits private handoffs, working runs, caches, raw commercial examples and machine-specific environments. [Contribution workflow](../CONTRIBUTING.md) · [Security reporting](../SECURITY.md) · [Software citation](../CITATION.cff)
