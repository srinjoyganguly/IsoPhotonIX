# The offline source distribution

The source archive contains the application Python and TypeScript, its compiled interface, a local regression suite, principal user guides, security and contribution policies, machine-readable citation, CI workflow and its check programs. It includes the exact protocol and result JSON named by the benchmark index. Open an indexed `.json.gz` result as gzip before parsing its JSON. The checker bounds both sizes at 1 MiB and verifies the SHA-256 of the original plain bytes. The [offline checker](../scripts/check_benchmark_manifest.py) pins each compressed result individually. An unknown compressed input fails validation. Its numerical workers and optional historical raw arrays have separate installers and inventories. [Installation and worker setup](PACKAGING.md) · [Benchmark index](benchmarks.json) · [Historical data inventory](datasets/README.md)

After extracting the source archive, the following checks read local files. Run them with Python 3.11 and the controller dependencies installed.

```sh
python scripts/check_sdist_contents.py --tree .
python scripts/check_benchmark_manifest.py
python scripts/format_spectral_evidence.py --verify
PYTHONPATH=src:. python -m unittest discover -s tests -v
```

The source suite exercises the packaged application and numerical interfaces. The public CI workflow additionally checks an actual Git checkout, restores optional pinned regression inputs, and runs the repository's wider test suite. Individual tests report missing optional runtimes as skips. A read-only package inspection does not run a photonic simulation.

The canonical `DEVELOPMENT_STATUS.md` lives in the development checkout alongside its Git history. Its checkpoint links in the contributor guides refer to that checkout. The source distribution omits private handoffs, working runs, caches, raw commercial examples and machine-specific environments. [Contribution workflow](../CONTRIBUTING.md) · [Security reporting](../SECURITY.md) · [Software citation](../CITATION.cff)

## Verify the installed historical records

A full-history checkout can supply the original Git blobs to the installed package without a download. Run the following from the source release with the Python of the isolated wheel installation. It restores nine archived scientific inputs to a temporary checkout, reads the installed GPU timing ledger and checks five complete phase CSVs through the local application routes. It requires no listening server or solver run.

```sh
python scripts/verify_installed_history.py --history-checkout /path/to/full-checkout --proof docs/verification/archived-component-analyses.json --output historical-check.json
```

For an offline source-to-wheel comparison, supply the candidate source archive, matching wheel and an existing local wheelhouse to the verification script. Use the source checkout associated with the archive for its governance and file checks. The optional history checkout adds the same historical recovery tests to the clean installed environment. [Source-to-wheel verifier](../scripts/verify_installed_sdist.py) · [Historical artifact checks](../scripts/verify_installed_history.py) · [Recorded recovery checks](verification/archived-component-analyses.json)
