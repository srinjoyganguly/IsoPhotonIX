# Contributing to IsoPhotonIX

Start with the current status, the user workflow and the acceptance criteria for the observable you change. Repository maintainers review changes to the application. Native engines have separate maintainers and licences. [Development status](DEVELOPMENT_STATUS.md) · [Repository instructions](AGENTS.md) · [Credits](CREDITS.md)

## Reproduce the change

Use a private data directory for migration and cleanup tests. Install the pinned controller dependencies. Select the worker for the requested device and exercise its normal application entry point.

```bash
python -m pip install -r requirements-api.txt
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/check_guide_links.py
python scripts/check_size_budget.py --verify-archives
```

For interface changes use the pinned pnpm version and run `pnpm install --frozen-lockfile`, `pnpm run test:geometry` and `pnpm run build` inside `frontend/`. Exercise the installed product at desktop and narrow widths. For a worker or exporter, run a real project and both portable exports. Include physical units, source and monitor conventions, device placement, masks, tolerance and an independent reference. Record failed gates and skipped environments. [Native setup](docs/PACKAGING.md) · [Benchmark index](docs/benchmarks.json)

## Compatibility and publication

Preserve readable older projects and their measured numerical conventions. Add explicit migrations and old-input tests for persisted schema changes. Document deprecated commands or SDK calls in their guide and changelog before removal. Check the compatibility alias when changing a command. The pre-1.0 development line uses minor versions for material interface changes, patches for compatible fixes and Python prerelease suffixes for candidates. Maintainers authorize public releases separately.

Credit all third-party work. Keep private handoffs, vendor project binaries, local personal paths and credentials out of contributions. [Application licence](LICENSE) · [Conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md)
