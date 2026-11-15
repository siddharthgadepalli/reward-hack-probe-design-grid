# Contributing

This is a research release tied to a paper. Small bugfixes and clarification
PRs are welcome.

1. Open an issue describing the change.
2. Keep PRs focused; do not commit model weights, `artifacts/`, or large result tars.
3. Run unit tests:

```bash
PYTHONPATH=src python -m unittest discover -s src/rl_obfuscation_sae/tests -t src
```

4. By contributing, you agree your contributions are licensed under Apache-2.0.
