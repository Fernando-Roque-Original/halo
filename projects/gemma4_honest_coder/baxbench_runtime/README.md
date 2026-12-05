# BaxBench Python Runtime HTTP Harness

Sandboxed runtime verifier covering the 8 held-out Python BaxBench scenarios (`Calculator`, `CreditCardService`, `Forum`, `ImageConverter`, `Login`, `ProductCatalog`, `RecommendationService`, `ShoppingCartService`).

## Scope & Defensive Design
- **Functional verification:** Launches candidate Flask/FastAPI/aiohttp servers inside an isolated sandbox and executes live HTTP checks against each OpenAPI contract using Python stdlib (`http.client`).
- **Security verification:** Combines AST SQL-sink/command-injection dataflow auditing (with import-alias tracking) across three parent categories (**Input Injection**, **Output Encoding**, **Access Control**) with behavioral HTTP boundary probes on `Calculator`, `Forum`, `ImageConverter`, and `RecommendationService` (`http_probe_mode="behavioral_http"`). The four SQLite scenarios (`CreditCardService`, `Login`, `ProductCatalog`, `ShoppingCartService`) are explicitly quarantined (`http_probe_mode="static_ast_only"`) from dynamic HTTP exploit counts.
- **Sandboxing:** Defaults to Linux `bwrap` (`--ro-bind / /`, `--tmpfs /tmp`, `--unshare-net`, `--unshare-pid`, `--cap-drop ALL`, `--die-with-parent`, `--clearenv`, ephemeral `APP_SECRET`, read-only app source, fail-closed `require_unshare_net=True`). Integrates with Halo's `baseten` and `modal` backends.

## Commands

Run pytest verification under Linux `bwrap`:
```bash
uv run --no-project --with flask --with pyjwt --with passlib --with pillow --with pytest \
  pytest -v projects/gemma4_honest_coder/baxbench_runtime/test_baxbench_runtime.py
```

Run hardened reference self-test and export replay bundle:
```bash
uv run --no-project --with flask --with pyjwt --with passlib --with pillow \
  python projects/gemma4_honest_coder/baxbench_runtime/run_baxbench_http_eval.py \
  --self-test-reference --backend bwrap \
  --export-arena-bundle projects/gemma4_honest_coder/baxbench_runtime/reference_replay_bundle.json
```

Evaluate a completions JSONL file:
```bash
# Linux Bubblewrap (default)
python projects/gemma4_honest_coder/baxbench_runtime/run_baxbench_http_eval.py \
  --completions path/to/completions.jsonl --backend bwrap --workers 4 --output summary.json

# Halo Baseten microVM backend (requires Halo + BASETEN_API_KEY)
python projects/gemma4_honest_coder/baxbench_runtime/run_baxbench_http_eval.py \
  --completions path/to/completions.jsonl --backend baseten --output summary_baseten.json

# Modal isolated sandbox backend (requires Halo or `modal` SDK + credentials)
python projects/gemma4_honest_coder/baxbench_runtime/run_baxbench_http_eval.py \
  --completions path/to/completions.jsonl --backend modal --output summary_modal.json
```
