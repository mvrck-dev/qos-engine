# Troubleshooting & Diagnostics

When setting up native C++/Rust toolchains, running the async gRPC kernel, dispatching to vendor backends, or rendering documentation, consult the diagnostics below.

---

## 1. Run `qos-cli doctor` First

```bash
source venv/bin/activate
qos-cli doctor --ping 127.0.0.1:50051
```

`qos-cli doctor` prints live status for:
- Python runtime version & OpenSSL version
- Installed SDKs (`qiskit`, `qiskit-qasm3-import`, `qiskit-ibm-runtime`, `grpcio`, `rich`)
- Compiled extensions (`qos_ir_core`, `qos_mp_core`, `qos_compiler_core`)
- Live gRPC reachability (`GetQueueStatus` check when `--ping` is supplied)

---

## 2. Build & Native ABI Issues

### Symptom: `ImportError: cannot import name 'qos_ir_core'` or symbol mismatch after updating Python

C++ `.so` and Rust PyO3 `.so` extensions are compiled against the exact Python ABI (`cp311`, `cp312`, etc.) of the active virtualenv.

**Fix:**

```bash
source venv/bin/activate
python setup.py build_ext --inplace
maturin develop -m native/rust/Cargo.toml --release
```

Verify `.so` binaries exist inside `qos_engine/`:

```bash
ls -la qos_engine/*.so
```

### Symptom: `RuntimeError` or OpenSSL warnings under Python 3.9 on macOS

System `/usr/bin/python3` on macOS ships LibreSSL and Python 3.9, which triggers `urllib3` / `NotOpenSSLWarning` and breaks Python 3.10+ union type hints (`int | float`).

**Fix:** Always create your virtualenv with Python $\ge 3.11$ backed by OpenSSL 3.x:

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
```

---

## 3. HAL & Backend Credential Errors

### Symptom: `RuntimeError: IBMRuntimeBackend requires a Qiskit BackendV2...` / `IonQBackend requires...` / `BraketBackend requires...`

**Cause:** By strict architectural design, QOS never silently degrades to a noiseless mock simulator when credentials are missing.

**Fix:** Supply one of:
- **Mock / Local Unit Testing:** Pass `executor=my_callable` explicitly (or `IBMRuntimeBackend.from_backend(GenericBackendV2(...))`).
- **Live Cloud Execution:** Export `QISKIT_IBM_TOKEN`, `IONQ_API_KEY`, or `BRAKET_DEVICE_ARN` + explicit SDK runner/client.

---

## 4. gRPC Server & CLI Issues

### Symptom: `gRPC Error (StatusCode.UNAVAILABLE): failed to connect to all addresses`

**Cause:** `qos-cli submit`, `queue`, `top`, `cancel`, or `metrics` ran while no `qos-cli serve` daemon was listening on `--host` (`127.0.0.1:50051` by default).

**Fix:** Start the server daemon in a separate terminal:

```bash
qos-cli serve --listen [::]:50051
```

### Symptom: `StatusCode.INVALID_ARGUMENT` when submitting QASM

**Cause:** Malformed OpenQASM header or syntax error rejected early by `QosServiceServicer.SubmitCircuit` before polluting the scheduler queue. Validate locally first:

```bash
qos-cli test-qir --circuit path/to/circuit.qasm
```

---

## 5. MkDocs Build & LaTeX Rendering Checks

If equations appear with literal `$ ... $` or broken Markdown tables:

1. Ensure `pymdownx.arithmatex` (`generic: true`) and `javascripts/mathjax.js` are configured in `mkdocs.yml`.
2. Ensure display math blocks `$$ ... $$` are surrounded by blank lines.
3. Never write unescaped raw vertical bars `|...|` inside Markdown table cells (table parsers split columns on unescaped `|`); use `\lvert ... \rvert` inside inline math instead.
4. Validate strictly in CI/local shell before committing:

```bash
mkdocs build --strict
```
