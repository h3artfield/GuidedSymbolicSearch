# Broad Law Lean Scaffold

This is a minimal Lean 4 + Lake scaffold around the kernel file:

- `BroadLawKernel.lean` (main kernel definitions + first lemmas)
- `BroadlawMechanization.lean` (library entry import)
- `Main.lean` (tiny executable entrypoint)
- `lakefile.toml`
- `lean-toolchain`

## Folder Layout

- `mechanization/`
  - `lean-toolchain`
  - `lakefile.toml`
  - `Main.lean`
  - `BroadlawMechanization.lean`
  - `BroadLawKernel.lean`
  - `PROOF_ASSISTANT_BOUNDARY_NOTE.md`

## Install Lean + Lake

### Windows (PowerShell)

```powershell
winget install LeanProver.Elan
```

If `winget` is unavailable, use:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/leanprover/elan/master/elan-init.ps1 | iex"
```

Then restart terminal and confirm:

```powershell
elan --version
lake --version
lean --version
```

### macOS/Linux (bash/zsh)

```bash
curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh
```

Restart terminal, then:

```bash
elan --version
lake --version
lean --version
```

## First Type-Check

From the `mechanization` directory:

```powershell
lake update
lake build
```

## Fastest first check

Run one command from the `mechanization` directory:

### Windows (PowerShell)

```powershell
.\check.ps1
```

### Unix-like (macOS/Linux)

```bash
./check.sh
```

Optional direct checks:

```powershell
lake env lean BroadLawKernel.lean
lake env lean Main.lean
```

## Certificate validation / import

To validate empirical sources and regenerate Lean certificate constants:

```powershell
python .\tools\validate_empirical_certificate.py
```

This command also emits a machine-readable audit log:

- `certificates/broadlaw_empirical_audit_log.json`
