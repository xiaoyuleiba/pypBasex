# Required-Only Artifact Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make basis and model loading inspect only required artifact files while ignoring every unrelated directory entry.

**Architecture:** Keep the exact `digests` and `arrays` manifest validation in the basis and model loaders. Narrow the shared `verify_digests()` helper so it validates each declared file and each required parent path directly, without enumerating the artifact directory.

**Tech Stack:** Python 3.14, pathlib, pytest, NumPy, Ruff

---

## File Structure

* Modify `tests/test_artifact_io.py` to prove digest verification does not call
  the existing recursive directory walker.
* Modify `tests/test_basis_model.py` to replace rejection of an unrelated basis
  file with acceptance of unrelated files and a nested directory.
* Modify `tests/test_model.py` to cover the same behavior for model artifacts.
* Modify `src/pypbasex/_artifact_io.py` to validate only manifest-named paths
  while retaining required-path symlink protection and digest verification.

### Task 1: Add Failing Required-Only Validation Tests

**Files:**

* Modify: `tests/test_artifact_io.py:3-7`
* Modify: `tests/test_artifact_io.py:72`
* Modify: `tests/test_basis_model.py:1114-1130`
* Modify: `tests/test_model.py:136-176`

- [ ] **Step 1: Add the digest-verifier unit test**

Extend the import in `tests/test_artifact_io.py`:

```python
from pypbasex._artifact_io import (
    load_metadata_json,
    sha256_hex,
    strict_load_npy,
    verify_digests,
)
```

Append this test:

```python
def test_verify_digests_does_not_walk_artifact_directory(
    tmp_path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    """Digest verification must access only manifest-named paths."""
    required = tmp_path / "required.bin"
    required.write_bytes(b"required")
    (tmp_path / ".DS_Store").write_bytes(b"unrelated")

    def fail_walk(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("artifact directory must not be walked")

    monkeypatch.setattr("pypbasex._artifact_io.os.walk", fail_walk)

    verify_digests(tmp_path, {"required.bin": sha256_hex(required)})
```

- [ ] **Step 2: Replace the basis extra-file rejection test**

Replace
`TestPBasexBasisPersistence.test_load_rejects_extra_file_not_in_digests`
in `tests/test_basis_model.py` with:

```python
def test_load_ignores_unrelated_directory_entries(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Basis loading must inspect only required artifact files."""
    basis = PBasexBasis(
        (10, 10), legendre_orders=[0], rmax=3, n_theta=4, radial_step=2
    )
    basis.prepare()
    target = tmp_path / "basis_with_notes"
    basis.save(target)

    (target / ".DS_Store").write_bytes(b"macOS metadata")
    (target / "notes.txt").write_text("user notes\n", encoding="utf-8")
    notes_dir = target / "analysis"
    notes_dir.mkdir()
    (notes_dir / "README.md").write_text("analysis notes\n", encoding="utf-8")

    loaded = PBasexBasis.load(target)

    np.testing.assert_array_equal(loaded.radial_centers, basis.radial_centers)
```

- [ ] **Step 3: Add the model directory-entry test**

Add this test to `TestPBasexPersistence` in `tests/test_model.py` after the
uncompressed round-trip test:

```python
def test_model_load_ignores_unrelated_directory_entries(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Model loading must inspect only required artifact files."""
    model = _prepare_basis().factorize()
    target = tmp_path / "model_with_notes"
    model.save(target, compression="uncompressed")

    (target / ".DS_Store").write_bytes(b"macOS metadata")
    (target / "notes.txt").write_text("user notes\n", encoding="utf-8")
    notes_dir = target / "analysis"
    notes_dir.mkdir()
    (notes_dir / "README.md").write_text("analysis notes\n", encoding="utf-8")

    loaded = PBasex.load(target)

    np.testing.assert_array_equal(loaded.radial_centers, model.radial_centers)
```

- [ ] **Step 4: Add the model required-parent symlink regression test**

Add this test beside the existing model symlinked-file test:

```python
def test_model_load_rejects_symlinked_dir(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A symlink used as a required model directory must be rejected."""
    model = _prepare_basis().factorize()
    target = tmp_path / "symlink_dir_model"
    model.save(target, compression="uncompressed")

    sampling_grid = target / "sampling_grid"
    moved_grid = tmp_path / "real_sampling_grid"
    sampling_grid.rename(moved_grid)
    sampling_grid.symlink_to(moved_grid, target_is_directory=True)

    with pytest.raises(PBasexArtifactIntegrityError, match="symlink"):
        PBasex.load(target)
```

- [ ] **Step 5: Run the new tests and verify the expected failures**

Run:

```bash
uv run pytest \
  tests/test_artifact_io.py::test_verify_digests_does_not_walk_artifact_directory \
  tests/test_basis_model.py::TestPBasexBasisPersistence::test_load_ignores_unrelated_directory_entries \
  tests/test_model.py::TestPBasexPersistence::test_model_load_ignores_unrelated_directory_entries \
  -q
```

Expected: all three tests fail because `verify_digests()` calls `os.walk()` and
rejects `.DS_Store`.

### Task 2: Validate Only Required Artifact Paths

**Files:**

* Modify: `src/pypbasex/_artifact_io.py:48-134`

- [ ] **Step 1: Replace recursive directory validation with direct path validation**

Replace the `verify_digests()` implementation with:

```python
def verify_digests(
    source_dir: Path,
    expected_digests: dict[str, str],
) -> None:
    """Verify every file named in *expected_digests* matches its stored digest.

    In addition to checking content, this function validates that:

    * every path in *expected_digests* is a safe normalized **relative** path
      confined to *source_dir* (no ``..`` traversal, no absolute paths);
    * every required parent directory and file is not a symbolic link;
    * every digest string is a 64-character hex string.

    Unrelated entries in *source_dir* are not enumerated or inspected.

    Raises
    ------
    PBasexArtifactIntegrityError
        A required path is missing, is a symbolic link, or has mismatched content.
    PBasexArtifactFormatError
        A digest value is malformed or a path is unsafe.
    """
    seen: set[str] = set()
    normalized_paths: dict[str, str] = {}
    for rel_path, expected_hex in expected_digests.items():
        normalized = _validate_relative_path(rel_path)
        if normalized in seen:
            raise PBasexArtifactFormatError(
                f"duplicate normalized artifact path: {normalized!r} "
                f"(from {rel_path!r})"
            )
        seen.add(normalized)
        normalized_paths[rel_path] = normalized
        if not isinstance(expected_hex, str) or len(expected_hex) != 64:
            raise PBasexArtifactFormatError(
                f"malformed digest for {rel_path!r}: {expected_hex!r}"
            )
        try:
            int(expected_hex, 16)
        except ValueError:
            raise PBasexArtifactFormatError(
                f"non-hex digest for {rel_path!r}: {expected_hex!r}"
            )

    for rel_path, expected_hex in expected_digests.items():
        normalized = normalized_paths[rel_path]
        relative = Path(normalized)
        parent = source_dir
        for part in relative.parts[:-1]:
            parent = parent / part
            if _path_is_symlink(parent):
                raise PBasexArtifactIntegrityError(
                    f"symlink directory not allowed in artifact: "
                    f"{parent.relative_to(source_dir)}"
                )
            if not parent.is_dir():
                raise PBasexArtifactIntegrityError(
                    f"artifact file missing during digest verification: {rel_path}"
                )

        file_path = source_dir / relative
        if _path_is_symlink(file_path):
            raise PBasexArtifactIntegrityError(
                f"symlink not allowed in artifact: {rel_path}"
            )
        if not file_path.is_file():
            raise PBasexArtifactIntegrityError(
                f"artifact file missing during digest verification: {rel_path}"
            )
        actual = sha256_hex(file_path)
        if actual != expected_hex:
            raise PBasexArtifactIntegrityError(
                f"digest mismatch for {rel_path}: expected {expected_hex}, got {actual}"
            )
```

- [ ] **Step 2: Run the new tests and verify they pass**

Run:

```bash
uv run pytest \
  tests/test_artifact_io.py::test_verify_digests_does_not_walk_artifact_directory \
  tests/test_basis_model.py::TestPBasexBasisPersistence::test_load_ignores_unrelated_directory_entries \
  tests/test_model.py::TestPBasexPersistence::test_model_load_ignores_unrelated_directory_entries \
  -q
```

Expected: `3 passed`.

- [ ] **Step 3: Run required-path integrity regression tests**

Run:

```bash
uv run pytest \
  tests/test_basis_model.py::TestPBasexBasisPersistence::test_basis_load_rejects_missing_manifest_key \
  tests/test_basis_model.py::TestPBasexBasisPersistence::test_basis_load_rejects_extra_manifest_key \
  tests/test_basis_model.py::TestPBasexBasisPersistence::test_basis_load_rejects_symlinked_file \
  tests/test_basis_model.py::TestPBasexBasisPersistence::test_basis_load_rejects_symlinked_dir \
  tests/test_model.py::TestPBasexPersistence::test_model_load_rejects_missing_manifest_key \
  tests/test_model.py::TestPBasexPersistence::test_model_load_rejects_extra_manifest_key \
  tests/test_model.py::TestPBasexPersistence::test_model_load_rejects_symlinked_file \
  tests/test_model.py::TestPBasexPersistence::test_model_load_rejects_symlinked_dir \
  -q
```

Expected: `8 passed`.

- [ ] **Step 4: Commit the implementation**

```bash
git add \
  src/pypbasex/_artifact_io.py \
  tests/test_artifact_io.py \
  tests/test_basis_model.py \
  tests/test_model.py
git commit -m "fix: ignore unrelated artifact directory entries"
```

### Task 3: Complete Verification

**Files:**

* Verify only

- [ ] **Step 1: Run the complete test suite**

Run:

```bash
uv run pytest
```

Expected: all tests pass.

- [ ] **Step 2: Run lint and format checks**

Run:

```bash
uv run ruff check .
uv run ruff format --check .
```

Expected: both commands exit successfully with no diagnostics.

- [ ] **Step 3: Confirm the committed diff is scoped**

Run:

```bash
git status --short
git show --stat --oneline HEAD
git diff HEAD^ -- \
  src/pypbasex/_artifact_io.py \
  tests/test_artifact_io.py \
  tests/test_basis_model.py \
  tests/test_model.py
```

Expected: no uncommitted implementation changes, one focused implementation
commit, and no changes outside the four planned files.
