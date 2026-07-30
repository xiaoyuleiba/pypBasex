# Tolerant Artifact Directory Loading

## Context

`PBasexBasis.load()` and `PBasex.load()` validate every file declared by an
artifact's metadata. The shared `verify_digests()` helper also walks the complete
artifact directory and rejects files that are absent from the digest manifest.
Consequently, macOS `.DS_Store` files, user notes, and unrelated subdirectories
prevent an otherwise valid basis or model from loading.

Artifact integrity depends on the required manifest entries and their contents.
Files that are neither declared nor read by pypBasex do not affect the loaded
basis or model.

## Goals

* Load valid basis and model artifacts when their directories contain unrelated
  files or subdirectories.
* Continue to require the complete, exact pypBasex digest and array manifests.
* Continue to validate every required file's path, SHA-256 digest, array schema,
  and numerical metadata.
* Preserve path confinement by rejecting symbolic links on required files and
  their artifact-relative parent directories.

## Non-goals

* Allowing optional or unknown entries in the `digests` or `arrays` metadata
  objects.
* Loading additional artifact data from user files.
* Changing artifact schema versions or saved artifact layouts.
* Deleting, modifying, hashing, or interpreting unrelated directory entries.

## Considered Approaches

### Allow selected filenames

An allowlist could ignore `.DS_Store` and a small set of known operating-system
files. This fixes the immediate macOS case but still rejects notes and future
platform-specific files. It also requires maintaining a list unrelated to the
artifact schema.

### Ignore every undeclared filesystem entry

The loader can validate only the exact required manifest and the files named by
it. Unrelated files and directories are ignored. This directly reflects which
inputs influence loading and permits users to keep notes beside artifacts.

This is the selected approach.

### Accept extra manifest entries

The loader could treat the manifest as an extensible superset and validate every
declared entry. This changes the artifact format, introduces undefined extension
semantics, and weakens detection of malformed metadata. It is outside the
requested scope.

## Design

`verify_digests()` will stop recursively rejecting filesystem entries that are
absent from `expected_digests`. It will iterate over the digest manifest and
validate only declared files.

For each declared relative path, validation will proceed from the artifact root
through every parent component to the file:

1. The relative path must remain normalized and confined to the artifact root.
2. Every artifact-relative parent component must be a real directory and must
   not be a symbolic link.
3. The required file must be a regular file and must not be a symbolic link.
4. Its SHA-256 digest must equal the stored digest.

`validate_digest_manifest()` remains unchanged. Basis and model loaders will
therefore continue to reject missing or extra digest keys. Their exact `arrays`
manifest checks also remain unchanged.

An undeclared entry has no effect on loading, regardless of its filename,
location, file type, contents, or symbolic-link status. This is safe because the
loader does not open, traverse, or otherwise consume it. A symbolic link remains
invalid when it occupies any path component required to reach a declared file.

## Error Behavior

Existing error categories remain unchanged:

* malformed or escaping manifest paths raise `PBasexArtifactFormatError`;
* missing required files, required-path symbolic links, and digest mismatches
  raise `PBasexArtifactIntegrityError`;
* unrelated entries do not produce warnings or errors.

## Testing

Tests will cover both `PBasexBasis.load()` and `PBasex.load()` with:

* a top-level `.DS_Store`;
* a top-level text note;
* an unrelated nested directory containing arbitrary files;
* unchanged rejection of symbolic links used as required files or required
  parent directories;
* unchanged rejection of missing and extra digest-manifest entries.

The implementation will be accepted when the focused persistence tests and the
complete test suite pass, followed by Ruff lint and formatting checks.
