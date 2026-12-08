# Releasing Holoscan Radar

This document describes how Holoscan Radar branches, versions, and releases are managed.

## Branches

| Branch | Purpose | Merged by |
| --- | --- | --- |
| `main` | All development. Every change lands here first. | Code owners, after review |
| `release/vX.Y` | Stabilization and patch releases for minor version X.Y | Release managers |

- **Fix forward.** Bug and security fixes merge to `main` first and are then backported to the active release branch. Changes made only on a release branch are limited to release mechanics such as version metadata and release notes.
- **Release branches** are created from `main` at feature freeze for each new minor version. When the next minor version is released, the previous release branch is frozen (read-only) and kept for reference.

## Support policy

Only the latest minor release receives fixes. While a new minor release is being stabilized, critical fixes may also be backported to the current release. Users of older releases should upgrade. See [SECURITY.md](SECURITY.md) for reporting vulnerabilities.

## Contributing changes

- Open pull requests against `main`. Pull requests are squash-merged, so each one becomes a single commit with an `Area: Summary` subject (for example, `Operators: Add CFAR detector`). Commits must be signed off; see [CONTRIBUTING.md](CONTRIBUTING.md).
- To request a backport, ask in the pull request or add the `backport release/vX.Y` label. Backports are cherry-picked with `git cherry-pick -x`, one commit per original pull request, so every release commit records the `main` commit it came from.
- `main` and `release/**` are protected: changes require a pull request, an approving review from a code owner, and passing checks. Force-pushes and branch deletion are not allowed.

## Versions and tags

Holoscan Radar follows [Semantic Versioning](https://semver.org/).
`main` carries the next minor version. Each `release/vX.Y` branch carries its
latest patch version `X.Y.Z`, released or in preparation. Release `X.Y.Z` is
tagged `vX.Y.Z` on `release/vX.Y`.

Package versions come from checked-in files; the tag does not rewrite them.
Before building release artifacts, synchronize:

- `CMakeLists.txt`: `project(... VERSION X.Y.Z)`;
- `pyproject.toml`: `[project].version`;
- `python/holoscan-radar-meta/pyproject.toml`: `[project].version` and its `holoscan-radar-cu13` pin;
- `metadata.json`: `module.version`.

Update versioned package examples at the same time. Dependency versions,
wire-schema versions, and historical changelog entries have their own meaning
and do not change merely because a release number changes.

Operator and application `metadata.json` versions track each component's own
changes, not the project version. Bump a component's `version` and add a
`changelog` entry in the pull request that changes that component.

Release-validation builds use the final package version `X.Y.Z`. Keep them in
private validation storage until approved; do not publish successive validation
builds under the same version to a public package index.

Release tags are created only by release managers on `release/vX.Y`.
Tags are annotated and immutable. A published tag or artifact is never moved,
replaced, or reused; a subsequent change requires a new patch version.

## Release process

1. **Feature freeze.** A release manager creates `release/vX.Y` from a passing `main` commit, then bumps `main` to the next minor version, `X.(Y+1).0`, so `main` builds never share a version with the release branch. After freeze, only bug, security, documentation, and packaging fixes are backported; other changes require release-manager approval.
2. **Prepare the version.** Set the checked-in versions to `X.Y.Z` and update package examples and release notes. A minor release keeps the `X.Y.0` that `release/vX.Y` inherited from `main` at feature freeze; a patch release increments `Z` on `release/vX.Y`.
3. **Build and validate.** Build the native DEB/TGZ from the intended release commit. Record that commit, the SDK/container environment, artifact checksums, and validation results. Run the [full GPU and packaging suite](DEVELOPER.md#from-the-host-full-test-suite), the [pinned lint suite](DEVELOPER.md#pinned-lint-workflow), and the release security review. Keep artifacts private until approval. If a change is needed, build and validate again from the updated commit.
4. **General availability.** After approval, create `vX.Y.Z` on the validated commit, publish the validated artifacts, and create a GitHub Release with release notes. Publish the same artifact bytes that passed validation. Release notes identify supported platforms/SDK versions, available artifacts, and known limitations.
5. **Patch releases.** Fixes land on `main`, are backported to the active release branch, and repeat steps 2–4 with an incremented patch version.

There is no fixed release schedule; releases are made as features and fixes are ready.
These instructions prepare a release; changing version files does not publish one.

## Release artifacts

Release managers publish the following build artifacts after validation.

| Artifact | Package or filename | Distribution |
| --- | --- | --- |
| Source | `vX.Y.Z` tag | GitHub tag and GitHub Release with release notes; no binary assets |
| Debian packages | `holoscan-radar`, which depends on `holoscan-radar-cuda-<N>`, which depends on `libholoscan-radar-dev-cuda-<N>` (development files), which depends on `libholoscan-radar-cuda-<N>` (runtime libraries); 1.0.0 is package version `1.0.0.1.0-1` with CUDA 13 | CUDA network repository and the `holoscan-radar-local-repo-ubuntu2404-X.Y.Z_*.deb` local-repository installer, both on the [downloads page](https://developer.nvidia.com/holoscan-radar-downloads) |
| Native archive | `holoscan_radar-linux-<arch>-<version>_cuda<N>-archive.tar.xz`; `<arch>` is `x86_64` or `sbsa`; 1.0.0 is `holoscan_radar-linux-x86_64-1.0.0.1.0_cuda13-archive.tar.xz` | NVIDIA redistributable download with checksums in `redistrib_X.Y.Z.json`, on the [downloads page](https://developer.nvidia.com/holoscan-radar-downloads) |

Installing `holoscan-radar` pulls in the runtime libraries and development files.
No Python wheel is published; build `holoscan-radar-cu13` and the metadata-only
`holoscan-radar` from source as described in [Python wheels](DEVELOPER.md#python-wheels). See
[package contents and consumption](pkg/holoscan-radar/README.md).

## Roles

- **Release managers:** JC Fillion-Robin, Tom Birdsong, Julien Jomier
- **Code owners:** Dylan Eustice, Dan Campbell, Tom Birdsong, Wenqi Li
