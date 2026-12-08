# Contributing to Holoscan Radar

Thank you for considering contributing to Holoscan Radar! We welcome fixes,
improvements, and ideas from the radar and Holoscan communities.

Contribute a fix, improve an existing operator or example application, or
propose a new radar capability. Fork this repository, make your changes on a
branch, and open a pull request against `main` with signed-off commits.

## In this project

Holoscan Radar holds GPU radar signal-processing operators, the shared radar
helpers they build on, and example radar applications that demonstrate them.
Related contributions may belong in:

- [Holoscan Applications](https://github.com/nvidia-holoscan/holoscan-applications)
  or your own repository for standalone applications that also rely on other
  modules or libraries.
- [HoloHub](https://github.com/nvidia-holoscan/holohub) to register a project
  you maintain elsewhere so others can find it.
- A separate Holoscan Module repository for reusable operators that build on
  Holoscan Radar or fall outside its scope below; see the
  [Create a Module tutorial](https://github.com/nvidia-holoscan/holoscan-tutorials/tree/main/tutorials/holoscan-modules/create-a-module).
- [Holoscan SDK issues](https://github.com/nvidia-holoscan/holoscan-sdk/issues)
  and [Holoscan CLI](https://github.com/nvidia-holoscan/holoscan-cli) for SDK
  and CLI bugs and feature requests.

Report vulnerabilities through [SECURITY.md](SECURITY.md#reporting-a-vulnerability)
instead of opening a public issue or pull request.

## Before you contribute

Holoscan Radar accepts contributions from NVIDIA teams and external
contributors. We consider new operators and applications on a case-by-case
basis, and we may request that you develop and maintain them in a separate
repository.

Open an [issue](https://github.com/nvidia-holoscan/holoscan-radar/issues) to
align with the maintainers before you start work on changes with large impact:

- a new operator, application, or processing workflow;
- changes to public headers, parameters, defaults, or wire schemas;
- a new build or runtime dependency.

Bug fixes, tests, and documentation improvements can go directly to a pull
request for discussion.

The current scope is FMCW SISO, SIMO, MIMO-TDM, and MIMO-DDM processing and
SAR image formation; see [Workflows](docs/WORKFLOWS.md). Other waveforms and
modes, such as Pulse-Doppler, PVA, CDM/BPM, FDM, and PMCW, are not in scope
today, and likely need maintainer alignment before contributions will be
considered. Operators, applications, and tests run on a CUDA-capable NVIDIA
GPU; CPU fallbacks and GPU-optional modes are generally not accepted.

Contributing a new operator or application means you maintain it after it
merges. Please name its maintainers in the pull request, and fix test failures
and SDK incompatibilities as they arise. Components that are no longer
maintained may be deprecated and removed.

## Development setup

Follow the [quick start](README.md#quick-start) to set up the host workflow.
Builds, tests, and applications run in containers started by
`./holoscan-radar`. The [developer guide](DEVELOPER.md) covers:

- [the full test suite](DEVELOPER.md#from-the-host-full-test-suite) and
  [targeted builds inside a development container](DEVELOPER.md#inside-a-development-container);
- [the pinned lint workflow](DEVELOPER.md#pinned-lint-workflow), which runs the
  same pre-commit hooks as CI;
- [implementing and reviewing operators](DEVELOPER.md#implementing-and-reviewing-operators).

Read the [architecture](docs/ARCHITECTURE.md) and
[testing requirements](docs/TESTING.md) before nontrivial changes. Tests check
results against independent analytic predictions.

## Testing and review

Open a draft pull request if you want early feedback. Before requesting review:

- Run `pre-commit run --all-files` and the tests relevant to your change; run
  the full `./holoscan-radar test` suite for broad changes. State any tests you
  could not run.
- Report the SDK version, GPU and platform, exact test commands, and results in
  the pull request.
- Update public headers, parameter and wire schemas, owner READMEs, Python
  bindings, and tests together, and call out public interface or behavior
  changes.
- Bump the `version` and add a `changelog` entry in the `metadata.json` of each
  operator or application you change.

Lint runs automatically on pull requests. GPU builds and tests start after a
maintainer reviews the pull request and requests a build; see
[Blossom CI](DEVELOPER.md#blossom-ci-for-pull-requests). Merging requires an
approving review from a code owner and passing checks.

Pull requests are squash-merged into a single commit with an `Area: Summary`
title, for example `Operators: Add CFAR detector`. See
[RELEASING.md](RELEASING.md) for release branches and backports.

## Sign off your commits

We require that all contributors sign off on their commits. This certifies that
the contribution is your original work, or you have rights to submit it under
the same license, or a compatible license.

Any contribution containing commits that are not signed-off will not be accepted.

Add a `Signed-off-by` trailer to every commit with:

```bash
git commit -s -m "Describe your change"
```

This appends a trailer using your configured Git name and email address:

```text
Signed-off-by: Your Name <your@email.com>
```

The sign-off certifies the
[Developer Certificate of Origin](https://developercertificate.org/): you have
the right to submit the contribution under the repository's
[Apache 2.0 license](LICENSE).

### Full text of the DCO

The certificate below is also published at <https://developercertificate.org/>.

```text
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```
