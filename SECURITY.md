# Security & Responsible Scope Policy

## Civil Defensive Scope & Non-Certification Notice

`fgo_integrity` is an **open-source, civil, defensive localization and integrity-monitoring research project**.

- **No safety-of-life certification:** Nothing in this repository is certified or suitable for aviation, maritime, automotive, or safety-of-life navigation without independent formal verification and regulatory certification.
- **Observable-level defensive simulation only:** The interference injector (`InterferenceInjector`) operates strictly on offline GNSS observables (pseudorange, Doppler, $C/N_0$) to benchmark defensive Fault Detection & Exclusion (FDE) and Protection Level (PL) algorithms. This repository contains no RF waveform generation, transmission code, jamming tools, or spoofer-evasion optimization, and contributions of that nature will be rejected.

## Reporting Security or Integrity-Soundness Issues

If you discover a software vulnerability, a mathematical soundness bug that violates any hard safety invariant (`I1–I8` in [`SPEC.md`](SPEC.md)), or an accidental license/data-hygiene violation (`I6`/`I7`):

- Please open a GitHub Security Advisory (preferred for sensitive issues) or email `op.rksahu@gmail.com` with a minimal reproducible test case.
- Non-sensitive mathematical or engineering issues can be filed directly via GitHub Issues.
