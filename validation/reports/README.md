# Generated reports

This directory contains machine-readable reports produced by `opnca validate`,
`opnca benchmark`, and `reproducibility/reproduce_all.sh`. Reports record the
available input hashes, configuration or plan hashes, package/toolchain metadata,
tolerances, and measured outcomes.

Do not hand-edit generated JSON. Regenerate it with the command named in the report or
the repository reproduction script.

[`benchmarks.md`](benchmarks.md) retains human-readable benchmark observations whose
raw Criterion data normally lives under the untracked `target/criterion/` tree. Its
numbers are scoped to the stated workload and development machine.
