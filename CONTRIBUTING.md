# Contributing

Thanks for helping. Bug reports with a file that shows the problem are the most useful thing you
can send; if the file is private, a description of how it was made helps too.

## Changes

- `cargo fmt --all`, `cargo clippy --workspace --all-targets -- -D warnings` and
  `cargo test --workspace --release` should pass. Run `scripts/fetch-conformance.sh` and
  `scripts/make-fixtures.sh` once first.
- Keep the output the same at every thread count: the tests check it.
- A change that makes something faster should say by how much, on which files and machine.
- Commit messages are one line in the conventional form (`fix: ...`, `feat: ...`, `perf: ...`).

## Licensing of contributions

Unless you say otherwise, a contribution you submit is licensed under MIT or Apache 2.0, as
PrimeJPEG is, without further terms. Those licenses let anyone, the maintainers' commercial edition
included, build on it as long as the license notices are kept.

## Security

Please do not open public issues for security problems; see [SECURITY.md](SECURITY.md).
