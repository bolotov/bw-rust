# Rust Transpiler for [band-wagon](https://github.com/bolotov/band-wagon)

Transpiles Python AST to idiomatic, safe [Rust](https://rust-lang.org) code (Edition 2021).

## Entry-Point & Script Strategy
- **Pattern B (Explicit Entry)**: Script targets wrapped into `pub fn main()`.
- Top-level executable statements move inside `main()`, converting script-local
  variables into `let mut` bindings.

## LanguageTraits Configuration
- `static_separator`: `"::"`
- `import_separator`: `"::"`
- `list_methods`: `{"append": "push"}`

## Build & Tooling
- Compiler: `rustc` / `cargo`
- Formatter: `rustfmt`
- Linter: `cargo clippy`
