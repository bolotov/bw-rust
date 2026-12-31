#!/bin/sh

MODE=$1
shift


# Determine the correct sed command.
if [ "$(uname)" = "Darwin" ] && command -v gsed >/dev/null 2>&1; then
    SED="gsed"
else
    SED="sed"
fi

# Use a unique project directory for each test case.
DIR=$(mktemp -d "${TMPDIR:-/tmp}/py2many-rust-XXXXXX")

cleanup() {
    if [ "$PY2MANY_KEEP_TEST_ROOT" = "1" ]; then
        echo "Kept Rust test project: $DIR"
    else
        rm -rf "$DIR"
    fi
}
trap cleanup EXIT

# Extract the embedded Cargo.toml content
# Look for lines between ```cargo and ```
# Remove the first 4 characters (e.g., "//! ") from each line
$SED -n '/```cargo/,/```/p' "$1" |
    $SED '1d;$d' |
$SED 's/^ *\/\/! *//' > "$DIR/Cargo.toml"
bin_name=$(basename "$1" .rs)
$SED "s/^.package.\$/[package]\nname=\"$bin_name\"/" \
    "$DIR/Cargo.toml" > "$DIR/Cargo.toml.tmp"
mv "$DIR/Cargo.toml.tmp" "$DIR/Cargo.toml"

# Now copy the argument to the target dir
mkdir -p "$DIR/src"
cp "$1" "$DIR/src/main.rs"
shift

if [ "$MODE" = "lint" ]; then
    cd "$DIR" || exit 1
    # uncomment if there are lint errors py2many didn't fix or was asked not to fix
    #cargo clippy --fix --allow-dirty
    cargo clippy
elif [ "$MODE" = "compile" ]; then
    cargo build --manifest-path "$DIR/Cargo.toml"
else
    cargo run --manifest-path "$DIR/Cargo.toml" "$@"
fi
