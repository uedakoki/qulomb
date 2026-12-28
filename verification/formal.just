kani_dir := "target/kani-0.68-env"

# Install Kani and its pinned dependencies in a new directory.
setup-kani directory=kani_dir:
    bash verification/kani_env.sh setup "$1"

# Check Rust proofs offline in the prepared environment.
verify-kani directory=kani_dir:
    bash verification/kani_env.sh run "$1"

# Run the specification checks before the Rust proofs.
verify-formal directory=kani_dir: verify-specs (verify-kani directory)
