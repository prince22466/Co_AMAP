#!/usr/bin/env bash
set -euo pipefail

run_dir=/data/squares-in-squares-temp2/fq-20261207
mkdir -p "$run_dir"
cd "$run_dir"
exec > >(tee -a setup.log) 2>&1

revision=06d9a4590005b3d9a75f71d902584cd2862e57b0
rust_release=1.91.1
rustup_url=https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init
zig_archive=zig-x86_64-linux-0.15.2.tar.xz
zig_sha=02aa270f183da276e5b5920b1dac44a63f1a49e55050ebde3aecc9eb82f93239

export RUSTUP_HOME=$run_dir/rustup CARGO_HOME=$run_dir/cargo
export ZIG_GLOBAL_CACHE_DIR=$run_dir/zig-cache

if [[ ! -x cargo/bin/rustc ]]; then
    curl -fsSL --retry 2 -o rustup-init "$rustup_url"
    curl -fsSL --retry 2 -o rustup-init.sha256 "$rustup_url.sha256"
    printf '%s  rustup-init\n' "$(awk '{print $1; exit}' rustup-init.sha256)" | sha256sum --check
    chmod u+x rustup-init
    ./rustup-init -y --no-modify-path --profile minimal --default-toolchain "$rust_release"
fi

if [[ ! -x ${zig_archive%.tar.xz}/zig ]]; then
    if ! printf '%s  %s\n' "$zig_sha" "$zig_archive" | sha256sum --check --status; then
        curl -fsSL --retry 2 -o "$zig_archive" "https://ziglang.org/download/0.15.2/$zig_archive"
    fi
    printf '%s  %s\n' "$zig_sha" "$zig_archive" | sha256sum --check
    python3 -m tarfile -e "$zig_archive" .
fi

if [[ ! -d evand/.git ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/evand/square-packing.git evand
    git -C evand sparse-checkout init --cone
    git -C evand sparse-checkout set search/packer
fi
git -C evand checkout --detach "$revision"
git -C evand rev-parse HEAD

cat > cc <<'LINKER'
#!/usr/bin/env bash
exec "$(dirname "$0")/zig-x86_64-linux-0.15.2/zig" cc "$@"
LINKER
chmod u+x cc
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=$run_dir/cc CC=$run_dir/cc

cargo/bin/rustc --version
cargo/bin/cargo build --release --locked --jobs 6 --bin fq --manifest-path evand/search/packer/Cargo.toml
printf '%s\n' 'Completed the FQ build.'
