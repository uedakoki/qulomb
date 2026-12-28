{
  description = "Qulomb development environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    nixgl = {
      url = "github:nix-community/nixGL/4306ae1d15adf3d386f1462b330d4f2648404711";
      flake = false;
    };
  };

  outputs =
    { nixpkgs, nixgl, rust-overlay, ... }:
    let
      systems = [
        "aarch64-darwin"
        "x86_64-linux"
      ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in
    {
      apps.x86_64-linux.vulkan-nvidia =
        let
          pkgs = import nixpkgs { system = "x86_64-linux"; };
          patchedNixGL = pkgs.applyPatches {
            name = "nixgl-qulomb";
            src = nixgl;
            patches = [ ./nix/nixgl-compat.patch ];
          };
          launcher = pkgs.writeShellApplication {
            name = "qulomb-vulkan-nvidia";
            runtimeInputs = [ pkgs.nix pkgs.vulkan-tools ];
            text = ''
              if [ "$#" -eq 0 ]; then
                echo "Usage: qulomb-vulkan-nvidia COMMAND [ARGS...]" >&2
                exit 2
              fi
              # Defer host detection and driver acquisition to explicit invocation.
              wrapper=$(nix build --impure --no-link --print-out-paths --expr '
                let
                  pkgs = import ${nixpkgs} {
                    system = "x86_64-linux";
                    config.allowUnfreePredicate = pkg: pkgs.lib.getName pkg == "nvidia";
                  };
                  nixGL = import ${patchedNixGL} { inherit pkgs; enable32bits = false; };
                in nixGL.auto.nixVulkanNvidia
              ')
              # Host implicit layers can depend on libraries outside this Nix environment.
              export VK_LOADER_LAYERS_DISABLE="~implicit~''${VK_LOADER_LAYERS_DISABLE:+,$VK_LOADER_LAYERS_DISABLE}"
              exec "$wrapper"/bin/nixVulkanNvidia-* "$@"
            '';
          };
        in
        {
          type = "app";
          meta.description = "Run a command with the host NVIDIA Vulkan driver in Nix";
          program = "${launcher}/bin/qulomb-vulkan-nvidia";
        };

      devShells = forAllSystems (
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ rust-overlay.overlays.default ];
            config.allowUnfreePredicate = pkg:
              nixpkgs.lib.getName pkg == "cuda_nvrtc";
          };
          rustToolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
          lean = pkgs.stdenvNoCC.mkDerivation rec {
            pname = "lean";
            version = "4.36.0";
            src = pkgs.fetchurl {
              url = "https://github.com/leanprover/lean4/releases/download/v${version}/lean-${version}-linux.tar.zst";
              sha256 = "2b7ab1ed8b92d2e6abfaf41344823b510064dbc9c0260cac73eb496ab2dea6eb";
            };
            nativeBuildInputs = [ pkgs.zstd pkgs.autoPatchelfHook ];
            dontStrip = true;
            installPhase = ''
              runHook preInstall
              mkdir -p "$out"
              cp -R . "$out/"
              runHook postInstall
            '';
          };
          darwinCargo = pkgs.writeShellScriptBin "cargo" ''
            # Set the fallback after system shells have stripped dyld variables.
            export DYLD_FALLBACK_LIBRARY_PATH="${pkgs.lib.makeLibraryPath [ pkgs.zstd ]}''${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
            # Dependency build scripts need the dyld environment. Clippy uses its own workspace wrapper.
            export RUSTC_WRAPPER= CARGO_BUILD_RUSTC_WRAPPER=
            exec ${rustToolchain}/bin/cargo "$@"
          '';
          basePackages = with pkgs; [
            rustToolchain
            cargo-deny
            cmake
            boost
            actionlint
            just
            maturin
            # pip-api invokes Python in a subprocess, where the Nix app's pip is not visible.
            (writeShellScriptBin "pip-audit" ''
              export PIPAPI_PYTHON_LOCATION=${(python3.withPackages (ps: [ ps.pip ])).interpreter}
              exec ${pip-audit}/bin/pip-audit "$@"
            '')
            pre-commit
            python313
            ruff
            shellcheck
            rustup
            ty
            # Keep Nix Python dependencies outside uv's locked project environment.
            (writeShellScriptBin "uv" ''
              unset PYTHONPATH
              exec ${uv}/bin/uv "$@"
            '')
          ];
        in
        {
          default = pkgs.mkShell (
            {
              packages = pkgs.lib.optional pkgs.stdenv.isDarwin darwinCargo ++ basePackages;
              shellHook = ''
                export CARGO_TARGET_DIR="$PWD/target/nix"
              '';
            }
            // pkgs.lib.optionalAttrs pkgs.stdenv.isDarwin {
              # The bundled LLVM also links against zstd when all features are enabled.
              buildInputs = [ pkgs.zstd ];
            }
            // pkgs.lib.optionalAttrs pkgs.stdenv.isLinux (
              let
                cudaNvrtcLib = pkgs.cudaPackages_13_2.cuda_nvrtc.lib;
              in
              {
                # This output contains both libnvrtc and libnvrtc-builtins.
                # Host driver libraries deliberately stay out of this search
                # path; cuda-doctor resolves and preloads exact files for its
                # diagnostic subprocess only.
                packages = basePackages ++ [
                  cudaNvrtcLib
                  # Keep the bundled clang, linker and libraries private to Lean.
                  (pkgs.linkFarm "lean-tools" {
                    "bin/lean" = "${lean}/bin/lean";
                  })
                ];
                LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
                  pkgs.stdenv.cc.cc.lib
                  pkgs.zlib
                  cudaNvrtcLib
                ];
              }
            )
          );
        }
      );
    };
}
