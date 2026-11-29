# Evaluate the patched upstream parser without reading the host or fetching drivers.
{ nixpkgs, nixgl }:
let
  pkgs = import nixpkgs { system = "x86_64-linux"; };
  detectedVersion = text:
    (import nixgl {
      inherit pkgs;
      enable32bits = false;
      nvidiaVersionFile = builtins.toFile "nvidia-version-fixture" text;
    }).auto.nvidiaDrivers.version;
in
assert detectedVersion "NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.78  Wed May 8\n" == "550.78";
assert detectedVersion "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  615.71.09  Release Build  (root@build-host)\nGCC version: gcc 16.2.1\n" == "615.71.09";
assert detectedVersion "NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  570.124.04  Release Build\n" == "570.124.04";
assert detectedVersion "not an NVIDIA version file\n" == null;
true
