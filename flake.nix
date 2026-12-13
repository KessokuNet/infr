{
  description = "infr development environment";

  # The pinned rev in flake.lock is the record: `nix flake update`
  # (then commit flake.lock) is the only update path, and activating
  # a checkout needs no account and, once the closure is downloaded,
  # no network.
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { nixpkgs, ... }:
    let
      # The systems with a current stable Rust in nixpkgs; Windows and
      # Intel Macs use the native installs in docs/setup.md.
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in
    {
      formatter = forAllSystems (system: nixpkgs.legacyPackages.${system}.nixfmt);

      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          # rustPackages is nixpkgs' current stable set.
          rust = pkgs.rustPackages;
          # Rootless Podman needs a signature policy; where the distro
          # ships none (true of Debian), write upstream's permissive
          # default, but only when no system or user policy exists.
          podmanHook = ''
            if command -v podman >/dev/null 2>&1; then
              infr_policy_dir="''${XDG_CONFIG_HOME:-$HOME/.config}/containers"
              if [ ! -e /etc/containers/policy.json ] && [ ! -e "$infr_policy_dir/policy.json" ]; then
                mkdir -p "$infr_policy_dir"
                printf '%s\n' '{"default":[{"type":"insecureAcceptAnything"}]}' > "$infr_policy_dir/policy.json"
              fi
              unset infr_policy_dir
            fi
          '';
        in
        {
          default = pkgs.mkShell {
            # Kept in sync with the tool checks in .agents/prepare.
            packages = [
              rust.rustc
              rust.cargo
              rust.clippy
              rust.rustfmt
              pkgs.clang
              pkgs.lld
              pkgs.pkg-config
              # glslc, which infr-vulkan/build.rs runs on every shader.
              pkgs.shaderc
              pkgs.sccache
              pkgs.cargo-nextest
            ]
            ++ pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [
              pkgs.gcc
              pkgs.podman
            ];

            shellHook = ''
              # sccache keeps the TMPDIR its server started with, so a
              # vanished per-session TMPDIR breaks every later cc/rustc
              # invocation. Point it at a persistent directory instead.
              infr_tmpdir="''${XDG_CACHE_HOME:-$HOME/.cache}/infr/tmp"
              mkdir -p "$infr_tmpdir"
              export TMPDIR="$infr_tmpdir"
              unset infr_tmpdir
            ''
            + pkgs.lib.optionalString pkgs.stdenv.hostPlatform.isLinux podmanHook;
          };
        }
      );
    };
}
