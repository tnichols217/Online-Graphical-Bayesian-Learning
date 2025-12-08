{
  description = "Online-Graphical-Bayesian-Learning";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      ...
    }@inputs:
    inputs.flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import inputs.nixpkgs { inherit system; };

        treefmtconfig = inputs.treefmt-nix.lib.evalModule pkgs {
          projectRootFile = "flake.nix";
          programs = {
            nixfmt.enable = true;
            toml-sort.enable = true;
            yamlfmt.enable = true;
            shellcheck.enable = true;
            shfmt.enable = true;
            prettier.enable = true;
          };
          settings.formatter.shellcheck.excludes = [ ".envrc" ];
        };
      in
      rec {
        devShells = rec {
          rs = pkgs.mkShell {
            packages = (
              with pkgs;
              [
                rustPlatform.rustLibSrc
                stdenv
                clang
                llvm_20
                gcc
                rocmPackages.clr
                vulkan-loader
                vulkan-tools
                mesa
              ] ++ packages.build.nativeBuildInputs
            );
            LD_LIBRARY_PATH="${pkgs.libgcc}/lib:${pkgs.libclang.lib}/lib:${pkgs.llvm_20.lib}/lib:${pkgs.stdenv.cc.cc.lib}/lib";
            RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";
          };
          default = rs;
        };
        formatter = treefmtconfig.config.build.wrapper;
        checks = {
          formatter = treefmtconfig.config.build.check self;
        };
        packages = rec {
          build = pkgs.callPackage ./nix/build.nix { };
          docker = pkgs.callPackage ./nix/docker.nix { app = build; };
          default = build;
        };
      }
    );
}
