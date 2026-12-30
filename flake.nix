{
  description = "bend-whisper: speech to text in Bend, a port of Whisper's inference (tiny, base) checked against whisper.cpp";

  inputs = {
    # nixpkgs and the Lean that builds BendTT, as our other Bend libraries pin them
    bend-frp.url = "github:hhefesto/bend-frp";
    nixpkgs.follows = "bend-frp/nixpkgs";
    # whisper.cpp 1.9.5, the reference every stage was compared with (test/gate.sh, test/pieces.sh
    # and oracle/build.sh name this revision too), and sox and gcc beside it
    nixpkgs-ref.url = "github:NixOS/nixpkgs/23bf3288d87fd6d46b0f2ef6e7050b770839f5d6";
    # upstream Bend at 0e2f38f7 (2026-11-18, 2.0.40), as bend-squares builds it
    bend-src = {
      url = "github:bendlang/bend/0e2f38f759cc830849e489307f3d256a7d148288";
      flake = false;
    };
  };

  outputs = { self, nixpkgs, nixpkgs-ref, bend-frp, bend-src }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      ref = nixpkgs-ref.legacyPackages.${system};
      bendtt = pkgs.runCommandCC "bendtt" { nativeBuildInputs = [ bend-frp.packages.${system}.lean4 ]; } ''
        export HOME=$TMPDIR LEAN_CC=${pkgs.stdenv.cc}/bin/cc
        cp ${bend-src}/bend2/bendtt.lean .
        lean -c bendtt.c bendtt.lean
        leanc -O3 -DNDEBUG bendtt.c -o bendtt
        install -Dm755 bendtt $out/bin/bendtt
      '';
      bend = pkgs.writeShellScriptBin "bend" ''
        export BEND_NO_TELEMETRY=1 BUN_JSC_maxPerThreadStackUsage=33554432
        export BENDTT="''${BENDTT:-${bendtt}/bin/bendtt}"
        export PATH=${pkgs.clang}/bin:$PATH
        exec ${pkgs.bun}/bin/bun ${bend-src}/bend2/main.ts "$@"
      '';
    in {
      packages.${system} = {
        inherit bend bendtt;
        whisper-cpp = ref.whisper-cpp;
        # the package for the Bend hub, as `bend Package.bend --publish
        # hhefesto-whisper@VERSION` takes it (in a writable copy, after `bend
        # login`): hub/Package.bend, the LICENSE and every module
        hub = pkgs.runCommand "bend-whisper-hub" { } ''
          mkdir $out
          cp ${self}/hub/Package.bend ${self}/LICENSE ${self}/*.bend $out/
        '';
        default = self.packages.${system}.hub;
      };

      # Bend, and what the comparisons with whisper.cpp use. No `checks`: the
      # modules import the Bend hub's packages, which Bend fetches into
      # ~/.bend/lib when it first meets them, and a Nix build has no network;
      # ./check.zsh, ./mutants.zsh and test/*.sh are run from this shell.
      devShells.${system}.default = pkgs.mkShell {
        packages = [ bend pkgs.zsh ref.whisper-cpp ref.sox ref.gcc ];
      };
    };
}
