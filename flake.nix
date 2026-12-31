{
  description = "wattdog: in-kernel sched_ext eBPF neural network + hardware power profiler & optimizer for Linux";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      inherit (pkgs.rustPlatform.rust.rustc) llvmPackages;
    in
    {
      packages.${system} = {
        wattdog = pkgs.rustPlatform.buildRustPackage {
          pname = "wattdog";
          version = "0.8.0";

          src = pkgs.lib.cleanSource ./.;
          cargoLock.lockFile = ./Cargo.lock;

          nativeBuildInputs = with pkgs; [
            pkg-config
            rustPlatform.bindgenHook
            llvmPackages.bintools-unwrapped
          ];

          buildInputs = with pkgs; [
            elfutils
            zlib
            zstd
          ];

          env = {
            BPF_CLANG = pkgs.lib.getExe llvmPackages.clang-unwrapped;
            BPF_EXTRA_CFLAGS_PRE_INCL = "-idirafter ${pkgs.lib.getInclude pkgs.stdenv.cc.libc}/include";
          };

          meta = {
            description = "In-kernel sched_ext eBPF neural network + hardware power profiler & optimizer for Linux";
            homepage = "https://github.com/frogscooper/wattdog";
            license = with pkgs.lib.licenses; [
              mit
              asl20
              gpl2Only
            ];
            platforms = [ system ];
            mainProgram = "wattdog";
          };
        };

        default = self.packages.${system}.wattdog;
      };

      apps.${system}.default = {
        type = "app";
        program = "${self.packages.${system}.wattdog}/bin/wattdog";
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          rustc
          cargo
          rustfmt
          clippy
          pkg-config
          llvmPackages.clang-unwrapped
          llvmPackages.bintools-unwrapped
          elfutils
          zlib
          zstd
          libbpf
        ];

        env = {
          BPF_CLANG = pkgs.lib.getExe llvmPackages.clang-unwrapped;
          BPF_EXTRA_CFLAGS_PRE_INCL = "-idirafter ${pkgs.lib.getInclude pkgs.stdenv.cc.libc}/include";
          LIBCLANG_PATH = "${llvmPackages.libclang.lib}/lib";
        };
      };
    };
}
