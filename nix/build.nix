{
  lib,
  rustPlatform,
  pkg-config,
  ...
}:
rustPlatform.buildRustPackage {
  pname = "rust-stats-practice";
  version = "0.0.1";
  src = ./../src;

  cargoLock = {
    lockFile = ../src/Cargo.lock;
  };

  nativeBuildInputs = [
    pkg-config
  ];

  meta.mainProgram = "compiler";
}
