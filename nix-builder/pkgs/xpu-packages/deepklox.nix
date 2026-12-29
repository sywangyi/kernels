{
  lib,
  stdenv,
  fetchgit,
  cmake,
  ninja,
  python3,
  torch ? null,
  setupXpuHook,
  ocloc,
  oneapi-torch-dev,
  patchelf,
  deepkloxConfig ? { },
}:

let
  effective-oneapi-torch-dev = oneapi-torch-dev.override { inherit stdenv; };
in
stdenv.mkDerivation {
  pname = "deepklox";
  version = "08da641d";

  src = fetchgit {
    url = "https://github.com/intel/DeepKLOX.git";
    rev = "08da641d0cebd712942351be81d36cc49cedfb3e";
    fetchSubmodules = true;
    hash = "sha256-Ykw6xPObU4ovySuJM0gqi+yk0XG3AfO2Abav9qNPrhQ=";
  };

  nativeBuildInputs = [
    cmake
    ninja
    patchelf
    setupXpuHook
    ocloc
    effective-oneapi-torch-dev
    (python3.withPackages (ps: [ torch ps.setuptools ps.ninja ps.packaging ps.psutil ]))
  ];

  buildInputs = [
    torch
    torch.cxxdev
  ];

  dontConfigure = true;

  postPatch = ''
    substituteInPlace setup.py --replace-fail '"cmake>=3.26",' ""
  '';

  env = {
    GPU_ARCHS = deepkloxConfig.arch or "cri";
    DEEPKLOX_ENABLED_KERNELS = lib.concatStringsSep "," (deepkloxConfig.kernels or [ "mha_prefill" ]);
    DEEPKLOX_MHA_HEAD_DIMS = lib.concatStringsSep "," (map toString (deepkloxConfig.head-dims or [ 128 ]));
    DEEPKLOX_MHA_DTYPES = lib.concatStringsSep "," (deepkloxConfig.dtypes or [ "bf16" ]);
    DEEPKLOX_MHA_VARLEN = if deepkloxConfig.varlen or false then "true" else "false";
    DEEPKLOX_MHA_PAGED = if deepkloxConfig.paged or false then "true" else "false";
    DEEPKLOX_MHA_PAGE_SIZES =
      if (deepkloxConfig.page-sizes or [ ]) == [ ] then
        "none"
      else
        lib.concatStringsSep "," (map toString deepkloxConfig.page-sizes);
    MKLROOT = effective-oneapi-torch-dev;
    SYCL_ROOT = effective-oneapi-torch-dev;
  };

  buildPhase = ''
    runHook preBuild
    python setup.py build_ext --inplace
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p "$out"
    cp -r deepklox "$out/"
    patchelf --set-rpath '$ORIGIN' "$out"/deepklox/_C*.so
    runHook postInstall
  '';
}