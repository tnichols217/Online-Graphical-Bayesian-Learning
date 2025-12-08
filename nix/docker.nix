{
  dockerTools,
  buildEnv,
  app,
  lib,
  static ? false,
}:
dockerTools.buildImage {
  name = "miniboost";
  tag = "latest";
  copyToRoot = buildEnv {
    name = "miniboosts";
    paths = [ app ];
    pathsToLink = [ "/bin" ];
  };
  config = {
    Entrypoint = [
      (lib.getExe app)
      "-"
    ];
    WorkingDir = "${app}";
  };
}
