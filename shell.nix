let
  pkgs = import <nixpkgs> {};
in
pkgs.mkShell {
  buildInputs = [
    (pkgs.python3.withPackages (python-pkgs: [
      python-pkgs.pmdarima
      python-pkgs.matplotlib
      python-pkgs.scikit-learn
      python-pkgs.tensorflow
    ]))
  ];
  shellHook = ''
  '';
}
