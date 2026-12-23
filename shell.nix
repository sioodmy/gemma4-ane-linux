{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  packages = with pkgs; [
    gcc
    gnumake
    python3
    curl
    jq
  ];
  shellHook = ''
    echo "gemma4-ane-linux shell ready (make -j4 | make chat | make web-chat)" >&2
  '';
}
