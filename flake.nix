{
  description = "Gemma 4 E2B native C/NEON + Apple M1 ANE runtime and test chat";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "aarch64-linux";
      pkgs = import nixpkgs { inherit system; };

      gemma4-ane = pkgs.stdenv.mkDerivation {
        pname = "gemma4-ane-linux";
        version = "0.1.0";
        src = ./.;

        nativeBuildInputs = [ pkgs.gnumake ];

        buildPhase = ''
          runHook preBuild
          make -j"$NIX_BUILD_CORES" all
          runHook postBuild
        '';

        installPhase = ''
          runHook preInstall
          mkdir -p "$out/bin" "$out/lib" "$out/share/gemma4-ane/chat"
          cp build/gemma4-ane build/ane_bench build/gguf_inspect build/ane_hwx_run build/test_litert_shim "$out/bin/"
          cp build/libLiteRtCoreAiLinux.so "$out/lib/"
          patchelf --set-rpath "$out/lib" "$out/bin/test_litert_shim"
          cp chat/server.py chat/index.html "$out/share/gemma4-ane/chat/"
          runHook postInstall
        '';
      };

      chatApp = pkgs.writeShellApplication {
        name = "gemma4-chat";
        runtimeInputs = [ gemma4-ane ];
        text = ''
          MODEL="''${GEMMA4_MODEL:-models/gemma-4-E2B-it-Q4_0.gguf}"
          BACKEND="''${GEMMA4_BACKEND:-cpu}"
          if [ ! -f "$MODEL" ]; then
            echo "Missing model: $MODEL" >&2
            echo "Download it with: make download-model (or set GEMMA4_MODEL=/path/to/gemma-4-E2B-it-Q4_0.gguf)" >&2
            exit 1
          fi
          exec gemma4-ane --chat --backend "$BACKEND" -m "$MODEL" "$@"
        '';
      };

      webChatApp = pkgs.writeShellApplication {
        name = "gemma4-web-chat";
        runtimeInputs = [ pkgs.python3 gemma4-ane ];
        text = ''
          MODEL="''${GEMMA4_MODEL:-models/gemma-4-E2B-it-Q4_0.gguf}"
          BACKEND="''${GEMMA4_BACKEND:-cpu}"
          if [ ! -f "$MODEL" ]; then
            echo "Missing model: $MODEL" >&2
            echo "Download it with: make download-model (or set GEMMA4_MODEL=/path/to/gemma-4-E2B-it-Q4_0.gguf)" >&2
            exit 1
          fi
          exec python3 "${gemma4-ane}/share/gemma4-ane/chat/server.py" \
            --bin "${gemma4-ane}/bin/gemma4-ane" \
            --model "$MODEL" \
            --backend "$BACKEND" \
            "$@"
        '';
      };
    in
    {
      packages.${system} = {
        default = gemma4-ane;
        gemma4-ane = gemma4-ane;
      };

      apps.${system} = {
        default = {
          type = "app";
          program = "${chatApp}/bin/gemma4-chat";
        };
        chat = {
          type = "app";
          program = "${chatApp}/bin/gemma4-chat";
        };
        web-chat = {
          type = "app";
          program = "${webChatApp}/bin/gemma4-web-chat";
        };
        bench = {
          type = "app";
          program = "${gemma4-ane}/bin/ane_bench";
        };
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [
          pkgs.gcc
          pkgs.gnumake
          pkgs.python3
          pkgs.curl
          pkgs.jq
        ];
        shellHook = ''
          echo "gemma4-ane-linux devShell ready (make -j4 | make chat | make web-chat)" >&2
        '';
      };
    };
}
