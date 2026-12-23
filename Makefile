CC      := gcc
CFLAGS  := -O3 -march=armv8.5-a+fp16+dotprod -mtune=apple-m1 -Wall -Wextra -Iinclude
LDFLAGS := -lpthread -lm

CORE_SRCS := src/ane_h13.c src/gguf.c src/tokenizer.c src/gemma4_ane.c src/ane_hwx_replay.c

.PHONY: all clean download-model chat web-chat

all: build/gemma4-ane build/ane_bench build/gguf_inspect build/ane_hwx_run build/libLiteRtCoreAiLinux.so build/test_litert_shim

chat: build/gemma4-ane
	./build/gemma4-ane --chat --backend cpu -m models/gemma-4-E2B-it-Q4_0.gguf

web-chat: build/gemma4-ane
	python3 chat/server.py --bin build/gemma4-ane --model models/gemma-4-E2B-it-Q4_0.gguf --backend cpu

download-model:
	mkdir -p models
	curl -L -C - --progress-bar -o models/gemma-4-E2B-it-Q4_0.gguf \
		"https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_0.gguf"

build:
	mkdir -p build

build/gemma4-ane: $(CORE_SRCS) src/main.c | build
	$(CC) $(CFLAGS) $(CORE_SRCS) src/main.c -o $@ $(LDFLAGS)

build/ane_bench: src/ane_h13.c src/ane_bench.c | build
	$(CC) $(CFLAGS) src/ane_h13.c src/ane_bench.c -o $@ $(LDFLAGS)

build/gguf_inspect: src/gguf.c src/gguf_inspect.c | build
	$(CC) $(CFLAGS) src/gguf.c src/gguf_inspect.c -o $@ $(LDFLAGS)

build/ane_hwx_run: src/ane_hwx_replay.c src/ane_hwx_run.c | build
	$(CC) $(CFLAGS) src/ane_hwx_replay.c src/ane_hwx_run.c -o $@ $(LDFLAGS)

build/libLiteRtCoreAiLinux.so: $(CORE_SRCS) src/litert_coreai_linux.c | build
	$(CC) $(CFLAGS) -fPIC -shared $(CORE_SRCS) src/litert_coreai_linux.c -o $@ $(LDFLAGS)

build/test_litert_shim: build/libLiteRtCoreAiLinux.so src/test_litert_shim.c | build
	$(CC) $(CFLAGS) src/test_litert_shim.c -Lbuild -Wl,-rpath,'$$ORIGIN' -lLiteRtCoreAiLinux -o $@ $(LDFLAGS)

clean:
	rm -rf build
