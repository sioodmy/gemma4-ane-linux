#import <Foundation/Foundation.h>

#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <unistd.h>

// Minimal macOS wrapper around Apple's private ANECompiler.framework ANECCompile().
// Compiles a coremlcompiler `.mlmodelc` directory (containing model.mil + weights.bin)
// directly into an H13G (Apple M1) `model.hwx` binary + `status.json`.
//
// Loaded via dlopen so it builds on any macOS / Xcode SDK without private TBD stubs:
//   clang++ -O2 -std=c++17 -fobjc-arc ane_compile_hwx.mm -framework Foundation -o ane_compile_hwx

typedef unsigned int ANECStatus;
typedef int (*ANECCompileFn)(NSDictionary *options, NSDictionary *flags,
                             void (^callback)(ANECStatus, NSDictionary *));

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 3 || argc > 4) {
      std::fprintf(stderr, "usage: %s CAPTURE_DIR OUTPUT_DIR [TARGET_ARCH=h13]\n",
                   argv[0]);
      return 2;
    }

    void *lib = dlopen(
        "/System/Library/PrivateFrameworks/ANECompiler.framework/ANECompiler",
        RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
      std::fprintf(stderr, "dlopen(ANECompiler) failed: %s\n", dlerror());
      return 2;
    }
    ANECCompileFn anecCompile =
        reinterpret_cast<ANECCompileFn>(dlsym(lib, "ANECCompile"));
    if (!anecCompile) {
      std::fprintf(stderr, "dlsym(ANECCompile) failed: %s\n", dlerror());
      return 2;
    }

    NSFileManager *files = NSFileManager.defaultManager;
    NSString *capture = [[NSString stringWithUTF8String:argv[1]]
        stringByStandardizingPath];
    NSString *output = [[NSString stringWithUTF8String:argv[2]]
        stringByStandardizingPath];
    NSString *architecture = argc == 4
        ? [NSString stringWithUTF8String:argv[3]]
        : @"h13";

    NSString *mil = [capture stringByAppendingPathComponent:@"model.mil"];
    NSString *weights = [capture stringByAppendingPathComponent:@"weights.bin"];
    if (![files isReadableFileAtPath:mil]) {
      std::fprintf(stderr, "capture missing readable model.mil: %s\n",
                   mil.UTF8String);
      return 2;
    }
    if (![files isReadableFileAtPath:weights]) {
      std::fprintf(stderr, "capture missing readable weights.bin: %s\n",
                   weights.UTF8String);
      return 2;
    }

    NSError *dirErr = nil;
    if (![files createDirectoryAtPath:output
          withIntermediateDirectories:YES
                           attributes:nil
                                error:&dirErr]) {
      std::fprintf(stderr, "cannot create output dir: %s\n",
                   dirErr.localizedDescription.UTF8String);
      return 2;
    }

    if (![capture hasSuffix:@"/"]) capture = [capture stringByAppendingString:@"/"];
    if (![output hasSuffix:@"/"]) output = [output stringByAppendingString:@"/"];

    NSDictionary *network = @{
      @"NetworkSourceFileName": @"model.mil",
      @"NetworkSourcePath": capture,
    };
    NSDictionary *options = @{
      @"InputNetworks": @[network],
      @"OutputFilePath": output,
      @"OutputFileName": @"model.hwx",
    };
    NSDictionary *flags = @{
      @"TargetArchitecture": architecture,
    };

    __block ANECStatus callbackStatus = 0;
    __block bool callbackCalled = false;
    int result = anecCompile(options, flags,
        ^(ANECStatus status, NSDictionary *info) {
          callbackCalled = true;
          callbackStatus = status;
          std::fprintf(stderr, "ANECCompile callback_status=%u info=%s\n",
                       status, info ? info.description.UTF8String : "(null)");
          std::fflush(stderr);
        });
    std::printf("ANECCompile=%d callback_status=%u\n", result, callbackStatus);
    std::fflush(stdout);
    if (result != 0 || (callbackCalled && callbackStatus != 0)) {
      return 1;
    }

    NSString *artifact = [output stringByAppendingPathComponent:@"model.hwx"];
    for (int attempt = 0; attempt < 1800; ++attempt) {
      NSDictionary *attrs = [files attributesOfItemAtPath:artifact error:nil];
      if ([attrs fileSize] > 0) {
        return 0;
      }
      usleep(100000);
    }

    NSArray<NSString *> *contents =
        [files contentsOfDirectoryAtPath:output error:nil];
    std::fprintf(stderr,
                 "ANECCompile did not create model.hwx within 180s; output dir: %s\n",
                 contents ? contents.description.UTF8String : "(empty)");
    return 1;
  }
}
