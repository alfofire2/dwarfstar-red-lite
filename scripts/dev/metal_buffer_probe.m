// xcrun --sdk macosx clang -O2 -fobjc-arc -Wall -Wextra -framework Foundation -framework Metal scripts/dev/metal_buffer_probe.m -o "$DEV88_OUT/C0/metal_buffer_probe"
//
// dev88: what a shared Metal buffer costs: process footprint, copy times, release, default math mode.
// One optional argument, the buffer size in MiB (default 1024). Every _mib value is the process footprint
// minus the footprint before the first allocation. Results: docs/REDLITE_DEV88_MEMORY.md.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <libproc.h>
#include <time.h>
#include <unistd.h>

static double footprint(void) {
    struct rusage_info_v4 ri;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&ri) != 0) { perror("proc_pid_rusage"); exit(1); }
    return (double)ri.ri_phys_footprint;
}

static double now_ms(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }

static id<MTLBuffer> new_buffer(id<MTLDevice> dev, size_t size) {
    id<MTLBuffer> b = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
    if (!b) { fprintf(stderr, "no buffer of %zu bytes\n", size); exit(1); }
    return b;
}

static void finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "command buffer failed: %s\n", cb.error.localizedDescription.UTF8String);
        exit(1);
    }
}

static void fill(id<MTLCommandQueue> q, id<MTLComputePipelineState> ps, id<MTLBuffer> b, size_t words) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:ps];
    [e setBuffer:b offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(words, 1, 1) threadsPerThreadgroup:MTLSizeMake(ps.maxTotalThreadsPerThreadgroup, 1, 1)];
    [e endEncoding];
    finish(cb);
}

static double blit_ms(id<MTLCommandQueue> q, id<MTLBuffer> from, id<MTLBuffer> to, size_t size) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    [e copyFromBuffer:from sourceOffset:0 toBuffer:to destinationOffset:0 size:size];
    [e endEncoding];
    double t = now_ms();
    finish(cb);
    return now_ms() - t;
}

int main(int argc, char **argv) {
    long mib = argc > 1 ? atol(argv[1]) : 1024;
    if (mib < 1) { fprintf(stderr, "usage: metal_buffer_probe [MiB]\n"); return 2; }
    size_t size = (size_t)mib << 20;

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLComputePipelineState> ps = nil;
    id<MTLBuffer> a = nil, b = nil, c = nil;
    double base = 0;
#define MIB() ((footprint() - base) / 1048576.0)

    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal device\n"); return 1; }
        MTLCompileOptions *opt = [MTLCompileOptions new];
        long math = -1;
        if (@available(macOS 15.0, *)) math = (long)opt.mathMode;
        printf("device=%s\n", dev.name.UTF8String);
        printf("os=%s\n", NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
        printf("size_mib=%ld\n", mib);
        printf("math_mode=%ld\n", math);
        printf("recommended_gib=%.1f\n", (double)dev.recommendedMaxWorkingSetSize / 1073741824.0);
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:
            @"kernel void fill(device uint *p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i] = i; }"
            options:opt error:&err];
        id<MTLFunction> fn = [lib newFunctionWithName:@"fill"];
        if (fn) ps = [dev newComputePipelineStateWithFunction:fn error:&err];
        q = [dev newCommandQueue];
        if (!ps || !q) { fprintf(stderr, "no pipeline: %s\n", err.localizedDescription.UTF8String); return 1; }
    }
    base = footprint();
    @autoreleasepool { a = new_buffer(dev, size); printf("alloc_mib=%.0f\n", MIB()); }
    @autoreleasepool { fill(q, ps, a, 4096); printf("gpu16k_mib=%.0f\n", MIB()); }
    @autoreleasepool { fill(q, ps, a, size / 4); printf("gpu_all_mib=%.0f\n", MIB()); }
    @autoreleasepool {
        b = new_buffer(dev, size);
        double t = now_ms();
        memcpy(b.contents, a.contents, size);
        t = now_ms() - t;
        printf("memcpy_fresh_ms=%.1f\nmemcpy_fresh_mib=%.0f\n", t, MIB());
    }
    @autoreleasepool {
        double t = now_ms();
        memcpy(b.contents, a.contents, size);
        printf("memcpy_again_ms=%.1f\n", now_ms() - t);
    }
    @autoreleasepool {
        c = new_buffer(dev, size);
        double t = blit_ms(q, a, c, size);
        printf("blit_fresh_ms=%.1f\nblit_fresh_mib=%.0f\n", t, MIB());
    }
    @autoreleasepool { printf("blit_again_ms=%.1f\n", blit_ms(q, a, c, size)); }
    @autoreleasepool { a = nil; b = nil; c = nil; }
    printf("release_now_mib=%.0f\n", MIB());
    usleep(100000);
    printf("release_100ms_mib=%.0f\n", MIB());
    usleep(900000);
    printf("release_1s_mib=%.0f\n", MIB());
    return 0;
}
