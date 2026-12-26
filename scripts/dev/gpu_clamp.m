// xcrun --sdk macosx clang -O2 -fobjc-arc -Wall -Wextra -framework Foundation -framework Metal -framework IOKit -lIOReport scripts/dev/gpu_clamp.m -o .deps/redmetal/redlite-gpu-clamp
//
// dev88: is the GPU of this Mac held back? A fixed GPU job for N seconds (16 MiB, no model) and what macOS's
// controllers did during it: the share of the time in each GPU performance state, the state the boost controller asked
// for, the states the thermal manager imposed, the power zone, the peak-power target (IOReport group "GPU Stats":
// GPUPH, BSTGPUPH, GPU_CLTM, PZRSDNCY, GPU_PPM), the fans (SMC keys, read only), the kernel's last thermal power budget
// (system log, when it holds one) and the ms of GPU time per job.
//
//   scripts/dev/gpu_job.sh .deps/redmetal/redlite-gpu-clamp [SECONDS] [--json]      (default 10 seconds)
//
// Exit 0: the GPU ran at what its boost controller asked; 1: more than one state below it (held back, by the thermal
// or the peak-power manager); 2: cannot tell (no Metal device, no channels, or the GPU was mostly off). IOReport and AppleSMC are private interfaces: a
// development tool, never part of a release. The trap it was written for: docs/WHAT_DID_NOT_WORK.md.
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

typedef struct IOReportSubscription *IOReportSubscriptionRef;
extern CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef, CFMutableDictionaryRef, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern int32_t IOReportStateGetCount(CFDictionaryRef);
extern int64_t IOReportStateGetResidency(CFDictionaryRef, int32_t);
extern CFStringRef IOReportStateGetNameForIndex(CFDictionaryRef, int32_t);

enum { MAX_STATES = 32 };
typedef struct {
    int found, n;
    char name[MAX_STATES][24];
    double share[MAX_STATES];
} channel;

static void read_channel(CFArrayRef items, const char *wanted, channel *out) {
    memset(out, 0, sizeof *out);
    for (CFIndex i = 0; items && i < CFArrayGetCount(items); i++) {
        CFDictionaryRef ch = CFArrayGetValueAtIndex(items, i);
        char name[64] = "";
        CFStringRef ref = IOReportChannelGetChannelName(ch);
        if (ref) CFStringGetCString(ref, name, sizeof name, kCFStringEncodingUTF8);
        if (strcmp(name, wanted) != 0) continue;
        const int32_t n = IOReportStateGetCount(ch);
        double total = 0;
        for (int32_t s = 0; s < n; s++) total += (double)IOReportStateGetResidency(ch, s);
        out->found = 1;
        out->n = n < MAX_STATES ? n : MAX_STATES;
        for (int32_t s = 0; s < out->n; s++) {
            CFStringRef st = IOReportStateGetNameForIndex(ch, s);
            if (st) CFStringGetCString(st, out->name[s], sizeof out->name[s], kCFStringEncodingUTF8);
            out->share[s] = total > 0 ? (double)IOReportStateGetResidency(ch, s) / total : 0;
        }
        return;
    }
}

// "P7" -> 7; anything else (OFF, NO_CLTM, a zone name) -> -1.
static int state_index(const char *name) {
    int k = 0;
    if (name[0] != 'P' || sscanf(name + 1, "%d", &k) != 1) return -1;
    return k;
}

// Mean P state over the time the channel spent in a P state; -1 when it spent none. *in_p: that share of the run.
static double mean_state(const channel *c, double *in_p) {
    double sum = 0, weight = 0;
    for (int s = 0; s < c->n; s++) {
        const int k = state_index(c->name[s]);
        if (k >= 0) { sum += c->share[s] * k; weight += c->share[s]; }
    }
    if (in_p) *in_p = weight;
    return weight > 0 ? sum / weight : -1;
}

static double share_of(const channel *c, const char *name) {
    for (int s = 0; s < c->n; s++) if (!strcmp(c->name[s], name)) return c->share[s];
    return 0;
}

static void states_text(const channel *c, char *out, size_t cap) {
    size_t used = 0;
    out[0] = 0;
    for (int s = 0; s < c->n && used + 40 < cap; s++)
        if (c->share[s] >= 0.01) used += (size_t)snprintf(out + used, cap - used, "%s%s %.0f%%", used ? " " : "", c->name[s], c->share[s] * 100);
    if (!used) snprintf(out, cap, "%s", c->found ? "none" : "no such channel");
}

// One float SMC key (fan speed, fan target), read only. -1 when the key cannot be read.
typedef struct { char major, minor, build, reserved[1]; UInt16 release; } smc_vers;
typedef struct { UInt16 version, length; UInt32 cpu, gpu, mem; } smc_plimit;
typedef struct { UInt32 size; UInt32 type; char attributes; } smc_info;
typedef struct { UInt32 key; smc_vers vers; smc_plimit plimit; smc_info info; char result, status, data8; UInt32 data32; char bytes[32]; } smc_msg;

static double smc_float(io_connect_t conn, const char *key) {
    smc_msg in, out;
    size_t n = sizeof out;
    memset(&in, 0, sizeof in);
    in.key = ((UInt32)key[0] << 24) | ((UInt32)key[1] << 16) | ((UInt32)key[2] << 8) | (UInt32)key[3];
    in.data8 = 9;   // key info
    if (IOConnectCallStructMethod(conn, 2, &in, sizeof in, &out, &n) != KERN_SUCCESS || out.result) return -1;
    if (out.info.size != 4 || out.info.type != (('f' << 24) | ('l' << 16) | ('t' << 8) | ' ')) return -1;
    in.info.size = 4;
    in.data8 = 5;   // read bytes
    n = sizeof out;
    if (IOConnectCallStructMethod(conn, 2, &in, sizeof in, &out, &n) != KERN_SUCCESS || out.result) return -1;
    float f;
    memcpy(&f, out.bytes, 4);
    return f;
}

// The kernel's last "Thermal Budget N" (mW) of the last seconds, in W; -1 when the log holds none (no limit is being
// set, or the message changed).
static double thermal_budget_w(void) {
    FILE *p = popen("/usr/bin/log show --last 8s --style compact --predicate 'process == \"kernel\" AND eventMessage CONTAINS \"Thermal Budget\"' 2>/dev/null", "r");
    if (!p) return -1;
    char line[1024];
    double last = -1;
    while (fgets(line, sizeof line, p)) {
        const char *at = strstr(line, "Thermal Budget ");
        if (at) last = atof(at + 15) / 1000.0;
    }
    pclose(p);
    return last;
}

int main(int argc, char **argv) { @autoreleasepool {
    double seconds = 10;
    int json = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else if (atof(argv[i]) > 0) seconds = atof(argv[i]);
        else { fprintf(stderr, "usage: redlite-gpu-clamp [SECONDS] [--json]\n"); return 2; }
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { fprintf(stderr, "no Metal device\n"); return 2; }
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "kernel void burn(device float *buf [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {\n"
                     "    uint i = gid.y * 2048 + gid.x; float x = buf[i];\n"
                     "    for (int k = 0; k < 4000; k++) x = fract(x * 1.6180339f + 0.3183099f);\n"
                     "    buf[i] = x; }\n";
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"burn"] : nil;
    id<MTLComputePipelineState> ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    id<MTLBuffer> buf = [dev newBufferWithLength:2048 * 2048 * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    if (!ps || !buf || !queue) { fprintf(stderr, "Metal setup failed: %s\n", err ? err.description.UTF8String : "no buffer"); return 2; }

    CFDictionaryRef channels = IOReportCopyChannelsInGroup(CFSTR("GPU Stats"), NULL, 0, 0, 0);
    CFMutableDictionaryRef desired = channels ? CFDictionaryCreateMutableCopy(NULL, 0, channels) : NULL, subbed = NULL;
    IOReportSubscriptionRef sub = desired ? IOReportCreateSubscription(NULL, desired, &subbed, 0, NULL) : NULL;
    CFDictionaryRef before = sub ? IOReportCreateSamples(sub, subbed, NULL) : NULL;

    const CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
    int buffers = 0;
    double gpu = 0, first = 0, last = 0;
    while (CFAbsoluteTimeGetCurrent() - t0 < seconds) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ps];
        [enc setBuffer:buf offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(128, 128, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "a GPU job failed\n"); return 2; }
        last = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (!buffers) first = last;
        gpu += last;
        buffers++;
    }
    const double wall = CFAbsoluteTimeGetCurrent() - t0;

    CFDictionaryRef after = sub ? IOReportCreateSamples(sub, subbed, NULL) : NULL;
    CFDictionaryRef delta = before && after ? IOReportCreateSamplesDelta(before, after, NULL) : NULL;
    CFArrayRef items = delta ? CFDictionaryGetValue(delta, CFSTR("IOReportChannels")) : NULL;
    channel got, asked, cltm, zone, ppm;
    read_channel(items, "GPUPH", &got);
    read_channel(items, "BSTGPUPH", &asked);
    read_channel(items, "GPU_CLTM", &cltm);
    read_channel(items, "PZRSDNCY", &zone);
    read_channel(items, "GPU_PPM", &ppm);

    double fan[2] = { -1, -1 }, target[2] = { -1, -1 };
    io_service_t smc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"));
    io_connect_t conn = 0;
    if (smc && IOServiceOpen(smc, mach_task_self(), 0, &conn) == KERN_SUCCESS) {
        fan[0] = smc_float(conn, "F0Ac"); target[0] = smc_float(conn, "F0Tg");
        fan[1] = smc_float(conn, "F1Ac"); target[1] = smc_float(conn, "F1Tg");
        IOServiceClose(conn);
    }
    const double budget = thermal_budget_w();

    double in_p = 0;
    const double got_mean = mean_state(&got, &in_p), asked_mean = mean_state(&asked, NULL);
    // Imposed by the thermal manager: every GPU_CLTM state but NO_CLTM. By the peak-power manager: below 100 %.
    double cltm_share = 0, ppm_share = 0;
    for (int s = 0; s < cltm.n; s++) if (state_index(cltm.name[s]) >= 0) cltm_share += cltm.share[s];
    for (int s = 0; s < ppm.n; s++) if (strcmp(ppm.name[s], "100%") != 0) ppm_share += ppm.share[s];
    // Held back: the GPU ran more than one state below what its boost controller asked for. (The thermal manager's
    // channel holds a state whenever its power zone is engaged, also one that costs nothing, so it names the cause and
    // does not decide.) Without the boost controller's channel: its power zone or a lowered peak-power target.
    const double slow_zone = share_of(&zone, "SLOWCLTM");
    const int below = asked_mean >= 0 ? got_mean < asked_mean - 1.0 : (ppm_share >= 0.5 || (cltm_share >= 0.5 && slow_zone >= 0.5));
    const char *verdict = "full", *why = "the GPU ran at what its controller asked";
    int code = 0;
    if (!got.found || in_p < 0.5) { verdict = "unknown"; why = "no GPU state channel, or the GPU was off for most of the run"; code = 2; }
    else if (below) {
        verdict = "limited"; code = 1;
        why = ppm_share >= 0.5 ? "the peak-power manager lowered the GPU's power target"
            : cltm_share >= 0.5 ? "the thermal manager's power zone set the GPU's state, below what its boost controller asked"
            : "the GPU ran below the state its boost controller asked for";
    }

    char got_text[512], asked_text[512], cltm_text[512], zone_text[512], ppm_text[512];
    states_text(&got, got_text, sizeof got_text);
    states_text(&asked, asked_text, sizeof asked_text);
    states_text(&cltm, cltm_text, sizeof cltm_text);
    states_text(&zone, zone_text, sizeof zone_text);
    states_text(&ppm, ppm_text, sizeof ppm_text);
    if (json) {
        printf("{\"verdict\":\"%s\",\"seconds\":%.1f,\"buffers\":%d,\"gpu_ms\":%.2f,\"gpu_ms_first\":%.2f,\"gpu_ms_last\":%.2f,"
               "\"mean_state\":%.2f,\"asked_state\":%.2f,\"off_share\":%.3f,\"thermal_share\":%.3f,\"zone_slow_thermal_share\":%.3f,"
               "\"peak_power_share\":%.3f,\"fan_rpm\":[%.0f,%.0f],\"fan_target_rpm\":[%.0f,%.0f],\"thermal_budget_w\":%.1f}\n",
               verdict, wall, buffers, buffers ? gpu / buffers : 0, first, last, got_mean, asked_mean, share_of(&got, "OFF"), cltm_share,
               slow_zone, ppm_share, fan[0], fan[1], target[0], target[1], budget);
    } else {
        printf("gpu job: %d buffers in %.1f s, %.2f ms of GPU time each (first %.2f, last %.2f)\n", buffers, wall, buffers ? gpu / buffers : 0, first, last);
        printf("gpu states: %s (mean P%.1f)\n", got_text, got_mean);
        printf("asked by the boost controller: %s\n", asked_text);
        printf("set by the thermal manager's power zone: %s\n", cltm_text);
        printf("power zone: %s\n", zone_text);
        printf("peak-power target: %s\n", ppm_text);
        if (fan[0] >= 0) printf("fans: %.0f and %.0f rpm (targets %.0f and %.0f)\n", fan[0], fan[1], target[0], target[1]);
        if (budget >= 0) printf("thermal power budget: %.1f W\n", budget);
        printf("verdict: %s (%s)\n", verdict, why);
    }
    return code;
} }
