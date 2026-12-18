/* dev86: energy used by this Mac's SoC over an interval, without root.
 *
 *   cc -O2 -o .deps/redmetal/redlite-energy scripts/dev/energy.c -framework CoreFoundation -lIOReport
 *   redlite-energy --seconds 5              one sample of 5 seconds
 *   redlite-energy --until-stdin-closes     from now until stdin reaches end of file
 *
 * Prints one JSON line: {"seconds":..,"gpu_j":..,"cpu_j":..,"other_j":..,"total_j":..,"watts":..,"cpu_live":0|1}.
 * The numbers are the "Energy Model" counters of IOReport (the ones powermetrics reads). They cover the whole
 * machine, not one process, and not the display, the SSD or the power supply's loss.
 *
 * Measured on macOS 27.0.1 (M4 Max): without root only "GPU Energy" moves; the CPU, DRAM and other counters stay
 * frozen at one value ("cpu_live":0), so total_j is then the GPU alone. That is still the part a Metal runtime
 * drives, and it compares files and settings on one machine; it is not the machine's power draw.
 * IOReport is a private framework: a development tool, not shipped.
 */
#include <CoreFoundation/CoreFoundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <mach/mach_time.h>

typedef struct IOReportSubscription *IOReportSubscriptionRef;
extern CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef group, CFStringRef subgroup, uint64_t a, uint64_t b, uint64_t c);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *a, CFMutableDictionaryRef desired, CFMutableDictionaryRef *subbed,
                                                          uint64_t channel_id, CFTypeRef b);
extern CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef sub, CFMutableDictionaryRef subbed, CFTypeRef a);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef channel);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef channel);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef channel, int32_t idx);

static double now_seconds(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e9;
}

int main(int argc, char **argv) {
    double seconds = 1.0;
    int until_eof = 0, list = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--seconds") && i + 1 < argc) seconds = atof(argv[++i]);
        else if (!strcmp(argv[i], "--until-stdin-closes")) until_eof = 1;
        else if (!strcmp(argv[i], "--list")) list = 1;
        else { fprintf(stderr, "usage: %s [--seconds S | --until-stdin-closes] [--list]\n", argv[0]); return 2; }
    }
    CFDictionaryRef channels = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0);
    if (!channels) { fprintf(stderr, "no Energy Model channels on this machine\n"); return 1; }
    CFMutableDictionaryRef desired = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, channels);
    CFMutableDictionaryRef subbed = NULL;
    IOReportSubscriptionRef sub = IOReportCreateSubscription(NULL, desired, &subbed, 0, NULL);
    if (!sub) { fprintf(stderr, "IOReport subscription failed\n"); return 1; }

    CFDictionaryRef a = IOReportCreateSamples(sub, subbed, NULL);
    double t0 = now_seconds();
    if (until_eof) { char buf[256]; while (read(0, buf, sizeof buf) > 0) {} }
    else usleep((useconds_t)(seconds * 1e6));
    CFDictionaryRef b = IOReportCreateSamples(sub, subbed, NULL);
    double elapsed = now_seconds() - t0;
    if (!a || !b) { fprintf(stderr, "IOReport sample failed\n"); return 1; }
    /* The difference is taken here, channel by channel: on macOS 27 IOReportCreateSamplesDelta returns zero for the
     * mJ channels (the absolute counters are right). */
    CFArrayRef ia = CFDictionaryGetValue(a, CFSTR("IOReportChannels")), ib = CFDictionaryGetValue(b, CFSTR("IOReportChannels"));
    if (!ia || !ib || CFArrayGetCount(ia) != CFArrayGetCount(ib)) { fprintf(stderr, "IOReport samples do not match\n"); return 1; }

    double cpu = 0, gpu = 0, other = 0;
    for (CFIndex i = 0; i < CFArrayGetCount(ib); i++) {
        CFDictionaryRef ch = CFArrayGetValueAtIndex(ib, i), ch0 = CFArrayGetValueAtIndex(ia, i);
        CFStringRef name_ref = IOReportChannelGetChannelName(ch), unit_ref = IOReportChannelGetUnitLabel(ch);
        char name[128] = "", unit[32] = "";
        if (name_ref) CFStringGetCString(name_ref, name, sizeof name, kCFStringEncodingUTF8);
        if (unit_ref) CFStringGetCString(unit_ref, unit, sizeof unit, kCFStringEncodingUTF8);
        double scale = strstr(unit, "nJ") ? 1e-9 : strstr(unit, "uJ") ? 1e-6 : strstr(unit, "mJ") ? 1e-3 : 0.0;
        if (scale == 0.0) continue;                               /* not an energy counter */
        double joules = (double)(IOReportSimpleGetIntegerValue(ch, 0) - IOReportSimpleGetIntegerValue(ch0, 0)) * scale;
        if (list && joules != 0.0) fprintf(stderr, "%-28s %12.4f J (%s)\n", name, joules, unit);
        /* "CPU Energy" and "GPU Energy" are the totals; the per-core and per-cluster channels repeat them */
        if (!strcmp(name, "CPU Energy")) cpu += joules;
        else if (!strcmp(name, "GPU Energy")) gpu += joules;
        else if (!strcmp(name, "DRAM") || !strcmp(name, "DCS") || !strcmp(name, "AMCC") || !strcmp(name, "ANE") ||
                 !strcmp(name, "ISP") || !strcmp(name, "AVE") || !strcmp(name, "MSR") || !strcmp(name, "AFR") ||
                 !strcmp(name, "DISP") || !strcmp(name, "DISPEXT") || !strcmp(name, "GPU SRAM")) other += joules;
    }
    double total = cpu + gpu + other;
    printf("{\"seconds\":%.3f,\"gpu_j\":%.3f,\"cpu_j\":%.3f,\"other_j\":%.3f,\"total_j\":%.3f,\"watts\":%.2f,\"cpu_live\":%d}\n",
           elapsed, gpu, cpu, other, total, elapsed > 0 ? total / elapsed : 0.0, cpu > 0.0);
    return 0;
}
