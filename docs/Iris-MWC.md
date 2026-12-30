<!-- Copyright (c) RISC OS Technologies 2026. All rights reserved. -->
<!-- SPDX-License-Identifier: CDDL-1.0 -->
# Checking Iris 2.00 page workers on macOS

The separately installed ARM32 engine is prelinked. A15Emulate recognises specific routines in the running guest and checks the instructions and memory layout before dispatching work. Other engine builds and unsupported rectangles can fall back to normal guest execution. The worker pool runs up to four host threads. macOS controls physical core assignment.

## Reproduce the comparison

Use the same test desktop and NVRAM for each run, with a fresh browser cache. Keep the default Iris Metal launcher and Iris$A15Jobs enabled. Run the viewer executable directly with the same ROM, RAM and HostFS arguments each time. Set the environment before starting the process.

| Environment | Effect |
| --- | --- |
| `A15_JOBS_TRACE=1` | Print completed worker batches to standard error |
| `A15_NO_WEB_JOBS=1` | Keep startup jobs and skip the new page workers |
| `A15_NO_JOBS=1` | Disable both startup and page workers |

Unset both disable switches for the normal run. Open [RISCOSbits](https://www.riscosbits.co.uk/) and record the load time in the Iris status bar. This timer does not measure emulator boot or browser startup. Repeat in reverse order to reduce the effect of network variation.

Count `A15Jobs` and `WebJobs` separately. The 433 startup blocks alone tell you nothing about page processing. Each WebJobs line is one dispatch, including its lane count and elapsed host microseconds. A single image can trigger several dispatches. Buffer work can come from any part of the Iris runtime and does not measure HTTP throughput. Brief bursts can finish between !Cores updates.

## Correctness checks

The signed candidate passed Check and CheckC in Utilities/A15Jobs, including the BASIC and C examples. The pool test in tests/arm/test_a15_pool.cpp exercises 10,000 changes of worker batch, checking lane identity, completion and exactly-once execution. Nine local RISCOSbits WebP samples produced the same Canvas RGBA checksums as Titanium QEMU. These checks cover the sampled images only.

## RISCOSbits results

Times in seconds as reported by Iris. Both comparisons used a private 4 GiB guest and cleared its WWW cache between launches.

| Viewer and configuration | Run 1 | Run 2 | Mean |
| --- | ---: | ---: | ---: |
| Profiling build, startup workers only | 6.69 | 7.91 | 7.30 |
| Profiling build, startup and page workers | 6.03 | 6.89 | 6.46 |
| Signed release build, all workers off | 6.61 | 7.84 | 7.23 |
| Signed release build, startup and page workers | 7.30 | 8.50 | 7.90 |

The profiling comparison used off/on/on/off order for page workers. The signed comparison used on/on/off/off after exclusion of a control overlapping the end of a C test. An additional signed acceptance run took 7.38 s. Live site variability and the small sample prevent a conclusion about overall speedup.

In the two signed comparison runs with MWC enabled, the trace showed 31 and 32 WebP output batches, 524 and 540 Skia fills, 48 and 52 buffer fills and 2 and 8 buffer copies. The first WebP batch finished 3.83 and 3.52 seconds after the first tracked fill. All page batches together took about 90 and 128 milliseconds respectively inside dispatch and join. These times exclude memory staging and the rest of WebKit. There were no worker batches in the disabled runs.

## M2 Pro desktop and worker tests

The 10-core Mac ran the graphics suite in three configurations twice each. All six runs passed 326 checks including full-page byte comparisons, padded rows and clipping. These times in microseconds are specific to the operations tested.

| Operation | Previous staging path | Direct serial | Automatic host lanes |
| --- | ---: | ---: | ---: |
| 1920 × 1080 RGBX page | 809, 630 | 194, 300 | 172, 176 |
| Unchanged screen scan, 1,078 rows | 272, 261 | 251, 268 | 132, 149 |
| Clipped 523 × 397 source | 66, 63 | 24, 29 | 27, 30 |

The automatic path uses one lane below 2 MiB, two from 2 MiB and four from 4 MiB when there are enough independent rows. The large page comparison combines the effect of removing a temporary copy with parallel work. The scan test measures memory comparison, excluding GPU presentation.

Both cold and cached worker runs passed the guest BASIC and C tests and their examples. The 200 tiny C jobs averaged 500 µs each cold and 150 µs with reuse. The long C job took 0.35 s cold and 0.38 s cached on four workers. Its main CPU times were 1.18 s and 1.20 s respectively. All returned B5C456E4. These are individual runs and apply to cooperating jobs only.
