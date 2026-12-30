<!-- Copyright (c) RISC OS Technologies 2026. All rights reserved. -->
<!-- SPDX-License-Identifier: CDDL-1.0 -->
# Iris 2.00 ARM32 video playback on A15Emulate

## VP9 regression

The original Mac viewer delivered the first two pictures of a 720p YouTube stream. The third request failed in GStreamer's FFmpeg buffer callback. Its log showed a second request for codec frame 1 after the first had already released that frame.

A VP9 packet can contain hidden references as well as a visible picture. The emulator now feeds profile 0 hidden pictures to VideoToolbox and reports zero output pictures for those calls. This keeps the GStreamer frame available for the visible picture. A show-existing-frame instruction still takes the display path.

To reproduce, run `python3 tests/view/check_vp9.py generate /tmp/altref.html` with FFmpeg and libvpx installed. Open the generated page as the home page in an isolated test guest, using `A15_VIDEO_TRACE=1` and `A15_JOBS_TRACE=1` on the viewer. Capture standard error and run `python3 tests/view/check_vp9.py check viewer.log`. The check expects one complete playback and hardware VP9 decoding.

The synthetic 640 × 360 clip reproduced the original failure after two pictures. The patched viewer delivered 150 visible frames, consumed 13 hidden pictures and presented 120 frames.

## 1080p measurements

The baseline signed macOS viewer used a 4 GiB guest with four MWC lanes. Both silent 30 fps sources were decoded by hardware and scaled to the browser's video rectangle. These figures count unique Metal presentation serials with positive presentation timestamps. The guest video callback counter stays at zero on this plane path. It cannot measure presented frames.

| Source | Frames delivered | Plane show requests | Metal presentations | Longest gap |
| --- | ---: | ---: | ---: | ---: |
| H.264, clean session | 300 | 261 | 260 | 333 ms |
| VP9, clean session | 600 | 565 | 564 | 333 ms |
| H.264, start delayed 15 s | 300 | 274 | 273 | 201 ms |
| VP9, start delayed 15 s | 600 | 571 | 570 | 569 ms |

Most of the difference between decoded and presented counts occurred before the guest requested presentation. The delayed tests still exhibited long gaps. The traces do not establish audio synchronisation, full-screen performance or smooth 1080p playback.

## Patched build

The signed viewer played a 20-second 1080p VP9 clip through Media Source Extensions with 64 KiB appends. It delivered all 600 pictures and recorded 573 Metal presentations in 20.05 seconds, approximately 28.5 fps. The longest gap was 382 ms.

On [NASA’s Perseverance video](https://www.youtube.com/watch?v=4czjS9h4Fpg), the diagnostic run displayed a moving 1280 × 720 VP9 stream. Metal recorded 151 presentations over 12.19 seconds. GStreamer logged 357 frame drops due to quality-of-service scheduling, and the guest sound driver reported an unavailable SWI. No confirmed audio playback.

The signed viewer with ordinary tracing delivered 1,306 pictures to the guest without a decoder failure. It handled 88 hidden references. The player time advanced but the guest issued no plane show requests during that test. A separate trial reached the YouTube consent dialog. Visible playback is intermittent. The four MWC lanes handled startup and page tasks. VideoToolbox decoded video and Metal presented frames when the guest submitted them.

After rejecting optional cookies and pressing Play on the fully rendered page, the signed viewer logged 497 delivered pictures and no plane show requests before the test ended. The signed build therefore fails the live YouTube playback check despite the VP9 decoding fix.

## Mac multicore candidate 34a32bb2

The ARM32 Iris plane now takes its initial cadence from negotiated video information. For this exact sink the viewer suppresses upstream lateness feedback while keeping clock sync and a bounded Metal queue. Use `A15_GUEST_QOS=1` to retain WebKit's original settings. Hold Option-V to reveal player controls under the plane.

On the diagnostic build with the new timing code, local 1080p VP9 and H.264 direct playback delivered 600 and 300 frames respectively. Metal reported 597 and 296 presentations. The longest gap in each was 153 ms. Presentation counts can include repeated content on resize.

On the signed candidate, the official embedded NASA player in Iris 2.00 selected 1280 × 720 VP9. Before a quality switch, 737 Metal presentations took 35.20 seconds with a longest gap of 1.063 seconds. The guest completed 433 startup blocks and logged 1,651 page batches during the run. At 426 × 240 VideoToolbox returned -12909, the original video plane remained allocated and the final picture was corrupt. The full watch page on an earlier diagnostic build had a 14.32 second interruption. These are different playback paths. Neither establishes smooth 1080p YouTube playback or working audio.

## Adaptive VP9 candidate 96ac2aa3

The decoder now reads the dimensions in a VP9 profile 0 keyframe before submitting it to VideoToolbox. The previous size in the guest codec context can be stale during a quality switch. After successful decode, the viewer updates the guest dimensions before buffer allocation so the plane can renegotiate. Set A15_TOGGLE_PLANE=1 to toggle the plane with Option-V while selecting quality.

The local resize regression in tests/view/check_resize.py delivered 600 of 600 frames through 720p → 240p → 1080p → 720p. Metal recorded 566 presentations.

The diagnostic viewer with the same decoder and extra mouse controls used the [direct YouTube watch page](https://www.youtube.com/watch?v=nr5Pj6GQL2o) in ARM32 Iris with MWC enabled. With WEBKIT_GST_VIDEO_DECODING_LIMIT set to 1920x1080@60 and 1080p selected manually, the stream and Metal plane changed from 1280 × 720 to 1920 × 1080 at 30 fps. The first 1080p segment recorded 917 presentations in 66.8 seconds, including one 300-frame ten-second interval and a 12.785-second gap. No decoder failure was logged. On reload the browser reported 118.53 seconds to load. The title and recommendation text appeared roughly four minutes after navigation, with thumbnail images still pending. The load event alone is insufficient to judge page readiness.

The temporary-session diagnostic repeated the direct page test with playback held. It recorded 151 successful 1080p deliveries with no Metal presentations before the viewer closed on the consent dialog. Median VideoToolbox submission time was 1.71 ms and the maximum was 14.90 ms. These figures include preroll. They cannot establish playback throughput. Run `python3 tests/view/playback_timing.py LOG` on a trace with A15_VIDEO_TRACE enabled to compare hardware submissions, guest deliveries and Metal presentations. Intervals include manual pauses and buffering.

In the Iris team's direct 720p run, Metal presentations 70 and 71 were 3.347 seconds apart. The corresponding gap between decoder submissions was 3.416 seconds. The 78 traced WebJobs in that interval accounted for 2.68 ms total. The maximum submission duration over 114 submissions was 3.27 ms. Investigate guest scheduling and packet delivery before changing the presentation queue. The trace does not distinguish JavaScript execution, buffering and other uninstrumented waits.

The longest 720p gap between presentations 93 and 94 was 10.965 seconds. The corresponding interval without a decoder submission lasted 11.172 seconds and included 208 WebJobs with 6.86 ms of combined recorded execution time.

## Direct watch page, ARM32 Iris 2.00

The opt-in YouTube Mobile launcher from the Iris project sets Iris$UserAgent to the iPhone Safari profile for the session. The normal YouTube watch URL redirects to the mobile watch page. This retains the original player, title, channel, comments area and recommendations. It affects other tabs opened in the same session. Close the emulator to return to normal launch settings. Use Option-V to see controls beneath the plane and choose Quality, then 1080p. Auto initially selected 240p.

On the testHD2 diagnostic viewer with 4 GiB RAM, MWC and Metal enabled, the mobile layout showed title and recommendations within about 50 seconds of launch, compared with over three minutes in the desktop trial. No repeated 8.78 MB copies were logged. After selection the decoder and plane both reported VP9 1920 × 1080 at 30 fps. During the first 60 seconds from the first positive HD Metal timestamp, 674 presentations were recorded (11.23/s). The longest gap was 9.95 seconds. The saved trace contains a 10.26-second decoder input gap and a maximum hardware submission time of 4.84 ms. Smooth playback and audio remain unverified.

The indirect branch experiment passed four JIT suites but retained the 13-second stall. The isolated cooperative lexer experiment triggered a task warning on the second yield. Neither experiment is included in the live mobile run or enabled in the production sources. Further scheduling work needs safe yield points in the ARM32 WebKit build.
