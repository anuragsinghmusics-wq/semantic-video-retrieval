# Repeated search and event order

I used SigLIP B/16 at 224 pixels, one full view and six overlapping tiles each second. The default path averages whole-frame and best-tile cosine. Scores in answers.json are the original fused similarity at the selected time, not calibrated probabilities. IDs only identify outputs.

For before/after requests I parse the reference separately, find its peak in the selected video and constrain candidates to the requested side. Conjunctions impose multiple bounds. For disappearance I also suppress strong residual evidence. A peak approximates event timing and cannot guarantee the first or last appearance. The video choice can still be wrong.

For motion, the best view supplies a 160-pixel square crop sequence from 640-wide JPEGs. Lower versus upper dark area estimates bending. Getting up uses the first strong change after relative stability. Reaches use moving foreground near the crop centre. These cues assume a fixed camera and can mistake unrelated movement for the requested action. No identity tracking is performed.

I replaced default SmolVLM verification with lighter subject and color checks on eligible descriptive queries. Reject when the subject scores over 0.055 better elsewhere, a white alternative wins by over 0.04, or the requested colored subject has negative cosine. Generic subjects and ordered requests can bypass these checks. This can miss globally absent objects. Public examples informed the heuristics, so the results are development observations. The timing comparison below isolates caching within Stage 4.

## Two errors found by inspecting the sequence

- Q23, V4 at 15 s. The initial match showed a standing customer before the bend. Dark area shifted down around 30 s. The order constraint and preference for nearby recovered posture selected 36 s, with the bag back on the shoulder.
- Q19, V4 at 44 s. The customer was near the snack table but had yet to extend an arm. At 51 s the reach is visible. The foreground check uses a small central region and could miss an off-centre hand.

## Measurement protocol

The shared index has 240 frames, 1,680 views and 945 unique FP16 vectors, totalling 10,962,639 bytes including previews. The saved four-thread CPU vector build recorded 313.01 s including feature extraction. A separate preview pass took 124.92 s including a second decode, about 437.93 s combined. These are component timings from two passes, not a fresh single-pass CLI timing. The CLI normally writes previews during indexing. Build details are in measurements/build.json.

Both fresh search processes used the same cloud CPU, two PyTorch threads, identical model files, index, resolution and 24 queries in packet order. Cold time starts at search entry after imports and includes local model and index loading through the first answer. One full warm-up precedes three passes timed individually (72 observations per variant), including ranking, motion and verification. Both cache four decoded crop sequences. Only the final version caches up to 128 text embedding batches in memory. Neither caches answers. First-time queries still pay encoding cost.

|Text cache|Cold to first (s)|Warm median (ms)|Warm p95 (ms)|
|---|---:|---:|---:|
|Off|2.411|1191.996|2817.655|
|On|4.140|3.314|110.727|

All 24 answer records matched exactly. All 72 measured repeats hit the cache. This measures exact repeats on a shared CPU. Load varied and the speedup does not apply to new text. Q10 at V3 51 s remains doubtful because the red shirt is behind the left side of the chairs. The four new outputs were V2 51 s, V2 18 s, V4 36 s and V3 53 s in order.
