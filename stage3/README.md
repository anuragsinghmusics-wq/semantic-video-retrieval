# Stage 3 — When to return no match

[Baseline](baseline.json) · [Updated answers](answers.json) · [Evidence scores](checks.json)

Manual presence labels across V1–V4 give 16/20 correct decisions before rejection and 18/20 after. The nine calibration cases rose from 6/9 to 9/9. On the other eleven, decisions **fell from 10/11 to 9/11**. We rejected the only held-out negative but also lost two real matches. This small split tests the rule on familiar videos and cannot establish generalization. Presence counts include wrong timestamps.

## Calibration

A score cutoff fails on the real backpack (0.0103) and absent yellow bus (0.1002). Keep the original winner and extract a short subject phrase, preferring what follows “wearing” and cutting at common scene or action words. Encode “a photo of” plus the subject. Measure the best cosine over all indexed views minus the best at the winning frame. Also try replacing the first recognized color with each alternative in the palette unless the phrase contains “or”. Measure how much the best variant improves on the original at that frame, with a floor of zero.

Reject if either gap exceeds 0.04. On Q01/02/04/06/08/09 the largest gap was about 0.029. On absent Q14/16/18 the smallest was 0.0534. Round their midpoint to two decimals and freeze before evaluation. No query IDs enter the decision. A uniformly weak subject can still pass. Different tiles may supply the best evidence for different colors.

## Visual review

Kept means the baseline frame and score are unchanged. C marks calibration, E marks evaluation.

|ID|Split|Baseline|Updated|Observation|
|---|---|---|---|---|
|Q01|C|V1 15s|Kept|Waiting room with rows of benches|
|Q02|C|V2 17s|Kept|White bus in foreground|
|Q03|E|V2 34s|Kept|Cyclist between cars|
|Q04|C|V1 10s|Kept|Person on pink bench near window|
|Q05|E|V2 50s|Kept|Pedestrian visible, order unchecked by model|
|Q06|C|V1 1s|Kept|Partly obscured backpack on bench|
|Q07|E|V2 43s|Kept|Red hydrant on grass|
|Q08|C|V3 13s|Kept|Drink dispensers by bleachers|
|Q09|C|V4 44s|Kept|Snack packets on table|
|Q10|E|V3 51s|NOT_FOUND|Lost red shirt near gym chairs, subject reduced to a person|
|Q11|E|V1 11s|Kept|Wrong room for bending over bag|
|Q12|E|V3 40s|Kept|Approaching drinks, reach unclear|
|Q13|E|V4 0s|Kept|Seated before rising|
|Q14|C|V3 46s|NOT_FOUND|No cyclist in gym|
|Q15|E|V1 12s|Kept|Slim sign beside pale wall|
|Q16|C|V2 16s|NOT_FOUND|White bus instead of yellow school bus|
|Q17|E|V1 11s|NOT_FOUND|Lost handbag beside seated person, prompt focused on clothing|
|Q18|C|V4 58s|NOT_FOUND|No yellow motorcycle helmet|
|Q19|E|V4 44s|Kept|Sunglasses visible, reach unclear at 44s, exchange later|
|Q20|E|V1 21s|NOT_FOUND|No red bicycle beside pink bench|

## Agent log and reproduction

Codex rebuilt the Stage 2 index at 8a9d5f7 using the local SigLIP B/16 224 weights, four CPU threads and adaptive reuse (945 unique views from 1,680). Saved baseline before edits, reviewed local frames, calibrated the rule, added src/reject.py and integrated it after ranking. Ran all 20 again, checked accepted records for exact equality and tested output shape and threshold boundaries. No video frames included.

Use the root setup and indexing instructions with V1–V4. Combine the three query sets in ID order. Run the following once on the frozen revision and again on this revision with separate output paths.

```sh
OPENBLAS_NUM_THREADS=1 python main.py search --index ../si --queries ../twenty.json --out answers.json --diagnostics-out diagnostics.json --threads 4
python -m unittest discover -s tests -p test_stage3.py
```

The measured 20-query search portion increased from 4.00 s to 21.67 s with extra prompt encoding. Index unchanged. The optional repeated ranking benchmark excludes rejection.
