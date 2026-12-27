# Semantic video retrieval · Stage 4

[Report](REPORT.md) · [All answers](answers.json) · [Measurements](measurements/) · [AI log](AGENT_LOG.md)

Use Python 3.12, install dependencies with `python -m pip install -r requirements.txt`, and allow the initial SigLIP model download. Supply the video directory and query JSON externally. Keep video files and the generated index private. The supplied MEVA clips are credited to Kitware Inc. and IARPA under CC BY 4.0 per the packet.

```sh
python main.py index --videos ../videos --out index --device cpu --threads 4 --metrics-out build.json
python main.py search --index index --queries ../all_public.json --out answers.json --device cpu --threads 2 --benchmark-repeats 3 --metrics-out final.json --diagnostics-out trace.json
```

To reproduce the baseline run search in a fresh process adding `--no-text-cache` and changing the output paths. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=2 for search. The benchmark accepts any nonempty list of unique string IDs and text fields. Use local model paths consistently from the same working directory when offline. The default uses google/siglip-base-patch16-224. A cached model still needs its tokenizer and processor files.

Run `python -m unittest discover -s tests -v`. Search defaults to temporal retrieval. Explicit `--verifier vlm` and `--verifier none` select historical Stage 3 search without temporal processing and use its older ranking benchmark. For motion checks keep the default previews enabled. Earlier outputs under outputs/ are historical. The current submission is answers.json at repository root.
