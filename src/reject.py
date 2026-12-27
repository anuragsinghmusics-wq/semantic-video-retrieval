"""Check whether the winning frame supports the subject independently of scene words."""
import re
import numpy as np
from src.retrieval import group_views_by_frame, l2_normalize

COLORS = 'red orange yellow green blue black white brown pink purple gray silver'.split()


def subject(text):
    s = re.sub(r'^(show|find|locate|search for)\s+', '', text.lower().strip().rstrip('.'))
    s = re.split(r'\bwearing\b', s)[-1].strip()
    return re.split(r'\s+(?:in|on|at|near|across|beside|behind|between|past|next to|parked|driving|riding|resting|standing|sitting|walking|as|after|before)\s+', s)[0]


def evidence(texts, answers, encoder, bundle):
    groups = group_views_by_frame(bundle.metadata['frames'])
    x = l2_normalize(bundle.embeddings)
    prompts, slices = [], []
    for t in texts:
        s = subject(t)
        variants = [s]
        color = re.search(r'\b('+'|'.join(COLORS)+r')\b',s)
        if color and ' or ' not in s:
            variants += [s[:color.start()]+c+s[color.end():] for c in COLORS if c!=color.group()]
        slices.append(slice(len(prompts),len(prompts)+len(variants)))
        prompts.extend('a photo of '+v for v in variants)
    vec = encoder.encode_texts(prompts, batch_size=16)
    result = []
    for hit, sl in zip(answers,slices):
        frame = min((g for g in groups if g['video_id']==hit['video_id']),
                    key=lambda g:abs(g['time_s']-hit['time_s']))
        rows = [r for _,r in frame['all_refs']]
        sim = vec[sl] @ x.T
        peak = sim[:,rows].max(axis=1)
        result.append(dict(id=hit['id'], subject_score=float(peak[0]),
                           deficit=float(sim[0].max()-peak[0]),
                           color_gap=float(peak.max()-peak[0])))
    return result


def decide(hit, check, threshold=0.04):
    if max(check["deficit"], check["color_gap"]) > threshold:
        return {"id": hit["id"], "status": "NOT_FOUND"}
    return hit
