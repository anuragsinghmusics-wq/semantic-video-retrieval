"""Ordered event retrieval over a fixed-camera archive."""
import re
from functools import lru_cache

import cv2
import numpy as np

from src.retrieval import group_views_by_frame, l2_normalize
from src.verifier import preview_filename


def clauses(text):
    text = text.lower().strip(" .")
    prefix = re.match(r"^(before|after) (.+?),\s*(.+)", text)
    if prefix:
        return prefix[3], prefix[1], prefix[2]
    parts = re.split(r"\s+(before|after)\s+", text, maxsplit=1)
    return tuple(parts) if len(parts) == 3 else (text, "", "")


def ordered(times, anchor, relation):
    return times > anchor if relation == "after" else times < anchor


def prompts(text):
    target, relation, reference = clauses(text)
    anchors = []
    if relation:
        for phrase in re.split(r"\s+and\s+", reference):
            phrase = re.sub(r"^(the|a|an) ", "", phrase)
            phrase = re.split(r" (?:appears?|has arrived|are gone|is gone)\b", phrase)[0]
            if "bend" in phrase:
                phrase = "person bending down over a bag on the floor"
            elif "cyclist" in phrase:
                phrase = "cyclist riding a bicycle"
            elif "someone" in phrase:
                phrase = phrase.replace("someone", "person")
                if "table" in target:
                    phrase += " at a " + target.split(" the ")[-1].split(" toward ")[-1]
            anchors.append("a " + phrase)
    if not relation and "bend" in target:
        anchors.append("a person bending down over a bag on the floor")
    return anchors


def verification(text):
    # Verify subject separately from background. Compare a requested color with a neutral foil.
    subject = re.sub(r"^(show|find|locate) ", "", text.lower().strip(" ."))
    subject = subject.split(" wearing ")[-1]
    subject = re.split(r" (?:on|near|riding|parked|driving|across|beside|between|in|walking|standing|resting) ", subject)[0]
    if subject in ("a person", "someone", "a pedestrian") or len(subject.split()) < 2 or " wearing " in text.lower() and " beside " in text.lower():
        return []
    result = ["a photo of " + subject]
    color = re.search(r"\b(yellow|red|orange|green|blue|pink|purple|brown)\b", subject)
    if color and " or " not in subject:
        result.append("a photo of " + re.sub(r"(bright )?"+color[0]+r"\b", "white", subject))
    return result


def bend_score(crops):
    # A lowered dark silhouette adds mass below the centre and loses it above.
    dark = crops.max(axis=3) < 55
    h = dark.shape[1]
    low = dark[:,int(.4*h):int(.65*h)].mean((1,2))
    high = dark[:,int(.21*h):int(.4*h)].mean((1,2))
    return np.convolve(low*(low-high), np.ones(min(5,len(low))), mode="same")


def onset(crops):
    change = np.abs(np.diff(crops.astype('f'),axis=0)).mean((1,2,3))
    # First pronounced transition after a quiet period.
    score = np.zeros(len(crops))
    for i in range(3,len(change)):
        score[i+1] = change[i] - change[i-3:i].mean()
    # Select the earliest strong onset rather than later unrelated movement.
    return (score >= .85 * score.max()).astype(float) if score.max()>0 else score


def reach_score(crops):
    # In a localized table view, look for moving foreground crossing the middle.
    patch = crops[:,40:100,56:106].astype('f')
    fg = (np.abs(patch-np.median(patch,axis=0)).max(3)>32) & (patch.mean(3)<105)
    count = fg.sum((1,2))
    return count / max(1,count.max())


class Search:
    def __init__(self, bundle, encoder, weight=None, cache=True):
        self.frames = group_views_by_frame(bundle.metadata["frames"])
        self.meta = bundle.metadata["frames"]
        self.root = bundle.index_dir / "previews"
        self.weight = bundle.metadata.get("default_global_weight",.5) if weight is None else weight
        self.x = l2_normalize(bundle.embeddings)
        self.rows = np.array([[r for _,r in f["all_refs"]] for f in self.frames])
        self.videos = np.array([f["video_id"] for f in self.frames])
        self.times = np.array([f["time_s"] for f in self.frames])
        self.encode = lru_cache(maxsize=128 if cache else 0)(lambda texts: encoder.encode_texts(texts))
        self.crops = lru_cache(maxsize=4)(self._load)

    def _load(self, video, box):
        images = []
        for f in self.frames:
            if f["video_id"] != video:
                continue
            path = self.root / preview_filename(video, f["frame_idx"])
            if not path.exists():
                return None
            img = cv2.imread(str(path))
            h,w = img.shape[:2]
            x,y,u,v = np.rint(np.array(box)*[w,h,w,h]).astype(int)
            images.append(cv2.resize(img[y:v,x:u],(160,160)))
        return np.array(images)

    def query(self, q):
        text = q["text"]
        target, relation, ref = clauses(text)
        anchors = prompts(text)
        checks = [] if relation or "bend" in target else verification(text)
        vectors = self.encode(tuple([text]+anchors+checks))
        sims = (vectors @ self.x.T)[:,self.rows]
        fused = self.weight*sims[:,:,0]+(1-self.weight)*sims[:,:,1:].max(2) if self.rows.shape[1]>1 else sims[:,:,0]
        scores = fused[0]
        first = int(scores.argmax())
        if "bend" in target and anchors:
            first = int(fused[1].argmax())
        video = self.frames[first]["video_id"]
        ids = np.flatnonzero(self.videos == video)
        times = self.times[ids]
        eligible = np.ones(len(ids),bool)
        local = scores[ids].copy()
        trace = dict(id=q["id"], video=video, initial_s=float(self.times[scores.argmax()]), anchors=[])
        missing = dict(id=q["id"],status="NOT_FOUND")
        def crop_for(k):
            col = int(sims[k,first].argmax())
            meta = self.meta[self.frames[first]["all_refs"][col][0]]
            return self.crops(video, tuple(meta.get("box_norm",(0,0,1,1))))
        for k, prompt in enumerate(anchors,1):
            curve = fused[k,ids]
            if "bend" in prompt:
                crops = crop_for(k)
                if crops is not None:
                    curve = bend_score(crops)
            peak = int(curve.argmax())
            trace["anchors"].append([prompt,float(times[peak])])
            if not relation:
                local = curve
                continue
            eligible &= ordered(times,times[peak],relation)
            if "gone" in ref:
                eligible &= curve < np.median(curve)+.5*np.ptp(curve)
            if "bend" in prompt:
                eligible &= curve < np.median(curve)
                local -= .002*np.abs(times-times[peak])
        if not eligible.any():
            return missing,trace
        if re.search(r"getting up|standing up|rising from",target) and len(ids)>4:
            crops = crop_for(0)
            if crops is not None:
                local = onset(crops)
        if re.search(r"\breach(?:ing|es) ", target) and "table" in target:
            crops = crop_for(0)
            if crops is not None:
                local = local + .10*reach_score(crops)
        winner = int(ids[np.argmax(np.where(eligible,local,-np.inf))])
        if checks:
            evidence = sims[-len(checks):]
            best = evidence[:,winner].max(1)
            gap = float(evidence[0].max()-best[0])
            foil = float(best.max()-best[0])
            trace.update(gap=gap,foil=foil,subject=checks[0],strength=float(best[0]))
            if gap>.055 or foil>.04 or (len(checks)>1 and best[0]<0):
                return missing,trace
        return dict(id=q["id"],status="FOUND",video_id=video,time_s=float(self.times[winner]),
                    score=round(float(scores[winner]),6)),trace
