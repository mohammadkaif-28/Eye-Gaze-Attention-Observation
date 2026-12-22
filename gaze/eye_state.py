"""Experimental bilateral eye state from the same MediaPipe face as gaze."""
import math
import numpy as np


def eye_features(result, shape):
    """EAR, perpendicular opening / width and geometric iris exposure proxy per eye."""
    if result is None or len(result.face_landmarks) != 1:
        return None
    face = result.face_landmarks[0]
    if len(face) < 478:
        return None
    h, w = shape[:2]
    features = []
    for ids in ((33,160,158,133,153,144,159,145,468,469,471),
                (362,385,387,263,373,380,386,374,473,474,476)):
        points = np.array([(face[i].x*w, face[i].y*h) for i in ids])
        if not np.isfinite(points).all() or (points < 0).any() or (points >= [w,h]).any():
            return None
        a,b,c,d,e,f,top,bottom,iris,r1,r2 = points
        width = np.linalg.norm(d-a)
        diameter = np.linalg.norm(r1-r2)
        if width < 12 or not .12*width <= diameter <= .8*width:
            return None
        normal = np.array([a[1]-d[1],d[0]-a[0]])/width
        ear = (np.linalg.norm(b-f)+np.linalg.norm(c-e))/(2*width)
        lo,hi = sorted(((top-iris)@normal,(bottom-iris)@normal))
        exposure = max(0, min(hi,diameter/2)-max(lo,-diameter/2))/diameter
        features.append([float(ear),float((hi-lo)/width),float(exposure)])
    return features


def classify_eye_states(frames, samples, center, score_start):
    """Offline bilateral trial. Neither writes Homefy labels nor changes gaze."""
    if len(frames) != len(samples):
        raise ValueError("Eye-state and video timelines differ")
    start, end = center
    if not 0 <= start < end <= score_start:
        raise ValueError("Use a separate center hold before scoring")
    def usable(frame, sample):
        return sample is not None and frame["status"] == "ok"
    reference = [x for frame,x in zip(frames,samples)
                 if start <= frame["start_s"] < end and usable(frame,x)]
    if len(reference) < 10:
        return {"available": False, "reason": "Not enough reliable lens-facing samples"}
    base = np.median(reference, axis=0)
    if not np.isfinite(base).all() or np.min(base) <= 0 or np.min(base[:,1]) < .10:
        return {"available": False, "reason": "Open-eye baseline unavailable"}
    states = []
    for frame, sample in zip(frames,samples):
        state = "unavailable"
        if frame["start_s"] < score_start:
            state = "unscored"
        elif usable(frame,sample):
            scaled = np.asarray(sample)/base
            # Iris overlap is geometric and can be noisy. It is not iris segmentation.
            ratios = .4*scaled[:,0] + .4*scaled[:,1] + .2*scaled[:,2]
            state = "uncertain"
            if ratios.max() <= .18:
                state = "closed"
            elif ratios.mean() >= .21 and ratios.min() >= .13:
                state = "open"
        states.append(state)
    # Merge consecutive closed frames only. A blink requires visible reopening.
    events = []
    i = 0
    while i < len(states):
        if states[i] != "closed":
            i += 1
            continue
        j = i + 1
        while (j < len(states) and states[j] == "closed"
               and frames[j]["start_s"]-frames[j-1]["end_s"] < .001):
            j += 1
        a,b = frames[i]["start_s"],frames[j-1]["end_s"]
        if b-a < .06 or any(f["end_s"]-f["start_s"] > .12 for f in frames[i:j]):
            states[i:j] = ["uncertain"]*(j-i)
        else:
            def edge(k,step,time):
                while 0 <= k < len(states):
                    f = frames[k]
                    if max(abs(f["start_s"]-time),abs(f["end_s"]-time)) > .15:
                        break
                    if states[k] != "uncertain":
                        return states[k] == "open"
                    k += step
                return False
            blink = b-a <= .5 and edge(i-1,-1,a) and edge(j,1,b)
            events.append(dict(start_s=a,end_s=b,type="blink_candidate" if blink else "closure"))
        i = j
    durations = {}
    for frame,state in zip(frames,states):
        frame["eye_trial"] = state
        durations[state] = durations.get(state,0.) + frame["end_s"]-frame["start_s"]
    return dict(available=True, method="bilateral-geometry-v1", center_seconds=list(center),
                score_start_s=score_start, baseline_samples=len(reference),
                baseline_right_left=base.tolist(), features=["EAR","aperture_ratio","iris_overlap_proxy"],
                durations_s=durations, events=events)
