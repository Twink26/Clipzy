"""
Trains Clipzy's clip-picking model on the videos saved by collect_replayed.py
and compares it with the model in use on channels neither has seen.

Run with: python train_replayed.py
If it is better, it goes to data/models/replay_model.joblib, which Clipzy uses.
"""
import argparse
import json
import logging
import re
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import config
from collect_replayed import OUTPUT_DIR, SOUND_DIR, category_of
from src.dataset_processor import DatasetProcessor
from src.replay_model import AD, MIN_WORDS, WINDOW_SECONDS as CHUNK_SECONDS, compute_features
from src.sound import compute_sound_features

CACHE = OUTPUT_DIR / "features.npz"
TOP_SHARE = 0.25  # the most replayed quarter of a video counts as "top"

def load_chunks(path):
    """Split one video into ~30 s chunks labelled by relative replay level."""
    data = json.loads(path.read_text(encoding="utf-8"))
    words = sorted(data["words"], key=lambda w: w[0])
    times = np.array([w[0] for w in words])
    heat = np.array(data["heatmap"])
    # Fewer people watch as a video goes on, so compare with nearby parts
    level = heat[:, 2] - median_filter(heat[:, 2], size=21, mode="nearest")

    def text_between(start, end):
        a, b = np.searchsorted(times, [start, end])
        # YouTube notes sounds, like [laughter], which Whisper doesn't
        return re.sub(r"\[[^\]]*\]", " ", " ".join(w[1] for w in words[a:b]))

    # Merge the graph's points into parts of at least one chunk
    per_part = max(1, round(CHUNK_SECONDS / (heat[0, 1] - heat[0, 0])))
    parts = []
    for i in range(0, len(heat) - per_part + 1, per_part):
        start, end = heat[i, 0], heat[i + per_part - 1, 1]
        intro = max(min(120, 0.1 * data["duration"]), 0.05 * data["duration"])
        if start < intro or end > 0.95 * data["duration"]:
            continue  # intros and endings are replayed for other reasons
        if AD.search(text_between(start - 90, end + 15)):
            continue  # people skipping an ad land here
        parts.append((start, end, level[i:i + per_part].mean()))
    if len(parts) < 10:
        return []
    ranks = (rankdata([p[2] for p in parts]) - 1) / (len(parts) - 1)

    chunks = []
    for part, ((start, end, _), rank) in enumerate(zip(parts, ranks)):
        count = max(1, round((end - start) / CHUNK_SECONDS))
        edges = np.linspace(start, end, count + 1)
        for a, b in zip(edges, edges[1:]):
            text = text_between(a, b)
            if len(text.split()) >= MIN_WORDS:
                chunks.append((
                    data["id"], data["channel"], category_of(data), part, rank, b - a, text, a
                ))
    return chunks


def build_features():
    """Compute features for every chunk, reusing them if the videos are unchanged."""
    paths = sorted(p for p in OUTPUT_DIR.glob("*.json") if (SOUND_DIR / f"{p.stem}.npz").exists())
    names = np.array([p.stem for p in paths])
    if CACHE.exists():
        cached = dict(np.load(CACHE))
        if "sound_features" in cached and np.array_equal(cached["names"], names):
            return cached

    chunks, sound_features = [], []
    for path in paths:
        found = load_chunks(path)
        if found:
            starts = np.array([chunk[-1] for chunk in found])
            ends = starts + [chunk[-3] for chunk in found]
            sound = dict(np.load(SOUND_DIR / f"{path.stem}.npz"))
            features, sound_columns = compute_sound_features(sound, starts, ends)
            chunks += found
            sound_features.append(features)
    videos, channels, categories, parts, ranks, durations, texts, _ = map(np.array, zip(*chunks))
    processor = DatasetProcessor()
    embeddings, text_features, columns = compute_features(processor, texts, durations)
    result = dict(
        names=names, videos=videos, channels=channels, categories=categories, parts=parts, ranks=ranks,
        embeddings=embeddings, columns=np.array(columns),
        text_features=text_features,
        sound_features=np.concatenate(sound_features), sound_columns=np.array(sound_columns),
    )
    np.savez(CACHE, **result)
    return result


def evaluate(scores, data, rows):
    """Per video: ranking accuracy, correlation, and hits among the top 5 picks."""
    results = []
    for video in np.unique(data["videos"][rows]):
        mine = rows[data["videos"][rows] == video]
        parts = np.unique(data["parts"][mine])
        # A part's score is the average of its chunks
        score = np.array([scores[mine][data["parts"][mine] == p].mean() for p in parts])
        rank = np.array([data["ranks"][mine][data["parts"][mine] == p][0] for p in parts])
        top = rank >= 1 - TOP_SHARE
        if top.all() or not top.any():
            continue
        results.append((
            roc_auc_score(top, score),
            spearmanr(score, rank).statistic,
            top[np.argsort(-score)[:5]].mean(),
        ))
    return np.array(results)


def describe(name, results):
    rng = np.random.default_rng(0)
    means = [results[rng.integers(0, len(results), len(results)), 0].mean() for _ in range(2000)]
    low, high = np.percentile(means, [2.5, 97.5])
    auc, correlation, hits = results.mean(axis=0)
    print(f"  {name:<22} ranks correctly {auc:.1%} (95% range {low:.1%}-{high:.1%})"
          f"  correlation {correlation:+.3f}  top-5 picks right {hits:.0%}")


def candidates():
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=20000)),
        "ridge, 50 components": make_pipeline(StandardScaler(), PCA(50, random_state=0), Ridge(alpha=1000)),
        "support vector": make_pipeline(StandardScaler(), PCA(80, random_state=0), SVR(C=0.03, gamma="scale")),
        "extra trees": ExtraTreesRegressor(300, min_samples_leaf=15, max_features=0.2, random_state=0, n_jobs=6),
    }


def fit(name, X, y, videos):
    """Train a model, counting every video equally however long it is."""
    _, position, counts = np.unique(videos, return_inverse=True, return_counts=True)
    weights = len(videos) / len(counts) / counts[position]
    model = candidates()[name]
    step = f"{model.steps[-1][0]}__" if hasattr(model, "steps") else ""
    return model.fit(X, y, **{f"{step}sample_weight": weights})


def beats_current_model(scores, data, X, test):
    """Compare with the model in use on held-back videos that it wasn't trained on."""
    if not Path(config.REPLAY_MODEL_PATH).exists():
        return True
    current = joblib.load(config.REPLAY_MODEL_PATH)
    if current["columns"] != list(data["columns"]):
        return True  # it no longer works
    # The first model didn't record its training videos, which were all podcasts
    known = current.get("videos", np.unique(data["videos"][data["categories"] == "podcast"]))
    rows = test[~np.isin(data["videos"][test], known)]
    if not len(rows):
        print("\nThe current model was trained on all of these videos, so it can't be compared.")
        return False
    current_scores = np.zeros(len(X))
    if "sound_columns" in current:
        if current["sound_columns"] != list(data["sound_columns"]):
            return True
    else:
        X = X[:, :-len(data["sound_columns"])]
    current_scores[rows] = current["model"].predict(X[rows])
    print("\nOn unseen channels that the current model hasn't seen either:")
    new, old = evaluate(scores, data, rows), evaluate(current_scores, data, rows)
    describe("new model", new)
    describe("current model", old)
    return new[:, 0].mean() > old[:, 0].mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace", action="store_true", help="save the model even if it isn't better")
    replace = parser.parse_args().replace
    logging.getLogger().setLevel(logging.WARNING)
    data = build_features()
    X = np.hstack([data["embeddings"], data["text_features"], data["sound_features"]])
    y, groups, videos = data["ranks"], data["channels"], data["videos"]
    print(f"{len(np.unique(videos))} videos, {len(np.unique(groups))} channels, {len(X)} examples")

    # Whole channels are held back; they are only used for the final comparison
    train, test = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(X, y, groups))

    print("\nChoosing a model (cross-validated by channel, training channels only):")
    best, best_auc = None, 0
    for name in candidates():
        scores = np.zeros(len(X))
        for a, b in GroupKFold(5).split(train, groups=groups[train]):
            a, b = train[a], train[b]
            scores[b] = fit(name, X[a], y[a], videos[a]).predict(X[b])
        results = evaluate(scores, data, train)
        describe(name, results)
        if results[:, 0].mean() > best_auc:
            best, best_auc = name, results[:, 0].mean()

    print(f"\nFinal test on {len(np.unique(groups[test]))} unseen channels "
          f"(guessing: 50%, top-5 {TOP_SHARE:.0%}):")
    scores = np.zeros(len(X))
    scores[test] = fit(best, X[train], y[train], videos[train]).predict(X[test])
    describe(f"all: {best}", evaluate(scores, data, test))
    for category in np.unique(data["categories"][test]):
        describe(category, evaluate(scores, data, test[data["categories"][test] == category]))

    if not beats_current_model(scores, data, X, test) and not replace:
        print("\nKept the current model. Use --replace to save the new one anyway.")
        return

    # The comparison is done, so the saved model can learn from every channel
    joblib.dump(
        {
            "model": fit(best, X, y, videos),
            "columns": list(data["columns"]),
            "sound_columns": list(data["sound_columns"]),
            "name": best,
            "videos": np.unique(videos),
        },
        config.REPLAY_MODEL_PATH,
        compress=3,
    )
    print(f"\nModel trained on all channels and saved to {config.REPLAY_MODEL_PATH}")


if __name__ == "__main__":
    main()
