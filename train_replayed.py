"""
Trains Clipzy's clip-picking model on the podcasts saved by collect_replayed.py
and compares it with the older model on shows neither has seen.

Run with: python train_replayed.py
The result goes to data/models/replay_model.joblib, which Clipzy then uses. The
older model is only read, never changed.
"""
import json
import logging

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
from collect_replayed import OUTPUT_DIR
from src.dataset_processor import DatasetProcessor
from src.replay_model import AD, MIN_WORDS, WINDOW_SECONDS as CHUNK_SECONDS, compute_features

CACHE = OUTPUT_DIR / "features.npz"
TOP_SHARE = 0.25  # the most replayed quarter of a podcast counts as "top"

def load_chunks(path):
    """Split one podcast into ~30 s chunks labelled by relative replay level."""
    data = json.loads(path.read_text(encoding="utf-8"))
    words = sorted(data["words"], key=lambda w: w[0])
    times = np.array([w[0] for w in words])
    heat = np.array(data["heatmap"])
    # Fewer people watch as a video goes on, so compare with nearby parts
    level = heat[:, 2] - median_filter(heat[:, 2], size=21, mode="nearest")

    def text_between(start, end):
        a, b = np.searchsorted(times, [start, end])
        return " ".join(w[1] for w in words[a:b])

    # Merge the graph's points into parts of at least one chunk
    per_part = max(1, round(CHUNK_SECONDS / (heat[0, 1] - heat[0, 0])))
    parts = []
    for i in range(0, len(heat) - per_part + 1, per_part):
        start, end = heat[i, 0], heat[i + per_part - 1, 1]
        if start < max(120, 0.05 * data["duration"]) or end > 0.95 * data["duration"]:
            continue  # intros and endings are replayed for other reasons
        if AD.search(text_between(start - 90, end + 15)):
            continue  # people skipping an ad land here
        parts.append((start, end, level[i:i + per_part].mean()))
    if len(parts) < 20:
        return []
    ranks = (rankdata([p[2] for p in parts]) - 1) / (len(parts) - 1)

    chunks = []
    for part, ((start, end, _), rank) in enumerate(zip(parts, ranks)):
        count = max(1, round((end - start) / CHUNK_SECONDS))
        edges = np.linspace(start, end, count + 1)
        for a, b in zip(edges, edges[1:]):
            text = text_between(a, b)
            if len(text.split()) >= MIN_WORDS:
                chunks.append((data["id"], data["channel"], part, rank, b - a, text))
    return chunks


def build_features():
    """Compute features for every chunk, reusing them if the podcasts are unchanged."""
    paths = sorted(OUTPUT_DIR.glob("*.json"))
    names = np.array([p.stem for p in paths])
    if CACHE.exists():
        cached = dict(np.load(CACHE))
        if np.array_equal(cached["names"], names):
            return cached

    chunks = [chunk for path in paths for chunk in load_chunks(path)]
    videos, channels, parts, ranks, durations, texts = map(np.array, zip(*chunks))
    processor = DatasetProcessor()
    embeddings, text_features, columns = compute_features(processor, texts, durations)
    result = dict(
        names=names, videos=videos, channels=channels, parts=parts, ranks=ranks,
        embeddings=embeddings, columns=np.array(columns),
        text_features=text_features,
    )
    np.savez(CACHE, **result)
    return result


def older_model_scores(data):
    saved = joblib.load(config.MODEL_PATH)
    columns = list(data["columns"])
    X = np.column_stack([
        data["embeddings"][:, int(name.split("_")[1])] if name.startswith("embedding_")
        else data["text_features"][:, columns.index(name)] if name in columns
        else np.zeros(len(data["videos"]))
        for name in saved["feature_columns"]
    ])
    return saved["model"].predict_proba(saved["scaler"].transform(X))[:, 1]


def evaluate(scores, data, rows):
    """Per podcast: ranking accuracy, correlation, and hits among the top 5 picks."""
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


def main():
    logging.getLogger().setLevel(logging.WARNING)
    data = build_features()
    X = np.hstack([data["embeddings"], data["text_features"]])
    y, groups = data["ranks"], data["channels"]
    print(f"{len(np.unique(data['videos']))} podcasts, {len(np.unique(groups))} shows, {len(X)} examples")

    # Whole shows are held back; they are only used for the final comparison
    train, test = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(X, y, groups))

    print("\nChoosing a model (cross-validated by show, training shows only):")
    best, best_auc = None, 0
    for name, model in candidates().items():
        scores = np.zeros(len(X))
        for a, b in GroupKFold(5).split(train, groups=groups[train]):
            scores[train[b]] = model.fit(X[train[a]], y[train[a]]).predict(X[train[b]])
        results = evaluate(scores, data, train)
        describe(name, results)
        if results[:, 0].mean() > best_auc:
            best, best_auc = name, results[:, 0].mean()

    print(f"\nFinal test on {len(np.unique(groups[test]))} unseen shows "
          f"(guessing: 50%, top-5 {TOP_SHARE:.0%}):")
    scores = np.zeros(len(X))
    model = candidates()[best].fit(X[train], y[train])
    scores[test] = model.predict(X[test])
    describe(f"new: {best}", evaluate(scores, data, test))
    describe("older model", evaluate(older_model_scores(data), data, test))

    # The comparison is done, so the saved model can learn from every show
    model = candidates()[best].fit(X, y)
    joblib.dump(
        {"model": model, "columns": list(data["columns"]), "name": best},
        config.REPLAY_MODEL_PATH,
        compress=3,
    )
    print(f"\nModel trained on all shows and saved to {config.REPLAY_MODEL_PATH}")


if __name__ == "__main__":
    main()
