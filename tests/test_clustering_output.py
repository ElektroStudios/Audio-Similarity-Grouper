import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from audio_similarity_grouper import output
from audio_similarity_grouper.clustering import (AutoKResult, ClusteringCancelled, assignment_confidence,
                                               build_candidates, compute_elbow_k, evaluate_k_range, fit_kmeans,
                                               normalize_feature_matrix, rank_auto_k, run_kmeans)
from audio_similarity_grouper.output import (ClusterAssignment, TransferOutcome, check_disk_space, clean_folder,
                                           resolve_output_run_dir, transfer_file, write_m3u8_playlists)


@pytest.fixture(scope="module")
def blobs():
    rng = np.random.default_rng(7)
    centers = rng.normal(0, 1, (3, 1024)) * 8
    X = np.vstack([c + rng.normal(0, 0.6, (30, 1024)) for c in centers]).astype(np.float32)
    X[0] *= 0.001  # A near-silent outlier track.
    return X


# ------------------------------------------------------------------ normalization
def test_standard_scaler_vs_l2(blobs):
    Xs, label_s = normalize_feature_matrix(blobs, "standard")
    Xl, label_l = normalize_feature_matrix(blobs, "l2")
    assert "StandardScaler" in label_s and "L2" in label_l
    assert np.allclose(Xs.mean(axis=0), 0, atol=1e-4) and np.allclose(Xs.std(axis=0), 1, atol=1e-3)
    assert np.allclose(np.linalg.norm(Xl, axis=1), 1, atol=1e-5)
    with pytest.raises(ValueError):
        normalize_feature_matrix(blobs, "minmax")


# ------------------------------------------------------------------ auto-k
@pytest.mark.parametrize("engine", ["minibatch", "full"])
@pytest.mark.parametrize("method", ["standard", "l2"])
def test_auto_k_finds_three_clusters(blobs, engine, method):
    Xn, _ = normalize_feature_matrix(blobs, method)
    seen = []
    results = evaluate_k_range(Xn, [2, 3, 4, 5, 6], engine=engine, n_init=3, batch_size=64, sample_size=0,
                               on_result=lambda i, n, r: seen.append((i, n, r.k)))
    assert [r.k for r in results] == [2, 3, 4, 5, 6] and seen[-1] == (5, 5, 6)
    ranked, elbow = rank_auto_k(results)
    assert ranked[0].k == 3 and "BEST" in ranked[0].notes
    assert [r.rank for r in ranked] == [1, 2, 3, 4, 5]
    assert ranked[1].notes[:1] == ["Top 3"] and ranked[2].notes[:1] == ["Top 3"]
    assert [r.silhouette for r in ranked] == sorted([r.silhouette for r in ranked], reverse=True)
    assert elbow == 3 and any("Elbow Point" in r.notes for r in ranked)


def test_sampled_silhouette_and_validation(blobs):
    Xn, _ = normalize_feature_matrix(blobs, "l2")
    res = evaluate_k_range(Xn, [3], engine="full", n_init=2, sample_size=40)
    assert res[0].silhouette > 0.5
    for kwargs in ({"n_init": 0}, {"batch_size": 0}, {"sample_size": -1}):
        with pytest.raises(ValueError):
            evaluate_k_range(Xn, [3], **kwargs)
    with pytest.raises(ValueError):
        evaluate_k_range(Xn, [3], engine="dbscan")


def test_auto_k_cancel(blobs):
    with pytest.raises(ClusteringCancelled):
        evaluate_k_range(blobs, [2, 3], should_continue=lambda: False)
    calls = iter([True, False])
    partial = evaluate_k_range(blobs, [2, 3, 4], engine="full", n_init=1, should_continue=lambda: next(calls))
    assert [r.k for r in partial] == [2]


def test_elbow_detection():
    ks = [2, 3, 4, 5, 6, 7, 8]
    inertia = [1000, 400, 300, 260, 240, 225, 215]
    assert compute_elbow_k(ks, inertia) == 3
    assert compute_elbow_k([2, 3], [10, 5]) is None
    assert compute_elbow_k([2, 3, 4], [5, 5, 5]) is None


def test_rank_ties_prefer_smaller_k():
    ranked, _ = rank_auto_k([AutoKResult(10, 0.2, 5, 0.1), AutoKResult(4, 0.2, 9, 0.1)])
    assert [r.k for r in ranked] == [4, 10]
    assert rank_auto_k([]) == ([], None)


def test_build_candidates():
    assert build_candidates(10, 20, 3, 1000) == [10, 13, 16, 19, 20]
    assert build_candidates(2, 50, 1, 6) == [2, 3, 4, 5]
    for args in ((1, 5, 1, 100), (2, 5, 0, 100), (2, 5, 1, 2), (8, 9, 1, 5)):
        with pytest.raises(ValueError):
            build_candidates(*args)


def test_run_kmeans(blobs):
    labels = run_kmeans(normalize_feature_matrix(blobs, "standard")[0], 3)
    assert len(set(labels.tolist())) == 3 and len(labels) == 90
    with pytest.raises(ValueError):
        run_kmeans(blobs[:2], 3)
    with pytest.raises(ValueError):
        run_kmeans(blobs, 1)


def test_fit_kmeans_returns_the_distance_to_every_center(blobs):
    X = normalize_feature_matrix(blobs, "standard")[0]
    labels, distances = fit_kmeans(X, 3)
    assert np.array_equal(labels, run_kmeans(X, 3))  # Same model, same labels.
    assert distances.shape == (90, 3) and distances.dtype == np.float32
    assert np.array_equal(np.argmin(distances, axis=1), labels)  # Each file is nearest to its own center.


def test_assignment_confidence_values():
    distances = np.array([[1.0, 2.0, 4.0],    # Clearly in folder 0, folder 1 is the closest other one.
                          [3.0, 3.0, 9.0],    # Exactly between folders 0 and 1.
                          [0.0, 5.0, 1.0],    # On the center of folder 0.
                          [4.0, 8.0, 2.0]])   # In folder 2, folder 0 is the closest other one.
    confidence, runner_up = assignment_confidence(distances, [0, 0, 0, 2])
    assert np.allclose(confidence, [0.75, 0.0, 1.0, 0.75])
    assert runner_up.tolist() == [1, 1, 2, 0]
    # Two identical centers: no division by zero, the file is reported as fully ambiguous.
    confidence, _ = assignment_confidence(np.zeros((1, 2)), [0])
    assert confidence.tolist() == [0.0]


def test_well_separated_files_have_high_confidence_and_outliers_low(blobs):
    X = normalize_feature_matrix(blobs, "standard")[0]
    labels, distances = fit_kmeans(X, 3)
    confidence, _ = assignment_confidence(distances, labels)
    assert np.median(confidence) > 0.5
    halfway = (X[1] + X[31]) / 2  # A file exactly between two groups.
    d = np.linalg.norm(np.vstack([X, halfway]) [:, None, :] - np.vstack([X[labels == j].mean(axis=0)
                                                                      for j in range(3)])[None], axis=2)
    conf, _ = assignment_confidence(d[-1:], [int(np.argmin(d[-1]))])
    assert conf[0] < 0.2


# ------------------------------------------------------------------ output folders & files
def test_output_folder_rename_explorer_style(tmp_path):
    assert resolve_output_run_dir(tmp_path, 20, "rename").name == "Clusters_K20"
    (tmp_path / "Clusters_K20").mkdir()
    first = resolve_output_run_dir(tmp_path, 20, "rename")
    assert first.name == "Clusters_K20 (1)"
    first.mkdir()
    assert resolve_output_run_dir(tmp_path, 20, "rename").name == "Clusters_K20 (2)"
    assert resolve_output_run_dir(tmp_path, 20, "skip").name == "Clusters_K20"
    assert resolve_output_run_dir(tmp_path, 20, "overwrite").name == "Clusters_K20"
    assert resolve_output_run_dir(tmp_path, 5, "rename").name == "Clusters_K05"
    with pytest.raises(ValueError):
        resolve_output_run_dir(tmp_path, 5, "append")


def _src(tmp_path, name="Song (Live).mp3", data=b"NEW"):
    p = tmp_path / "src" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


@pytest.mark.parametrize("policy", ["rename", "skip"])
def test_same_name_in_cluster_is_skipped_never_renamed(tmp_path, policy):
    src = _src(tmp_path)
    dst_folder = tmp_path / "Cluster_01"
    dst_folder.mkdir()
    (dst_folder / src.name).write_bytes(b"OLD")
    outcome, dst = transfer_file(src, dst_folder, move=False, policy=policy)
    assert outcome is TransferOutcome.SKIPPED_EXISTING and dst.read_bytes() == b"OLD"
    assert sorted(p.name for p in dst_folder.iterdir()) == ["Song (Live).mp3"]  # No 'Song (Live) (1).mp3'.


def test_overwrite_policy_replaces_existing_file(tmp_path):
    src = _src(tmp_path)
    dst_folder = tmp_path / "Cluster_01"
    dst_folder.mkdir()
    (dst_folder / src.name).write_bytes(b"OLD")
    outcome, dst = transfer_file(src, dst_folder, move=False, policy="overwrite")
    assert outcome is TransferOutcome.OVERWRITTEN and dst.read_bytes() == b"NEW" and src.exists()
    assert sorted(p.name for p in dst_folder.iterdir()) == [src.name]


def test_copy_and_move_keep_exact_filename(tmp_path):
    src = _src(tmp_path, "Ünïcode – Title [2025].flac")
    outcome, dst = transfer_file(src, tmp_path / "out" / "Cluster_02", move=False, policy="rename")
    assert outcome is TransferOutcome.COPIED and dst.name == src.name and src.exists()
    outcome, moved = transfer_file(src, tmp_path / "out2" / "Cluster_02", move=True, policy="rename")
    assert outcome is TransferOutcome.MOVED and moved.name == src.name and not src.exists()


def test_cross_volume_move_fallback_and_no_partial_files(tmp_path, monkeypatch):
    src = _src(tmp_path)
    real_replace = os.replace
    calls = {"n": 0}

    def fake_replace(a, b):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(18, "Invalid cross-device link")
        return real_replace(a, b)

    monkeypatch.setattr(output.os, "replace", fake_replace)
    outcome, dst = transfer_file(src, tmp_path / "C", move=True, policy="rename")
    assert outcome is TransferOutcome.MOVED and dst.read_bytes() == b"NEW" and not src.exists()
    assert not list((tmp_path / "C").glob("*" + output.PARTIAL_SUFFIX))


def test_interrupted_copy_leaves_no_half_file(tmp_path, monkeypatch):
    src = _src(tmp_path)

    def broken_copy(a, b):
        Path(b).write_bytes(b"HALF")
        raise KeyboardInterrupt

    monkeypatch.setattr(output.shutil, "copy2", broken_copy)
    with pytest.raises(KeyboardInterrupt):
        transfer_file(src, tmp_path / "C", move=False, policy="rename")
    assert list((tmp_path / "C").iterdir()) == []


def test_m3u8_playlists_and_assignment(tmp_path):
    files = [_src(tmp_path, f"t{i}.mp3") for i in range(5)]
    a = ClusterAssignment.from_labels(files, [0, 1, 0, 2, 1], 3, "Cluster_")
    assert {k: len(v) for k, v in a.clusters.items()} == {"Cluster_01": 2, "Cluster_02": 2, "Cluster_03": 1}
    assert a.total_files == 5 and a.fits == {} and a.fit_at("Cluster_01", 0) is None
    written = write_m3u8_playlists(tmp_path / "pl", a)
    assert [p.name for p in written] == ["Cluster_01.m3u8", "Cluster_02.m3u8", "Cluster_03.m3u8"]
    text = written[0].read_text(encoding="utf-8").splitlines()
    assert text[0] == "#EXTM3U" and str(files[0]) in text and str(files[2]) in text
    assert sorted(p.name for p in (tmp_path / "src").iterdir()) == [f"t{i}.mp3" for i in range(5)]


def test_disk_space_and_clean_folder(tmp_path):
    ok, free = check_disk_space(1, tmp_path / "not" / "yet" / "created")
    assert ok and free > 0
    ok, _ = check_disk_space(free * 1000, tmp_path)
    assert not ok
    (tmp_path / "x" / "sub").mkdir(parents=True)
    (tmp_path / "x" / "f.txt").write_text("1")
    clean_folder(tmp_path / "x")
    assert list((tmp_path / "x").iterdir()) == []
    shutil.rmtree(tmp_path / "x")


def test_assignment_keeps_a_fit_for_every_file_in_folder_order(tmp_path):
    files = [_src(tmp_path, f"f{i}.mp3") for i in range(4)]
    distances = np.array([[1.0, 2.0], [2.0, 1.0], [1.0, 1.0], [3.0, 1.0]])
    a = ClusterAssignment.from_labels(files, [0, 1, 0, 1], 2, "G_", distances)
    assert a.clusters == {"G_01": [files[0], files[2]], "G_02": [files[1], files[3]]}
    assert [f.confidence for f in a.fits["G_01"]] == [0.75, 0.0]
    assert [f.runner_up for f in a.fits["G_01"]] == ["G_02", "G_02"]
    assert a.fit_at("G_02", 1).confidence == pytest.approx(1 - 1 / 9) and a.fit_at("G_02", 1).runner_up == "G_01"
    assert a.fit_at("G_02", 5) is None and a.fit_at("Missing", 0) is None
