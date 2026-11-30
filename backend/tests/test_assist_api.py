"""Smart tools API: search, near-duplicates, label suggestion, next image, mistake finder.

A fake CLIP embeds images by their mean colour and texts by colour words, so the
endpoints' logic is tested without loading the real model (eval/clip_eval.py
measures the real one)."""

import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import assist
from app.services import clip_embed, project_model
from tests import images_factory as f

RED, GREEN, BLUE = (220, 20, 20), (20, 200, 20), (20, 20, 220)


class FakeClip:
    def _vec(self, v):
        e = np.zeros(512, dtype=np.float32)
        e[: len(v)] = v
        return e / np.linalg.norm(e)

    def embed_pil(self, images):
        return np.stack([self._vec([*np.asarray(im.convert("RGB"), dtype=np.float32).mean((0, 1)) / 255, 0.05])
                         for im in images]) if images else np.zeros((0, 512), np.float32)

    def embed_texts(self, texts):
        words = {"red": [1, 0, 0, 0.05], "green": [0, 1, 0, 0.05], "blue": [0, 0, 1, 0.05]}
        return np.stack([self._vec(next((v for w, v in words.items() if w in t), [0, 0, 0, 1])) for t in texts])


@pytest.fixture(autouse=True)
def fakes(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_embed, "get_clip", lambda: FakeClip())
    monkeypatch.setattr(clip_embed, "_cache_dir", lambda pid: tmp_path / "clip" / str(pid))
    monkeypatch.setattr(project_model, "project_root", lambda pid: tmp_path / "projects" / str(pid))
    assist._pred_cache.clear()
    assist._crop_cache.clear()


def project(client: TestClient, colors, labels=("red", "blue"), mode=None) -> tuple[int, list[int], dict]:
    pid = client.post("/api/projects", json={"name": "smart"}).json()["id"]
    if mode:
        client.patch(f"/api/projects/{pid}", json={"annotation_mode": mode})
    lab = {n: client.post(f"/api/projects/{pid}/labels", json={"name": n}).json()["id"] for n in labels}
    files = [("files", (f"{i}.jpg", f.jpeg(60 + i, 40, c))) for i, c in enumerate(colors)]
    ids = [r["image_id"] for r in client.post(f"/api/projects/{pid}/images", files=files).json()["results"]]
    return pid, ids, lab


def annotate(client: TestClient, iid: int, label: int, box=(5, 5, 20, 20), done=True) -> None:
    a = {"id": str(uuid.uuid4()), "label_id": label, "type": "bbox", "x": box[0], "y": box[1], "w": box[2], "h": box[3]}
    client.put(f"/api/images/{iid}/annotations", json={"revision": 0, "annotations": [a]})
    if done:
        client.patch(f"/api/images/{iid}", json={"status": "done"})


def ready_model(pid: int, names: list[str], monkeypatch, preds, image_ids=()) -> None:
    project_model.write_status(pid, state="ready", images=8, names=names, counts={n: 10 for n in names},
                               image_ids=list(image_ids))
    w = project_model.weights_path(pid)
    w.parent.mkdir(parents=True, exist_ok=True)
    w.write_bytes(b"x")
    monkeypatch.setattr(project_model, "detect", lambda p, path, **kw: preds(path))


def test_text_search_ranks_matching_images_first(client: TestClient) -> None:
    pid, ids, _ = project(client, [BLUE, RED, GREEN])
    r = client.get(f"/api/projects/{pid}/search", params={"q": "red"}).json()
    assert r["images"] == 3 and [h["image"]["id"] for h in r["hits"]][0] == ids[1]
    assert r["hits"][0]["score"] > r["hits"][1]["score"]


def test_near_duplicates(client: TestClient) -> None:
    pid, ids, _ = project(client, [RED, BLUE, RED])  # two red images of different size: not exact copies
    r = client.get(f"/api/projects/{pid}/duplicates").json()
    assert [(p["a"]["id"], p["b"]["id"]) for p in r["pairs"]] == [(ids[0], ids[2])]


def test_label_suggestion_uses_names_and_the_projects_own_boxes(client: TestClient) -> None:
    pid, ids, lab = project(client, [RED, RED, BLUE])
    r = client.post(f"/api/images/{ids[0]}/suggest-label", json={"box": [5, 5, 30, 20]}).json()
    assert r["examples"] == 0 and r["suggestions"][0]["label_id"] == lab["red"]
    assert abs(sum(s["probability"] for s in r["suggestions"]) - 1) < 1e-3  # two labels: both listed
    # Boxes of the label on OTHER images become examples; the image's own boxes never do.
    annotate(client, ids[1], lab["red"], done=False)
    annotate(client, ids[0], lab["blue"], done=False)
    r = client.post(f"/api/images/{ids[0]}/suggest-label", json={"box": [5, 5, 30, 20]}).json()
    assert r["examples"] == 1 and r["suggestions"][0]["label_id"] == lab["red"]
    assert client.post(f"/api/images/{ids[0]}/suggest-label", json={"box": [5, 5, 1, 20]}).status_code == 422


def test_next_image_prefers_images_unlike_the_finished_ones(client: TestClient) -> None:
    pid, ids, lab = project(client, [RED, RED, BLUE])
    first = client.get(f"/api/projects/{pid}/next-image").json()
    assert first["remaining"] == 3 and first["image_id"] in ids and not first["model_used"] and not first["random_pick"]
    annotate(client, ids[0], lab["red"])
    r = client.get(f"/api/projects/{pid}/next-image").json()
    assert r["image_id"] == ids[2] and r["remaining"] == 2  # blue: least like the finished red image
    assert client.get(f"/api/projects/{pid}/next-image", params={"current": ids[2]}).json()["image_id"] == ids[1]


def test_next_image_mixes_in_random_picks_after_enough_finished_images() -> None:
    import random

    from app.services import next_image

    rng = np.random.default_rng(0)
    emb = rng.normal(size=(40, 8))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    cand, lab = emb[:16], emb[16:]  # 24 finished images
    smart = next_image.rank(cand, lab, k=6)
    assert not any(p[4] for p in smart)  # without rng: always smart
    mixed = next_image.rank(cand, lab, k=6, rng=random.Random(1))
    assert [p[4] for p in mixed] == [False, True] * 3  # every second pick random from MIX_AFTER on
    assert mixed[0][0] == smart[0][0] and len({p[0] for p in mixed}) == 6
    early = next_image.rank(cand, lab[:10], k=6, rng=random.Random(1))  # 10 finished: all smart
    assert not any(p[4] for p in early)


def test_next_image_uses_the_project_models_uncertainty(client: TestClient, monkeypatch) -> None:
    from PIL import Image as PILImage

    pid, ids, lab = project(client, [RED, RED, BLUE, GREEN])  # widths 60, 61, 62, 63
    annotate(client, ids[0], lab["red"])

    def unsure_on_second(path):  # the model is half-sure about six objects on image 2 only
        with PILImage.open(path) as im:
            return [(0, 0.5, (1, 1, 5, 5))] * 6 if im.width == 61 else []

    ready_model(pid, ["red", "blue"], monkeypatch, unsure_on_second)
    r = client.get(f"/api/projects/{pid}/next-image").json()
    assert r["model_used"] and r["image_id"] == ids[1] and r["uncertainty"] == pytest.approx(6.0)


def test_mistake_finder(client: TestClient, monkeypatch) -> None:
    pid, ids, lab = project(client, [RED, BLUE], labels=("thing",))
    annotate(client, ids[0], lab["thing"], box=(5, 5, 20, 20))
    annotate(client, ids[1], lab["thing"], box=(5, 5, 20, 20))
    # The model agrees on both boxes and also sees a second, unannotated "thing" everywhere.
    ready_model(pid, ["thing"], monkeypatch, lambda path: [(0, 0.95, (5, 5, 20, 20)), (0, 0.8, (35, 10, 15, 15))],
                image_ids=[ids[0]])
    r = client.get(f"/api/projects/{pid}/check-labels").json()
    assert r["checked_images"] == 2 and r["checked_labels"] == [lab["thing"]]
    assert sorted((i["image_id"], i["kind"], i["in_training"]) for i in r["issues"]) == [
        (ids[0], "missed", True), (ids[1], "missed", False)]
    one = client.get(f"/api/images/{ids[1]}/issues").json()
    assert len(one) == 1 and one[0]["suggested_label_id"] == lab["thing"] and one[0]["box"] == [35, 10, 15, 15]


def test_mistake_finder_needs_a_model_and_ai_tools_respect_manual_mode(client: TestClient) -> None:
    pid, ids, _ = project(client, [RED])
    assert client.get(f"/api/projects/{pid}/check-labels").status_code == 422
    mpid, mids, _ = project(client, [RED, BLUE], mode="manual")
    assert client.get(f"/api/projects/{mpid}/next-image").status_code == 403
    assert client.post(f"/api/images/{mids[0]}/suggest-label", json={"box": [1, 1, 9, 9]}).status_code == 403
    assert client.get(f"/api/projects/{mpid}/search", params={"q": "red"}).status_code == 200  # organising: allowed
