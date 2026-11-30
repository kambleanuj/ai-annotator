"""Mistake finder rules (app.services.label_check)."""

from app.services.label_check import find_issues

A = (10.0, 10.0, 50.0, 50.0)


def kinds(anns, preds, **kw):
    return [(i.kind, i.annotation) for i in find_issues(anns, preds, **kw)]


def test_agreement_gives_no_issues() -> None:
    assert kinds([(0, A)], [(0, 0.9, (11, 10, 50, 49))]) == []


def test_missed_object() -> None:
    assert kinds([(0, A)], [(0, 0.9, A), (1, 0.8, (200, 200, 30, 30))]) == [("missed", None)]
    # Not confident enough: no issue; two predictions of one object: one issue.
    assert kinds([(0, A)], [(1, 0.3, (200, 200, 30, 30))]) == []
    assert len(find_issues([], [(1, 0.8, (200, 200, 30, 30)), (1, 0.7, (202, 200, 30, 30))])) == 1


def test_wrong_label_only_when_the_annotated_class_is_not_seen() -> None:
    assert kinds([(0, A)], [(1, 0.9, A)]) == [("wrong_label", 0)]
    assert kinds([(0, A)], [(1, 0.9, A), (0, 0.6, A)]) == []  # the model also sees class 0 there


def test_loose_box() -> None:
    shifted = (30.0, 10.0, 50.0, 50.0)  # IoU 0.43 with A
    [i] = find_issues([(0, shifted)], [(0, 0.9, A)])
    assert i.kind == "loose_box" and i.annotation == 0 and i.box == A and 0.4 < i.iou < 0.5


def test_unknown_classes_are_not_judged() -> None:
    assert kinds([(5, A)], [(1, 0.9, A)], checked={0, 1}) == []
    assert kinds([], [(5, 0.9, A)], checked={0, 1}) == []


def test_label_suggestion_weight_is_chosen_per_project() -> None:
    """Names that describe the classes well -> rely on names; names that don't -> on examples.
    The vectorised leave-one-out matches the plain loop."""
    import numpy as np

    from app.services import label_suggest as ls

    rng = np.random.default_rng(0)

    def unit(v):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    centers = unit(rng.normal(size=(3, 32)))
    labels = np.repeat(np.arange(3), 4)
    examples = unit(centers[labels] + 0.15 * rng.normal(size=(12, 32)))
    good_names, bad_names = centers, unit(rng.normal(size=(3, 32)))
    assert ls.choose_alpha(bad_names, examples, labels) == ls.EXAMPLES_ONLY or ls.choose_alpha(bad_names, examples, labels) >= 20
    assert ls.choose_alpha(good_names, examples, labels) == 0.0
    assert ls.choose_alpha(good_names, examples[:4], labels[:4]) == ls.ALPHA  # too few examples: default

    def loop(text, a):
        hits = 0
        for k in range(len(examples)):
            keep = np.arange(len(examples)) != k
            hits += int(ls._probs_for(a, examples[k], text, examples[keep], labels[keep]).argmax() == labels[k])
        return hits

    for text in (good_names, bad_names):
        best = max([*ls.ALPHAS, ls.EXAMPLES_ONLY], key=lambda a: (loop(text, a), -[*ls.ALPHAS, ls.EXAMPLES_ONLY].index(a)))
        assert loop(text, ls.choose_alpha(text, examples, labels)) == loop(text, best)
