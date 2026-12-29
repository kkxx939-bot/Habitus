from __future__ import annotations


def test_d4_the_model_queue_has_no_vocabulary_category() -> None:
    from habitus.runtime import model_queue_state

    assert model_queue_state.CATEGORIES == ("retry", "sync")
    assert not hasattr(model_queue_state, "VOCABULARY")
