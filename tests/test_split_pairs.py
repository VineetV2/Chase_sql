from src.pair_utils import split_pairs_by_question


def test_split_pairs_by_question_has_no_question_overlap():
    pairs = [
        {"question": "q1", "label": "A"},
        {"question": "q1", "label": "B"},
        {"question": "q2", "label": "A"},
        {"question": "q2", "label": "B"},
        {"question": "q3", "label": "A"},
        {"question": "q3", "label": "B"},
        {"question": "q4", "label": "A"},
        {"question": "q4", "label": "B"},
        {"question": "q5", "label": "A"},
        {"question": "q5", "label": "B"},
    ]

    train_pairs, val_pairs = split_pairs_by_question(pairs, seed=7, train_ratio=0.8)

    train_questions = {pair["question"] for pair in train_pairs}
    val_questions = {pair["question"] for pair in val_pairs}

    assert train_questions
    assert val_questions
    assert train_questions.isdisjoint(val_questions)
    assert len(train_pairs) + len(val_pairs) == len(pairs)
