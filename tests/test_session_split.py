from src.train.session_split import clip_number, group_sessions, session_folds


def items(word_idx, numbers):
    return [(f"x/MVI_{n:04d}.npz", word_idx) for n in numbers]


def test_clip_number():
    assert clip_number("data/k/Greetings/48. Hello/MVI_4471.npz") == 4471


def test_consecutive_numbers_form_sessions():
    its = items(0, [4470, 4471, 4472, 4473, 4754, 4755, 4757, 5322, 5323])
    groups = group_sessions(its, gap=3)[0]
    assert [[clip_number(p) for p, _ in g] for g in groups] == \
        [[4470, 4471, 4472, 4473], [4754, 4755, 4757], [5322, 5323]]


def test_folds_never_split_a_session_and_cover_everything():
    its = items(0, [1, 2, 3, 10, 11, 12, 20, 21, 30, 31, 32]) + items(1, [100, 101, 200, 201, 300, 400])
    sessions = group_sessions(its)
    folds = session_folds(its, k=4)
    tested = []
    for train, val, test in folds:
        assert not set(train) & set(test) and not set(val) & set(test) and not set(train) & set(val)
        for groups in sessions.values():
            for g in groups:  # each session lies entirely inside one split
                assert sum(set(g) <= set(s) for s in (train, val, test)) == 1
        tested += test
    assert sorted(tested) == sorted(its)  # every clip is tested exactly once across folds
