from analyzer.text import clauses, tokenize, word_spans


def test_contractions_stay_whole_with_either_apostrophe():
    assert tokenize("It didn't fit. It didn\u2019t fit") == ["it", "didn't", "fit", "it", "didn't", "fit"]


def test_word_positions_point_into_the_original_text():
    # "İ" becomes two characters in lower case, which would shift positions if the text were
    # lower-cased before the search.
    text = "İpek köynək, SO soft!"
    assert [text[s.start : s.end] for s in word_spans(text)] == ["İpek", "köynək", "SO", "soft"]


def test_clauses_split_at_turning_points_and_keep_positions():
    text = "Love the colour, but the fabric is thin. Runs small!!"
    parts = clauses(text)
    assert [p.text for p in parts] == ["Love the colour", "but the fabric is thin", "Runs small"]
    assert all(text[p.start : p.end] == p.text for p in parts)


def test_text_without_letters_has_no_clauses():
    assert clauses("5/5 !!! :-)") == []
