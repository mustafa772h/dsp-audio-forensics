"""NATO phonetic candidate interpretation tests."""

from core.phonetic_decoder import interpret_phonetic_transcript


def test_nato_words_and_spoken_digits() -> None:
    result = interpret_phonetic_transcript("Alpha Bravo Charlie one two 3")
    assert result.candidate_sequence == "ABC123"
    assert result.recognized_count == 6
    assert result.unknown_count == 0


def test_standard_spelling_variants() -> None:
    result = interpret_phonetic_transcript("Alfa Juliett X-ray")
    assert result.candidate_sequence == "AJX"


def test_unknown_words_are_explicit_not_invented() -> None:
    result = interpret_phonetic_transcript("Alpha mystery Nine")
    assert result.candidate_sequence == "A[?mystery?]9"
    assert result.unknown_count == 1
    assert result.tokens[1].interpreted is None


def test_empty_text_produces_empty_candidate() -> None:
    result = interpret_phonetic_transcript("")
    assert result.candidate_sequence == ""
    assert result.tokens == ()
