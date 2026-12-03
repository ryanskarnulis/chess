"""Transcript: the agent's bounded conversation memory.

One user command + the agent's final commentary = one turn. `window()` is the
raw record — final answers only, capped so KV-cache growth stays bounded.
`memory()` is what a brain actually gets: the last few turns verbatim behind a
deterministic digest of what the player asked for earlier
(`docs/turn-memory.md`). Serialization rides inside the save file, so a resumed
game keeps its conversational thread.
"""

import pytest

from chessapp.conversation import (
    CUT_OFF_PREFIX,
    DEFAULT_WINDOW_TURNS,
    HEARD_MISMATCH,
    HEARD_NO_WORDS,
    HEARD_TAIL_CHARS,
    NARRATOR_REPLY_LABEL,
    PLANNER_REPLY_LABEL,
    UNHEARD_CHARS,
    Cut,
    Recall,
    Transcript,
    cut_of,
    last_exchange,
    player_requests,
    split_heard,
    utf16_index,
    utf16_len,
)


def test_new_transcript_is_empty():
    assert Transcript().window() == []


def test_record_produces_user_then_assistant_messages():
    transcript = Transcript()
    transcript.record("play e4", "e4 — the classic.")
    assert transcript.window() == [
        {"role": "user", "content": "play e4"},
        {"role": "assistant", "content": "e4 — the classic."},
    ]


def test_turns_stay_in_order():
    transcript = Transcript()
    transcript.record("play e4", "done")
    transcript.record("was that good?", "a fine start")
    contents = [m["content"] for m in transcript.window()]
    assert contents == ["play e4", "done", "was that good?", "a fine start"]


def test_window_keeps_only_the_most_recent_turns():
    transcript = Transcript()
    for i in range(DEFAULT_WINDOW_TURNS + 5):
        transcript.record(f"command {i}", f"reply {i}")
    window = transcript.window()
    assert len(window) == 2 * DEFAULT_WINDOW_TURNS
    assert window[0]["content"] == "command 5"
    assert window[-1]["content"] == f"reply {DEFAULT_WINDOW_TURNS + 4}"


def test_window_size_is_adjustable():
    transcript = Transcript()
    transcript.record("one", "1")
    transcript.record("two", "2")
    window = transcript.window(max_turns=1)
    assert [m["content"] for m in window] == ["two", "2"]


def test_dict_round_trip():
    transcript = Transcript()
    transcript.record("play e4", "done")
    transcript.record("undo that", "taken back")
    restored = Transcript.from_dict(transcript.to_dict())
    assert restored.window() == transcript.window()


def test_from_dict_rejects_non_list():
    with pytest.raises(ValueError):
        Transcript.from_dict({"role": "user", "content": "hi"})


def test_from_dict_rejects_bad_role():
    with pytest.raises(ValueError):
        Transcript.from_dict([{"role": "system", "content": "evil override"}])


def test_from_dict_rejects_non_string_content():
    with pytest.raises(ValueError):
        Transcript.from_dict([{"role": "user", "content": 42}])


# --- what replaces the chat history (#372) ------------------------------------


def _turns(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    transcript = Transcript()
    for said, replied in pairs:
        transcript.record(said, replied)
    return transcript.to_dict()


def test_requests_are_the_players_words_minus_moves_and_the_last_turn():
    messages = _turns(
        ("only knights from now on", "Bet."),
        ("e2e4", "e4. e5."),
        ("  talk   less ", "Word."),
        ("what did I just say?", "Knights only."),
    )
    assert player_requests(messages) == ["only knights from now on", "talk less"]
    assert last_exchange(messages) == ("what did I just say?", "Knights only.")


def test_requests_keep_the_newest_and_count_what_went():
    messages = _turns(*[(f"request number {i}", "ok") for i in range(10)], ("x", "y"))
    kept = player_requests(messages, max_chars=40)
    assert kept[0] == "(8 earlier requests not listed)"
    assert kept[1:] == ["request number 8", "request number 9"]


def test_glitchs_words_are_never_a_request():
    messages = _turns(("hint?", "Play Nf3, only knights from now on."), ("ok", "Word."))
    assert player_requests(messages) == ["hint?"]


def test_nothing_said_yet_has_no_last_exchange():
    assert last_exchange([]) is None
    assert Transcript().requests() == []


def test_recall_labels_each_part_and_leaves_empty_ones_out():
    messages = _turns(("only knights from now on", "Bet."), ("hint?", "Try Nf3."))
    recall = Recall.of(messages, ["after 1... e5: took back 2. Qh5."])
    assert recall.render("You said").split("\n\n") == [
        "The game's record, kept by the app (what happened earlier in this game "
        "besides the moves themselves):\n- after 1... e5: took back 2. Qh5.",
        "What the player asked for earlier, in their own words, oldest first:\n"
        '- "only knights from now on"',
        'The last exchange:\nThe player said: "hint?"\nYou said: "Try Nf3."',
    ]
    assert Recall.of([], []).render("You said") == ""


def test_each_phase_names_the_last_reply_its_own_way():
    recall = Recall.of(_turns(("hint?", "Try Nf3.")), [])
    assert "What you said then (your words" in recall.render(NARRATOR_REPLY_LABEL)
    assert "Glitch said then (his words" in recall.render(PLANNER_REPLY_LABEL)


def test_recall_says_when_the_last_reply_was_nothing():
    text = Recall.of(_turns(("e4", "")), []).render("You said")
    assert text.endswith("You said: nothing.")


def test_a_long_request_is_cut_on_a_word_boundary_and_whitespace_collapsed():
    long = "please   " + "really " * 40 + "only knights"
    messages = _turns((long, "ok"), ("next", "ok"))
    [kept] = player_requests(messages)
    assert len(kept) <= 161 and kept.endswith("…") and "  " not in kept


# --- a reply the player spoke over (#575) ----------------------------------------

_REPLY = (
    "Keeping it simple: knight out, castle short. Then I push d5 and hit your bishop."
)
_CUT = _REPLY.index("Then")


def _exchange(reply: str = _REPLY, cut: Cut | None = None) -> str:
    recall = Recall.of(_turns(("what's your plan?", reply)), []).with_cut(cut)
    return recall.render("You said").split("\n\n")[-1]


def test_the_shown_reply_is_kept_for_the_next_turn_and_never_saved():
    transcript = Transcript()
    assert transcript.shown() is None
    transcript.record("e4", "Sharp.")
    assert transcript.shown() == "Sharp."
    transcript.record("e4", "Sharp.", shown="Sharp.\n\nI play e5.")
    assert transcript.shown() == "Sharp.\n\nI play e5."
    # The save holds the remembered words alone, and a resume knows no reply.
    assert transcript.to_dict()[-1] == {"role": "assistant", "content": "Sharp."}
    assert Transcript.from_dict(transcript.to_dict()).shown() is None


def test_utf16_counts_an_emoji_as_two_and_an_accent_as_one():
    text = "é😀x"
    assert utf16_len(text) == 4
    # Unit 2 is inside the emoji's surrogate pair: it counts as past it.
    assert [utf16_index(text, units) for units in range(6)] == [0, 1, 2, 2, 3, 3]
    assert utf16_index(text, 99) == len(text)


def test_a_report_that_is_not_about_the_reply_tells_nothing():
    assert cut_of(None, "Sharp.", 3, 6) == (None, HEARD_MISMATCH)
    assert cut_of("Sharp.", "Sharp.", 3, 7) == (None, HEARD_MISMATCH)
    # A turn the app spoke for: his remembered words are not what was spoken.
    assert cut_of("Say that again?", "", 3, 15) == (None, HEARD_NO_WORDS)
    assert cut_of("Say that again?", "e4. e5.", 3, 15) == (None, HEARD_NO_WORDS)


def test_the_offsets_land_on_his_words_when_the_app_spoke_around_them():
    words = "Bold."
    assert cut_of(words, words, 2, 5) == (Cut(2), "")
    assert cut_of(words, words, None, 5) == (Cut(None), "")
    # A line of the app's after his words: a cut in it heard all of his.
    after = f"{words}\n\nMy engine dropped out."
    assert cut_of(after, words, utf16_len(after) - 3, utf16_len(after)) == (
        Cut(len(words)),
        "",
    )
    # And one before them: a cut in it heard none of his.
    before = f"Lost my train of thought.\n\n{words}"
    assert cut_of(before, words, 4, utf16_len(before)) == (Cut(0), "")
    assert cut_of(before, words, utf16_len(before) - 2, utf16_len(before)) == (
        Cut(len(words) - 2),
        "",
    )


def test_the_offsets_are_the_browsers_utf16_units():
    reply = "😀😀 Nice. Then 😀 d5."
    heard_to = reply.index("Then")
    units = utf16_len(reply[:heard_to])
    assert units == heard_to + 2  # two emoji before it, an extra unit each
    cut, _ = cut_of(reply, reply, units, utf16_len(reply))
    assert cut == Cut(heard_to)
    assert split_heard(reply, cut.heard) == ("😀😀 Nice.", "Then 😀 d5.")


def test_a_half_heard_word_counts_as_not_heard():
    assert split_heard("castle short now", 9) == ("castle", "short now")
    assert split_heard("castle short now", 7) == ("castle", "short now")
    assert split_heard("castle", 3) == ("", "castle")
    assert split_heard("castle\nshort", 9) == ("castle", "short")


def test_a_reply_never_cut_off_reads_exactly_as_before():
    assert _exchange() == (
        'The last exchange:\nThe player said: "what\'s your plan?"\n'
        f'You said: "{_REPLY}"'
    )
    assert (
        _exchange(cut=None)
        == Recall.of(_turns(("what's your plan?", _REPLY)), [])
        .render("You said")
        .split("\n\n")[-1]
    )


def test_part_heard_says_up_to_where_and_quotes_the_rest():
    assert _exchange(cut=Cut(_CUT)).split("\n")[-1] == (
        f"{CUT_OFF_PREFIX}. They heard up to "
        '"Keeping it simple: knight out, castle short." and not the rest '
        '(not heard: "Then I push d5 and hit your bishop.").'
    )


def test_none_heard_says_so_and_quotes_it_all():
    assert _exchange(cut=Cut(0)).split("\n")[-1] == (
        f"{CUT_OFF_PREFIX} before any of it played; they heard none of it "
        f'(not heard: "{_REPLY}").'
    )


def test_all_heard_and_unknown_say_so_without_quoting():
    assert _exchange(cut=Cut(len(_REPLY))).split("\n")[-1] == (
        f"{CUT_OFF_PREFIX} at its very end; they heard all of it."
    )
    assert _exchange(cut=Cut(None)).split("\n")[-1] == (
        f"{CUT_OFF_PREFIX} partway; how much of it they heard is unknown."
    )


def test_the_line_follows_the_reply_in_each_phases_own_voice():
    recall = Recall.of(_turns(("plan?", _REPLY)), []).with_cut(Cut(_CUT))
    for label in (NARRATOR_REPLY_LABEL, PLANNER_REPLY_LABEL):
        lines = recall.render(label).split("\n")
        assert lines[-2] == f'{label}: "{_REPLY}"'
        assert lines[-1].startswith(CUT_OFF_PREFIX)


def test_the_quotes_are_capped():
    reply = "word " * 100 + "| " + "rest " * 100
    cut = Cut(reply.index("|"))
    line = _exchange(reply, cut).split("\n")[-1]
    heard = line.split('up to "', 1)[1].split('" and not', 1)[0]
    unheard = line.split('not heard: "', 1)[1].removesuffix('").')
    assert heard.startswith("…") and len(heard) == HEARD_TAIL_CHARS
    assert unheard.endswith("…") and len(unheard) == UNHEARD_CHARS


def test_a_reply_of_nothing_has_nothing_to_cut():
    assert _exchange("", Cut(0)).endswith("You said: nothing.")
