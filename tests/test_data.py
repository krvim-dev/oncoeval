from oncoeval.data import is_oncology, normalise_record, select_oncology


def raw(q, cop=0, topic="", choice_type="single"):
    return {"id": q[:5], "question": q, "opa": "a", "opb": "b", "opc": "c", "opd": "d",
            "cop": cop, "choice_type": choice_type, "subject_name": "Pathology", "topic_name": topic}


def test_filter_keeps_oncology_and_drops_others():
    rows = [raw("Most common site of metastasis in breast carcinoma?"),
            raw("Drug of choice for typhoid fever?"),
            raw("Feature of this lesion?", topic="Neoplasia"),
            raw("Neuroblastoma presents with?")]
    kept = [r["question"] for r in select_oncology(rows)]
    assert len(kept) == 3 and "Drug of choice for typhoid fever?" not in kept


def test_unlabelled_and_multi_choice_rows_are_dropped():
    assert normalise_record(raw("cancer?", cop=-1)) is None
    assert normalise_record(raw("cancer?", choice_type="multi")) is None
    assert normalise_record(raw("cancer?", cop=2))["answer_idx"] == 2


def test_tnm_word_boundary():
    assert is_oncology("TNM staging of lung cancer", None)
    assert not is_oncology("Patient had stnmx", None)  # no accidental match
