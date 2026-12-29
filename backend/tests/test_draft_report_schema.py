import json

from app.graph.schemas import FeasibilityReportDraft, InvestorPitchDraft


def test_open_questions_statement_is_moved_for_report_and_pitch_drafts():
    malformed_output = {
        "sections": [
            {
                "section": "executive_summary",
                "statements": [
                    {
                        "kind": "user_inputs",
                        "text": "The founder plans a cafe.",
                        "basis": "Founder-provided idea.",
                    },
                    {
                        "kind": "open_questions",
                        "text": "What is the founder's target launch date?",
                        "evidence_ids": [],
                        "basis": None,
                    },
                ],
                "open_questions": [],
            }
        ]
    }

    report = FeasibilityReportDraft.model_validate(malformed_output)
    pitch = InvestorPitchDraft.model_validate({
        "sections": [
            {
                "section": "venture_overview",
                "statements": [
                    {
                        "kind": "open_questions",
                        "text": "What funding amount is requested?",
                    }
                ],
            }
        ]
    })

    report_section = report.sections[0]
    pitch_section = pitch.sections[0]
    assert [item.kind for item in report_section.statements] == ["user_inputs"]
    assert report_section.open_questions == [
        "What is the founder's target launch date?"
    ]
    assert pitch_section.statements == []
    assert pitch_section.open_questions == ["What funding amount is requested?"]


def test_malformed_statement_is_dropped_without_rejecting_its_draft(caplog):
    with caplog.at_level("WARNING", logger="app.graph.schemas"):
        report = FeasibilityReportDraft.model_validate({
            "sections": [
                {
                    "section": "executive_summary",
                    "statements": [
                        {
                            "kind": "user_inputs",
                            "text": "The founder plans a cafe.",
                            "basis": "Founder-provided idea.",
                        },
                        {
                            "kind": "not_a_statement_kind",
                            "text": "Malformed model output.",
                        },
                    ],
                }
            ]
        })

    assert len(report.sections[0].statements) == 1
    assert report.sections[0].statements[0].text == "The founder plans a cafe."
    assert "Dropped malformed draft statement" in caplog.text
    assert "section=executive_summary" in caplog.text
    assert "Malformed model output." in caplog.text


def test_json_encoded_sections_are_normalized_for_report_and_pitch():
    report = FeasibilityReportDraft.model_validate({
        "sections": (
            '[{"section":"executive_summary","statements":[],'
            '"open_questions":["What is the launch date?"]}]'
        ),
    })
    pitch = InvestorPitchDraft.model_validate({
        "sections": (
            '[{"section":"venture_overview","statements":[],'
            '"open_questions":["What funding is requested?"]}]'
        ),
    })

    assert report.sections[0].open_questions == ["What is the launch date?"]
    assert pitch.sections[0].open_questions == ["What funding is requested?"]


def test_double_encoded_sections_are_normalized_for_report_and_pitch():
    report_sections = (
        '[{"section":"executive_summary","statements":[],' 
        '"open_questions":["What is the launch date?"]}]'
    )
    pitch_sections = (
        '[{"section":"venture_overview","statements":[],' 
        '"open_questions":["What funding is requested?"]}]'
    )
    report = FeasibilityReportDraft.model_validate({
        "sections": json.dumps(report_sections),
    })
    pitch = InvestorPitchDraft.model_validate({
        "sections": json.dumps(pitch_sections),
    })

    assert report.sections[0].open_questions == ["What is the launch date?"]
    assert pitch.sections[0].open_questions == ["What funding is requested?"]


def test_deeply_json_encoded_pitch_sections_are_normalized():
    bad_model_output = {
        "sections": json.dumps(json.dumps(json.dumps([
            {
                "section": "venture_overview",
                "statements": [],
                "open_questions": ["What funding amount is requested?"],
            }
        ]))),
    }

    pitch = InvestorPitchDraft.model_validate(bad_model_output)

    assert pitch.sections[0].open_questions == [
        "What funding amount is requested?"
    ]
