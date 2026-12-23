import pytest

from sourcetracker.numeric import numerical_disagreement


@pytest.mark.parametrize(("claim", "evidence"), [
    ("The probe completed its orbital cycle in 18 days.",
     "The probe completed its orbital cycle in sixteen days."),
    ("The primary mirror is 8.5 meters across.",
     "The primary mirror is 6.5 meters across."),
    ("The mission launched on April 8, 2022.",
     "The mission launched on April 8, 2021."),
    ("The spacecraft payload weighs 2000 kilograms.",
     "The spacecraft payload weighs 1,500 kg."),
])
def test_detects_numeric_conflicts(claim, evidence):
    assert numerical_disagreement(claim, evidence)


@pytest.mark.parametrize(("claim", "evidence"), [
    ("The probe completed its orbital cycle in 16 days.",
     "The probe completed its orbital cycle in sixteen days."),
    ("The mirror measures about 6.5 meters across.",
     "The mirror measures 6.52 meters across."),
    ("The mirror measures 6.5 meters across.",
     "The mirror measures 650 centimeters across."),
    ("The spacecraft payload weighs at least 1000 kg.",
     "The spacecraft payload weighs 1500 kg."),
    ("The spacecraft payload weighs 1500 kg.",
     "The spacecraft payload weighs between 1000 kg and 2000 kg."),
    ("The probe orbits Earth every 100 minutes.",
     "The research station ran the experiment for 80 minutes."),
    ("The probe needs 2 days.",
     "The probe needs 2 days and requires 5 days for checkout."),
])
def test_avoids_ambiguous_conflicts(claim, evidence):
    assert not numerical_disagreement(claim, evidence)


def test_conflicting_quantity_does_not_count_as_matched(make_index):
    from sourcetracker.store import MATCHED, UNMATCHED

    index = make_index({
        "study": "The primary mirror measures 6.5 meters across.",
        "report": (
            "The primary mirror measures 8.5 meters across [@study].\n\n"
            "The primary mirror measures 6.5 meters across [@study]."
        ),
    })
    claims = {claim.id: claim.text for claim in index.claims()}
    statuses = {claims[c.claim_id]: c.status for c in index.citations()}
    assert statuses["The primary mirror measures 8.5 meters across."] == UNMATCHED
    assert statuses["The primary mirror measures 6.5 meters across."] == MATCHED
