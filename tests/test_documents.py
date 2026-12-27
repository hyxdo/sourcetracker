import pytest
from sourcetracker.documents import check_documents

def test_upload_report():
    html = check_documents([
        ("source.md", b"Fish populations rose by 10 percent."),
        ("article.md", b"Fish populations rose by 10 percent [@source]."),
    ])
    assert "Candidate match (1)" in html
    assert "Fish populations rose" in html

@pytest.mark.parametrize("files", [
    [],
    [("../source.md", b"Text.")],
    [("foo.pdf", b"Text.")],
    [("foo.md", b"  ")],
    [("a.md", b"Text."), ("A.md", b"Text.")],
    [("huge.md", b"x" * 3_000_001)],
])
def test_reject_invalid_uploads(files):
    with pytest.raises(ValueError):
        check_documents(files)


def test_app_renders():
    pytest.importorskip("streamlit")
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import sourcetracker
    app = AppTest.from_file(str(Path(sourcetracker.__file__).with_name("app.py")))
    app.run()
    assert not app.exception
    assert app.title[0].value == "SourceTracker"

