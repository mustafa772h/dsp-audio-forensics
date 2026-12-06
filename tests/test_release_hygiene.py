"""Regression for untrusted metadata rendering in the release candidate."""
import app


def test_metadata_card_escapes_html(monkeypatch):
    rendered = []
    monkeypatch.setattr(app.st, "markdown", lambda text, **kwargs: rendered.append(text))
    app._meta_card('<b>Label</b>', '<img src=x onerror=alert(1)>.wav')
    assert '&lt;b&gt;Label&lt;/b&gt;' in rendered[0]
    assert '&lt;img src=x onerror=alert(1)&gt;.wav' in rendered[0]
    assert '<img' not in rendered[0]
