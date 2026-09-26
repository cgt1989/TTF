import os

from ttf import settings, welcome


def test_welcome_content():
    html = welcome.html_panel()
    for name in ("Carlos González-Torres", "Eva Madrid", "Jean-Gabriel Minonzio", "Leonel Muñoz", "Universidad de Valparaíso"):
        assert name in html
    assert "AUTORES" in html and "FALP" in html
    assert os.path.exists(welcome.FALP_LOGO_PNG)
    assert "\u2014" not in html


def test_do_not_show_again_is_persisted(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert settings.show_welcome() is True
    settings.save(show_welcome=False)
    assert settings.show_welcome() is False
    assert os.path.exists(settings.settings_path())


def test_version_label_is_shown_everywhere():
    from ttf import VERSION_LABEL, __version__
    from ttf.welcome import html_panel

    assert VERSION_LABEL == f"v{__version__} (September Release)"
    assert VERSION_LABEL in html_panel()
