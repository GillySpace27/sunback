"""pytest configuration for sunback/__tests__ (SB-2).

These three files stay on disk but are not collected:
- test_sunback.py imports ``movie.dep.sunback``, a module that no longer exists,
  and reaches the network.
- test_parameters.py imports a top-level ``parameters`` module that no longer exists.
- "test registry.py" is a Windows winreg script, not a test.
"""
collect_ignore = ["test_sunback.py", "test_parameters.py", "test registry.py"]

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def no_lasco_archive(monkeypatch):
    """Tests that run the whole reducer under staging/ would read NASA's LASCO archive; refuse at once."""
    from sunback.fetcher import lasco_fits

    def refuse(url, *args, **kwargs):
        raise OSError(f"no network in tests: {url}")

    monkeypatch.setattr(lasco_fits, "_get", refuse)
