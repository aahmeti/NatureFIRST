import json

import pytest

from nfkg.geoserver import GeoServerClient


class _Resp:
    def __init__(self, content=b"", js=None, status=200):
        self.content = content
        self._js = js
        self.status_code = status
        self.text = content.decode(errors="ignore") if content else json.dumps(js)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def json(self):
        return self._js


class _Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.auth = None

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        return self.responses.pop(0)


def test_coverage_params_repeat_subset():
    p = GeoServerClient.coverage_params("ws:dem", bbox=(24.0, 47.0, 25.0, 48.0))
    subsets = [v for k, v in p if k == "SUBSET"]
    assert subsets == ["Long(24.0,25.0)", "Lat(47.0,48.0)"]  # both axes survive


def test_no_credentials_in_source():
    """No string literal is ever passed as user name, password or auth tuple."""
    import inspect
    import re

    import nfkg.geoserver as m
    src = inspect.getsource(m)
    literal = r"""["'][^"']+["']"""
    patterns = [
        rf"(?i)\b(user(name)?|pass(word)?|pwd)\s*=\s*{literal}",   # password="..."
        rf"auth\s*=\s*\(\s*{literal}",                             # auth=("user", ...)
        rf"(HTTPBasicAuth|HTTPDigestAuth|setCredentials)\s*\(\s*{literal}",
    ]
    for p in patterns:
        assert not re.search(p, src), p


def test_credentials_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("GEOSERVER_USER", "u")
    monkeypatch.setenv("GEOSERVER_PASSWORD", "p")
    monkeypatch.chdir(tmp_path)
    c = GeoServerClient(session=_Session([]), cache_dir=tmp_path)
    assert c.session.auth == ("u", "p")


def test_get_coverage_caches_and_validates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = _Session([_Resp(b"II*\x00rest-of-tiff")])
    c = GeoServerClient(session=s, cache_dir=tmp_path)
    p1 = c.get_coverage("ws:dem")
    p2 = c.get_coverage("ws:dem")  # served from cache
    assert p1 == p2 and p1.read_bytes().startswith(b"II*")
    assert len(s.calls) == 1
    s2 = _Session([_Resp(b"<ServiceException>bad</ServiceException>")])
    with pytest.raises(RuntimeError):
        GeoServerClient(session=s2, cache_dir=tmp_path).get_coverage("ws:other")


def test_get_features_pages(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f = {"type": "Feature", "properties": {}, "geometry": None}
    s = _Session([_Resp(js={"features": [f, f]}), _Resp(js={"features": [f]})])
    c = GeoServerClient(session=s, cache_dir=tmp_path)
    out = c.get_features("ws:hab", page_size=2)
    assert len(json.loads(out.read_text())["features"]) == 3
    starts = [dict(p)["STARTINDEX"] for p in s.calls]
    assert starts == ["0", "2"]
