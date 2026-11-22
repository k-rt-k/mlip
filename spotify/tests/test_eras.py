import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import eras


class FakeLimiter:
    def __init__(self):
        self.cooled = []

    def cool_down(self, s):
        self.cooled.append(s)


class FakeSession:
    def __init__(self, bodies):
        self.bodies, self.calls = dict(bodies), []
        self.limiter = FakeLimiter()

    def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        body = self.bodies[int(url.rsplit('/', 1)[1])]
        if isinstance(body, list):
            body = body.pop(0)
        return SimpleNamespace(json=lambda: body, raise_for_status=lambda: None)


@pytest.mark.parametrize('isrc,year', [
    ('USRC17607839', 1976), ('GBUM72000001', 2020), ('QZES82599999', 2025),
    ('us-rc1-76-07839', 1976), ('bad', None), (None, None), ('', None),
])
def test_isrc_year(isrc, year):
    assert eras.isrc_year(isrc) == year


def test_isrc_year_respects_max_year():
    assert eras.isrc_year('GBUM72000001', max_year=2019) == 1920


@pytest.mark.parametrize('year,era', [
    (None, None), (1976, '<=2009'), (2009, '<=2009'), (2010, '2010-13'), (2013, '2010-13'),
    (2017, '2014-17'), (2018, '2018-20'), (2020, '2018-20'), (2021, '2021+'), (2026, '2021+'),
])
def test_era_of(year, era):
    assert eras.era_of(year) == era


def test_fetch_resume_fallback_zero_and_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(eras.time, 'sleep', lambda s: None)
    cache = tmp_path / 'c.jsonl'
    session = FakeSession({
        1: {'release_date': '2015-03-02'},
        2: {'release_date': '', 'album': {'release_date': '2001-01-01'}},
        3: {'release_date': '0000-00-00', 'album': {'release_date': '0000-00-00'}},
        4: [{'error': {'code': 4}}, {'release_date': '1999-05-05'}],
    })
    out = eras.fetch_release_dates([1, 2, 3, 4], cache, session=session)
    assert out == {1: '2015-03-02', 2: '2001-01-01', 3: None, 4: '1999-05-05'}
    assert session.limiter.cooled == [5]
    n = len(session.calls)
    assert eras.fetch_release_dates([1, 2, 3, 4], cache, session=session) == out
    assert len(session.calls) == n


def test_fetch_gives_up_after_three_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(eras.time, 'sleep', lambda s: None)
    err = {'error': {'code': 4}}
    session = FakeSession({7: [err, err, err]})
    assert eras.fetch_release_dates([7], tmp_path / 'c.jsonl', session=session) == {7: None}
    assert len(session.calls) == 3
    assert not (tmp_path / 'c.jsonl').read_text().strip()  # failures not cached


def test_agreement():
    import pandas as pd
    df = pd.DataFrame({'isrc_year': [2010, 2012, 2000, None, 1990],
                       'deezer_year': [2010, 2013, 2015, 2001, None]})
    a = eras.agreement(df)
    assert a['n'] == 3
    assert a['exact'] == pytest.approx(1 / 3)
    assert a['within1'] == pytest.approx(2 / 3)
    assert a['confusion']['<=2009']['2014-17'] == 1
    assert a['confusion']['2010-13']['2010-13'] == 2
