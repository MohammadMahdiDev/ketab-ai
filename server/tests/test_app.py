import os, sys, importlib, tempfile
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BOOKS = [
    {'id': 'b1', 'title': 'کتاب نماز', 'author': 'نویسنده', '_v': 1, 'pages': [
        {'page': 1, 'text': 'نماز ستون دین است و بر هر بالغی واجب است.'},
        {'page': 2, 'text': 'نشانه‌های بلوغ پسر در کتاب آمده است.'},
    ]},
    {'id': 'b2', 'title': 'کتاب زکات', 'author': 'نویسنده', '_v': 2, 'pages': [
        {'page': 1, 'text': 'زكات بر گندم و جو و خرما و کشمش تعلق می‌گیرد.'},
    ]},
]


@pytest.fixture()
def m(monkeypatch):
    monkeypatch.setenv('KETAB_DB', os.path.join(tempfile.mkdtemp(), 'state.db'))
    monkeypatch.setenv('KETAB_BOOKS', tempfile.mkdtemp())
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    monkeypatch.delenv('OPENROUTER_API_KEY', raising=False)
    import app
    app = importlib.reload(app)
    app.build_index(BOOKS)
    calls = []
    def fake_gen(system, prompt, max_tokens=900, temp=0.2, json_mode=False):
        calls.append(prompt)
        return '[]' if json_mode else 'پاسخ آزمایشی (کتاب نماز، ص ۱)'
    monkeypatch.setattr(app, 'gen', fake_gen)
    app._calls = calls
    return app


@pytest.fixture()
def client(m):
    from fastapi.testclient import TestClient
    return TestClient(m.app)


def test_norm_unifies_arabic_letters(m):
    assert m.norm('زكات') == m.norm('زکات')
    assert m.norm('فاطمة') == m.norm('فاطمه')
    assert m.norm('علي') == m.norm('علی')

def test_norm_zwnj_and_diacritics(m):
    assert m.terms('می‌گوید') == m.terms('می گوید')
    assert m.norm('سَلام') == m.norm('سلام')

def test_norm_keeps_distinct_words(m):
    # نسخهٔ قبلی «ال» را وسط کلمه هم حذف می‌کرد: عالم=علم، قال→قل، الله→له
    assert m.terms('عالم') != m.terms('علم')
    assert m.terms('بالغ') != m.terms('بلغ')
    assert 'قال' in m.terms('قال') and 'الله' in m.terms('الله') and 'له' not in m.terms('الله')

def test_plural_and_article_forms(m):
    assert 'نماز' in m.terms('نمازها') and 'نماز' in m.terms('نماز‌های')
    assert 'امام' in m.terms('امامان')
    assert 'علم' in m.terms('العلم')

def test_search_matches_plural(m):
    hits = m.search('نمازها')
    assert hits and hits[0]['book'] == 'b1'

def test_index_built(m):
    assert len(m.BOOKS) == 2
    assert len(m.CHUNKS) == 3

def test_search_finds_relevant_page(m):
    hits = m.search('زکات گندم')
    assert hits and hits[0]['book'] == 'b2'

def test_search_book_filter(m):
    assert all(h['book'] == 'b1' for h in m.search('نماز', book='b1'))

def test_search_no_match(m):
    assert m.search('هواپیما') == []

def test_chunking_long_page(m):
    long = {'id': 'x', 'title': 't', 'pages': [{'page': 1, 'text': '\n'.join(['جمله نسبتا طولانی برای آزمایش.'] * 60)}]}
    chunks = m.chunk_book(long)
    assert len(chunks) > 1 and all(c[1] == 1 for c in chunks)

def test_health(client):
    r = client.get('/health').json()
    assert r['ok'] and r['books'] == 2

def test_books_list(client):
    r = client.get('/books').json()
    assert {b['id'] for b in r} == {'b1', 'b2'}
    assert all('version' in b for b in r)

def test_pages(client):
    r = client.get('/books/b1/pages?start=1&count=1').json()
    assert len(r) == 1 and r[0]['page'] == 1

def test_pages_404(client):
    assert client.get('/books/nope/pages').status_code == 404

def test_quota_off_by_default(client, m):
    m.USER_DAILY = 0
    r = client.get('/quota', headers={'X-Device-Id': 'd1'}).json()
    assert r == {'limit': None, 'remaining': None}

def test_quota_read_does_not_consume(client, m):
    m.USER_DAILY = 3
    for _ in range(5):
        assert client.get('/quota', headers={'X-Device-Id': 'd1'}).json()['remaining'] == 3

def test_ask_consumes_quota(client, m):
    m.USER_DAILY = 3
    r = client.post('/ask', json={'question': 'نماز واجب است؟'}, headers={'X-Device-Id': 'd2'}).json()
    assert r['remaining'] == 2
    assert client.get('/quota', headers={'X-Device-Id': 'd2'}).json()['remaining'] == 2

def test_cached_answer_free_and_reports_remaining(client, m):
    m.USER_DAILY = 3
    h = {'X-Device-Id': 'd3'}
    client.post('/ask', json={'question': 'زکات گندم'}, headers=h)
    r = client.post('/ask', json={'question': 'زکات گندم'}, headers=h).json()
    assert r['cached'] is True and r['remaining'] == 2

def test_quota_exhausted_429(client, m):
    m.USER_DAILY = 1
    h = {'X-Device-Id': 'd4'}
    assert client.post('/ask', json={'question': 'نماز'}, headers=h).status_code == 200
    r = client.post('/ask', json={'question': 'بلوغ'}, headers=h)
    assert r.status_code == 429 and 'سهمیه' in r.json()['detail']
    assert client.get('/quota', headers=h).json()['remaining'] == 0

def test_global_limit(client, m):
    m.USER_DAILY = 0; m.GLOBAL_DAILY = 1
    assert client.post('/ask', json={'question': 'نماز'}, headers={'X-Device-Id': 'a'}).status_code == 200
    assert client.post('/ask', json={'question': 'بلوغ'}, headers={'X-Device-Id': 'b'}).status_code == 429

def test_ask_empty_400(client):
    assert client.post('/ask', json={'question': '   '}).status_code == 400

def test_ask_sources_and_context(client, m):
    m.USER_DAILY = 0; m.GLOBAL_DAILY = 0
    r = client.post('/ask', json={'question': 'زکات گندم'}).json()
    assert r['remaining'] is None
    assert any(s['book'] == 'b2' for s in r['sources'])
    assert 'کتاب زکات' in m._calls[-1]


def test_provider_order_glm_first_gemini_second(monkeypatch):
    monkeypatch.setenv('KETAB_DB', os.path.join(tempfile.mkdtemp(), 'state.db'))
    monkeypatch.setenv('KETAB_BOOKS', tempfile.mkdtemp())
    for k, v in {'PRIMARY_BASE_URL': 'https://p/v1', 'PRIMARY_API_KEY': 'k1', 'PRIMARY_MODELS': 'deepseek-a:free,deepseek-b:free',
                 'ALT_BASE_URL': 'https://a/v1', 'ALT_API_KEY': 'k2', 'ALT_MODEL': 'alt-model', 'GEMINI_API_KEY': 'k3',
                 'OPENROUTER_API_KEY': 'k4'}.items():
        monkeypatch.setenv(k, v)
    import app
    app = importlib.reload(app)
    tried = []
    def fake_alt(system, prompt, max_tokens, temp, json_mode, base=None, key=None, model=None, timeout=90):
        tried.append(model or app.ALT_MODEL)
        if model == '~deepseek/deepseek-flash-latest': return 'از جی‌ال‌ام'
        if model == 'deepseek-b:free': return 'از دیپ‌سیک دوم'
        raise ValueError('down')
    monkeypatch.setattr(app, 'gen_alt', fake_alt)
    monkeypatch.setattr(app, 'gen_gemini', lambda *a, **k: 'از جمینای')
    # GLM اول است و جواب می‌دهد؛ Gemini صدا زده نمی‌شود
    assert app.gen('s', 'p') == 'از جی‌ال‌ام' and app.LAST['provider'] == '~deepseek/deepseek-flash-latest' and tried == ['~deepseek/deepseek-flash-latest']
    # گسترش پرسش (JSON) GLM را رد می‌کند و Gemini اول است
    assert app._chain(json_mode=True)[0][0] == 'gemini'
    # GLM خراب شود → Gemini دوم جواب می‌دهد
    def glm_down(system, prompt, max_tokens, temp, json_mode, base=None, key=None, model=None, timeout=90):
        tried.append(model or app.ALT_MODEL)
        if model == 'deepseek-b:free': return 'از دیپ‌سیک دوم'
        raise ValueError('down')
    monkeypatch.setattr(app, 'gen_alt', glm_down)
    assert app.gen('s', 'p') == 'از جمینای' and app.LAST['provider'] == app.MODEL
    monkeypatch.setattr(app, 'gen_gemini', lambda *a, **k: (_ for _ in ()).throw(ValueError('down')))
    assert app.gen('s', 'p') == 'از دیپ‌سیک دوم'
    assert tried[-3:] == ['~deepseek/deepseek-flash-latest', 'deepseek-a:free', 'deepseek-b:free'] and app.LAST['provider'] == 'deepseek-b:free'
    for k in ('PRIMARY_BASE_URL', 'PRIMARY_API_KEY', 'PRIMARY_MODELS', 'ALT_BASE_URL', 'ALT_API_KEY', 'ALT_MODEL', 'OPENROUTER_API_KEY'):
        monkeypatch.delenv(k)


def test_free_model_429_skips_to_next(monkeypatch):
    monkeypatch.setenv('KETAB_DB', os.path.join(tempfile.mkdtemp(), 'state.db'))
    monkeypatch.setenv('KETAB_BOOKS', tempfile.mkdtemp())
    for k, v in {'PRIMARY_BASE_URL': 'https://p/v1', 'PRIMARY_API_KEY': 'k1', 'PRIMARY_MODELS': 'deepseek-a:free,deepseek-b:free',
                 'GEMINI_API_KEY': 'k3'}.items():
        monkeypatch.setenv(k, v)
    import app
    app = importlib.reload(app)
    calls = []
    def quota_alt(system, prompt, max_tokens, temp, json_mode, base=None, key=None, model=None, timeout=90):
        calls.append(model)
        if model == 'deepseek-a:free': raise ValueError('429 Too Many Requests')
        return 'از دیپ‌سیک دوم'
    monkeypatch.setattr(app, 'gen_alt', quota_alt)
    monkeypatch.setattr(app, 'gen_gemini', lambda *a, **k: (_ for _ in ()).throw(ValueError('down')))
    assert app.gen('s', 'p') == 'از دیپ‌سیک دوم'
    assert app.LAST['skip'].get('pri:deepseek-a:free', 0) > 0
    app.gen('s', 'p')  # deepseek-a کنار گذاشته شده؛ مستقیم سراغ دومی می‌رود
    assert calls == ['deepseek-a:free', 'deepseek-b:free', 'deepseek-b:free']
    for k in ('PRIMARY_BASE_URL', 'PRIMARY_API_KEY', 'PRIMARY_MODELS'):
        monkeypatch.delenv(k)


def test_gemini_timeout_skips_provider(monkeypatch):
    monkeypatch.setenv('KETAB_DB', os.path.join(tempfile.mkdtemp(), 'state.db'))
    monkeypatch.setenv('KETAB_BOOKS', tempfile.mkdtemp())
    monkeypatch.setenv('GEMINI_API_KEY', 'k3')
    import app, httpx
    app = importlib.reload(app)
    calls = []
    def slow_gemini(*a, **k):
        calls.append(1); raise httpx.ReadTimeout('slow')
    monkeypatch.setattr(app, 'gen_gemini', slow_gemini)
    monkeypatch.setattr(app, 'gen_alt', lambda *a, **k: 'از پشتیبان')
    app.ALT_KEY = app.ALT_BASE = app.ALT_MODEL = 'x'
    assert app.gen('s', 'p') == 'از پشتیبان'
    assert app.LAST['skip'].get('gemini:' + app.MODEL, 0) > 0
    app.gen('s', 'p')  # Gemini کنار گذاشته شده؛ دوباره صدا زده نمی‌شود
    assert len(calls) == 1


def test_expand_skipped_on_full_coverage(client, m, monkeypatch):
    called = []
    monkeypatch.setattr(m, 'expand', lambda q, h=None: called.append(q) or (q, []))
    sq, hits = m.retrieve('زکات گندم جو')
    assert hits and hits[0]['book'] == 'b2' and not called and sq == 'زکات گندم جو'
    assert 'expand_s' not in m.LAST.get('timing', {})

def test_expand_used_on_partial_coverage(m, monkeypatch):
    called = []
    monkeypatch.setattr(m, 'expand', lambda q, h=None: called.append(q) or (q, ['بلوغ']))
    m.retrieve('بچه چهارده ساله نماز بخواند')
    assert called

def test_followup_rewritten_with_history(client, m, monkeypatch):
    seen = []
    def fake_expand(q, h=None):
        seen.append(h); return 'زکات گندم چه شرطی دارد؟', ['زکات گندم']
    monkeypatch.setattr(m, 'expand', fake_expand)
    m.USER_DAILY = 0; m.GLOBAL_DAILY = 0
    r = client.post('/ask', json={'question': 'شرطش چیه؟', 'history': [{'q': 'زکات به گندم تعلق می‌گیرد؟', 'a': 'بله'}]}).json()
    assert seen and seen[0][0]['q'].startswith('زکات')
    assert r['question'] == 'زکات گندم چه شرطی دارد؟'
    assert any(s['book'] == 'b2' for s in r['sources'])
    assert 'گفتگوی قبلی' in m._calls[-1]

def test_cite_converts_numbers_and_filters_sources(m):
    ps = [{'book': 'b1', 'title': 'کتاب نماز', 'pages': [1], 'chapter': '', 'text': '', 'author': ''},
          {'book': 'b2', 'title': 'کتاب زکات', 'pages': [3, 4], 'chapter': '', 'text': '', 'author': ''}]
    ans, src = m.cite('زکات بر گندم است [۲]. شماره‌ی ساختگی [9].', ps)
    assert '(کتاب زکات، ص ۳–۴)' in ans and '[' not in ans
    assert src == [{'book': 'b2', 'title': 'کتاب زکات', 'page': 3}]

def test_cite_fallback_validates_page_refs(m):
    ps = [{'book': 'b1', 'title': 'کتاب نماز', 'pages': [1], 'chapter': '', 'text': '', 'author': ''}]
    _, src = m.cite('نماز واجب است (کتاب نماز، ص ۱) و (کتاب نماز، ص ۹۹).', ps)
    assert src == [{'book': 'b1', 'title': 'کتاب نماز', 'page': 1}]

def test_passages_include_neighbors_across_pages(m):
    m.build_index([{'id': 'c', 'title': 'ک', 'pages': [{'page': 1, 'text': 'الف ' * 130}, {'page': 2, 'text': 'هدف ویژه'}, {'page': 3, 'text': 'ادامه ' * 130}]}])
    hits = m.search('هدف ویژه')
    ps = m.passages(hits)
    assert ps[0]['pages'] == [1, 2, 3]

def test_cache_key_changes_with_prompt_and_books(m):
    k1 = m.cache_key('نماز', None)
    m.PROMPT_VER = 'other'
    assert m.cache_key('نماز', None) != k1

def test_quota_not_consumed_when_model_fails(client, m, monkeypatch):
    m.USER_DAILY = 3
    def boom(*a, **k): raise m.HTTPException(502, 'down')
    monkeypatch.setattr(m, 'gen', boom)
    h = {'X-Device-Id': 'd9'}
    assert client.post('/ask', json={'question': 'نماز'}, headers=h).status_code == 502
    assert client.get('/quota', headers=h).json()['remaining'] == 3


def test_health_reports_timing(client, m):
    m.USER_DAILY = 0; m.GLOBAL_DAILY = 0
    client.post('/ask', json={'question': 'زکات گندم'})
    h = client.get('/health').json()
    assert 'timing' in h and 'gen_s' in h['timing'] and 'total_s' in h['timing']
