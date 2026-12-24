import os, re, json, math, glob, time, sqlite3, hashlib, collections
import httpx

HTTP = httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0))  # اتصال پایدار؛ برای هر فراخوانی TLS تازه ساخته نمی‌شود
from fastapi import FastAPI, HTTPException, Header, Query
from pydantic import BaseModel

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get('GEMINI_MODEL', 'gemini-3.1-flash-lite')
KEY = os.environ.get('GEMINI_API_KEY', '')
ALT_BASE = os.environ.get('ALT_BASE_URL', '').rstrip('/')
ALT_KEY = os.environ.get('ALT_API_KEY', '')
ALT_MODEL = os.environ.get('ALT_MODEL', '')
# مدل اصلی (OpenAI-compatible، مثلاً sandbase رایگان)؛ اگر خطا داد یا سهمیه‌اش پر شد → ALT → Gemini
PRI_BASE = os.environ.get('PRIMARY_BASE_URL', '').rstrip('/')
PRI_KEY = os.environ.get('PRIMARY_API_KEY', '')
PRI_MODEL = os.environ.get('PRIMARY_MODEL', '')
PRI_TIMEOUT = float(os.environ.get('PRIMARY_TIMEOUT', '30'))  # مدل رایگان گاهی صف دارد؛ زود سراغ پشتیبان برو
# OpenRouter GLM رایگان: مدل اول زنجیرهٔ پاسخ (تصمیم مالک، ۲۳ دسامبر)؛ کلید فقط در .env سرور
OR_BASE = os.environ.get('OPENROUTER_BASE_URL', 'https://openrouter.ai/api/v1').rstrip('/')
OR_KEY = os.environ.get('OPENROUTER_API_KEY', '')
OR_MODEL = os.environ.get('OPENROUTER_MODEL', '~deepseek/deepseek-flash-latest')
OR_TIMEOUT = float(os.environ.get('OPENROUTER_TIMEOUT', '25'))
USER_DAILY = int(os.environ.get('USER_DAILY_LIMIT', '0'))  # 0 = بدون محدودیت
GLOBAL_DAILY = int(os.environ.get('GLOBAL_DAILY_LIMIT', '0'))  # 0 = بدون محدودیت

def norm(s):
    """یکسان‌سازی حروف عربی/فارسی، حذف اعراب و کشیده؛ نیم‌فاصله به فاصله تبدیل می‌شود تا «نمازها» و «نماز ها» یکی شوند"""
    s = s.replace('\u200c', ' ').replace('\u0640', '')
    s = s.replace('ي', 'ی').replace('ى', 'ی').replace('ئ', 'ی').replace('ك', 'ک').replace('ة', 'ه').replace('ۀ', 'ه').replace('ؤ', 'و')
    s = re.sub('[أإآٱ]', 'ا', s)
    return re.sub('[\u064b-\u065f\u0670\u06d6-\u06ed]', '', s)

# پسوندهای جمع و ضمیر متصل؛ کلمهٔ اصلی هم همیشه نگه داشته می‌شود، پس حذف اشتباه فقط کمی نویز اضافه می‌کند
SUFFIXES = ('هایشان', 'هایتان', 'هایمان', 'هایی', 'هایم', 'هایت', 'هایش', 'های', 'ها', 'یشان', 'شان', 'ات', 'ان')
WORD = re.compile(r'\w+')

def forms(w):
    """شکل‌های قابل جستجوی یک کلمهٔ نرمال‌شده: خود کلمه، بدون «ال» آغازین، بدون پسوند جمع/ضمیر (ریشه حداقل ۳ حرف)"""
    out = [w]
    base = w[2:] if w.startswith('ال') and len(w) >= 5 else w
    if base != w: out.append(base)
    for suf in SUFFIXES:
        if base.endswith(suf) and len(base) - len(suf) >= 3:
            out.append(base[:-len(suf)]); break
    return out

def terms(s, drop_stop=False):
    toks = WORD.findall(norm(s))
    if drop_stop:
        kept = [w for w in toks if w not in STOP]
        toks = kept or toks
    return [f for w in toks for f in forms(w)]

STOP = set(norm(w) for w in ('نظر نویسنده درباره چیست چه چی چیه است بود در از به با که این آن را و یا هم برای چگونه چطور چرا کیست کی '
    'کرد کردن میگوید می شود گوید گفته دارد ها های حضرت علیه السلام آیا یعنی منظور توضیح بده بگو لطفا لطفاً مورد').split())

# books: books/<id>.json = {"id","title","author","pages":[{"page":n,"text":..}], "header_regex": optional}
BOOKS, CHUNKS = {}, []
TFS, LENS, DF = [], [], collections.Counter()
N, AVG = 1, 1

def chunk_book(b):
    """تکه‌تکه کردن صفحه‌های یک کتاب به قطعه‌های ~۴۵۰ نویسه‌ای: (کتاب، صفحه، متن، سرفصل).
    تکه‌ها به ترتیب کتاب پشت سر هم‌اند تا هنگام ساخت متن، تکهٔ قبل و بعد (حتی از صفحهٔ بعد) هم آورده شود."""
    out = []
    hdr = re.compile(b['header_regex'], re.M) if b.get('header_regex') else None
    for p in b['pages']:
        t = hdr.sub('', p['text']).strip() if hdr else p['text']
        ch = (p.get('chapter') or '').strip()
        buf = ''
        paras = []
        for x in [x for x in t.split('\n') if x.strip()]:
            paras += re.split(r'(?<=[.!؟?])\s+', x) if len(x) > 700 else [x]
        for para in paras:
            buf += para + ' '
            if len(buf) > 450: out.append((b['id'], p['page'], buf.strip(), ch)); buf = ''
        if buf.strip(): out.append((b['id'], p['page'], buf.strip(), ch))
    return out

def build_index(books):
    """ساخت ایندکس BM25 از فهرست کتاب‌ها (برای سرور و تست‌ها)"""
    global N, AVG, BOOKS_VER
    BOOKS.clear(); CHUNKS.clear(); TFS.clear(); LENS.clear(); DF.clear()
    for b in books:
        BOOKS[b['id']] = b; CHUNKS.extend(chunk_book(b))
    for c in CHUNKS:
        # سرفصل هم ایندکس می‌شود تا پرسش «احکام مسافر» به تکه‌های همان فصل برسد
        t = terms(c[2] + ' ' + c[3]); tf = collections.Counter(t)
        TFS.append(tf); LENS.append(len(t)); DF.update(tf.keys())
    N = max(len(CHUNKS), 1); AVG = (sum(LENS) / N) if LENS else 1
    BOOKS_VER = hashlib.sha256(''.join(f"{b['id']}:{b.get('_v', 0)};" for b in books).encode()).hexdigest()[:12]

BOOKS_VER = ''

def load_books(folder):
    out = []
    for f in sorted(glob.glob(os.path.join(folder, '*.json'))):
        b = json.load(open(f)); b['_v'] = int(os.path.getmtime(f)); out.append(b)
    return out

build_index(load_books(os.environ.get('KETAB_BOOKS', os.path.join(BASE, 'books'))))

def _hit(s, i):
    c = CHUNKS[i]
    return {'book': c[0], 'title': BOOKS[c[0]]['title'], 'page': c[1], 'score': round(s, 2), 'text': c[2], 'i': i}

def search(q, k=6, book=None):
    qs = list(dict.fromkeys(terms(q, drop_stop=True)))
    sc = []
    for i, tf in enumerate(TFS):
        if book and CHUNKS[i][0] != book: continue
        s = 0.0
        for w in qs:
            if w in tf:
                s += math.log(1 + (N - DF[w] + .5) / (DF[w] + .5)) * tf[w] * 2.2 / (tf[w] + 1.2 * (.25 + .75 * LENS[i] / AVG))
        if s > 0: sc.append((s, i))
    sc.sort(reverse=True)
    return [_hit(s, i) for s, i in sc[:k]]

def coverage(q, hit):
    """چه نسبتی از کلمه‌های معنادار پرسش در این تکه آمده"""
    qs = [w for w in dict.fromkeys(WORD.findall(norm(q))) if w not in STOP]
    if not qs: return 0.0
    tf = TFS[hit['i']]
    return sum(1 for w in qs if any(f in tf for f in forms(w))) / len(qs)

db = sqlite3.connect(os.environ.get('KETAB_DB', os.path.join(BASE, 'state.db')), check_same_thread=False)
db.execute('create table if not exists usage(day text, device text, n int, primary key(day,device))')
db.execute('create table if not exists cache(h text primary key, answer text, sources text, ts int)')
db.commit()

def today(): return time.strftime('%Y-%m-%d', time.gmtime())

def quota_left(device):
    """سهمیه باقی‌مانده امروز بدون مصرف؛ None یعنی سهمیه خاموش است"""
    if not USER_DAILY: return None
    row = db.execute('select n from usage where day=? and device=?', (today(), device)).fetchone()
    return max(USER_DAILY - (row[0] if row else 0), 0)

def bump(device):
    """ثبت یک پرسش مصرف‌شده (بعد از پاسخ موفق)"""
    db.execute('insert into usage values(?,?,1) on conflict(day,device) do update set n=n+1', (today(), device)); db.commit()
    left = quota_left(device)
    return left

SYSTEM = (
    'تو پژوهشگری دقیق و امانت‌دار در کتاب‌های امام احمدالحسن ع و انصار ایشان هستی. فقط از متن‌های شماره‌دار داده‌شده استفاده کن و از دانسته‌های بیرونی چیزی اضافه نکن.\n'
    '۱) اول بفهم کاربر دقیقاً چه می‌خواهد. اگر پرسش چند معنا دارد (مثلاً منظور از «نماز» نماز یومیه است یا نماز آیات)، در یک جمله بگو کدام برداشت را پاسخ می‌دهی و اگر متن‌ها برداشت دیگر را هم پوشش می‌دهند، کوتاه به آن هم اشاره کن.\n'
    '۲) اگر متن صریحاً پاسخ داده، همان را دقیق و امانت‌دارانه بگو.\n'
    '۳) اگر پاسخ صریح نیست ولی مقدمات لازم در متن‌ها هست، قدم‌به‌قدم استدلال کن و آن بخش را با برچسب «برداشت (نص صریح نیست):» از نقل مستقیم جدا کن. '
    'به همه شرایط و استثناهای متن توجه کن؛ اگر حکم به حالت فرد بستگی دارد، حالت‌ها را جدا بگو و بیش از متن تعمیم نده. '
    'یادت باشد فقط بخشی از کتاب‌ها را می‌بینی؛ ممکن است استثنایی در جای دیگر باشد، پس برداشت را قطعی جلوه نده.\n'
    '۴) اگر متن‌ها با هم فرق دارند، هر دو را با منبعشان بیاور و آن‌ها را درهم نیامیز.\n'
    '۵) بعد از هر مطلب، شمارهٔ متن منبع را در کروشه بیاور، مثل [۲] یا [۱، ۴]. فقط به شماره‌هایی ارجاع بده که واقعاً آن مطلب در آن‌ها آمده است.\n'
    '۶) اگر متن‌ها برای پاسخ کافی نیست، صریح بگو «در این کتاب‌ها پیدا نشد» و حدس نزن.\n'
    'پاسخ فارسی و روان باشد: اول جمع‌بندی کوتاه، بعد توضیح.')

EXPAND = ('تو به یک موتور جستجوی کلیدواژه‌ای در کتاب‌های اعتقادی، تفسیری، تاریخی و فقهی شیعه کمک می‌کنی. ورودی: گفتگوی قبلی (اگر باشد) و آخرین پرسش کاربر.\n'
          '۱) «question»: آخرین پرسش را به یک پرسش کامل و مستقل فارسی بازنویسی کن که بدون گفتگوی قبلی هم فهمیده شود (ضمیرها و «این»، «اون»، «دلیلش» را با موضوع واقعی جایگزین کن). '
          'اگر پرسش خودش مستقل است یا ربطی به گفتگوی قبلی ندارد، همان را برگردان.\n'
          '۲) «queries»: ۳ تا ۴ عبارت جستجوی کوتاه بساز: مفهوم اصطلاحی کتاب‌ها، مترادف‌ها و واژه‌های عربی/فارسی مرتبط. '
          'مثال‌ها: «بچه ۱۴ ساله نماز» → «سن بلوغ»، «نشانه‌های بلوغ»، «تکلیف»؛ «چرا امام غایب شد» → «علت غیبت»، «غیبت امام مهدی»، «حکمت غیبت»؛ '
          '«مسافر روزه» → «روزه مسافر»، «حد ترخص»، «قصر و افطار».\n'
          'فقط JSON برگردان: {"question": "...", "queries": ["...", "..."]}')

def gen_alt(system, prompt, max_tokens, temp, json_mode, base=None, key=None, model=None, timeout=90):
    base, key, model = base or ALT_BASE, key or ALT_KEY, model or ALT_MODEL
    body = {'model': model, 'temperature': temp, 'max_tokens': max_tokens + 2000,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}]}
    if os.environ.get('PRIMARY_THINKING', 'off') == 'off':
        if 'deepseek' in model.lower():
            body['thinking'] = {'type': 'disabled'}  # بدون استدلال: سریع‌تر و توکن کمتر
            body['max_tokens'] = max_tokens + 500
        elif 'glm' in model.lower():
            body['reasoning'] = {'effort': 'low'}  # GLM-5.3: استدلال اجباری است؛ enabled=False خطای 400 می‌دهد
    resp = HTTP.post(base + '/chat/completions', json=body, timeout=timeout,
                     headers={'Authorization': 'Bearer ' + key, 'User-Agent': 'curl/8.5.0'})
    resp.raise_for_status()
    r = resp.json()
    t = (r['choices'][0]['message'].get('content') or '').strip()
    if not t: raise ValueError('empty')
    if json_mode:
        m = re.search(r'[\[{].*[\]}]', t, re.S)
        if not m: raise ValueError('nojson')
        t = m.group(0)
    return t

def gen_gemini(system, prompt, max_tokens, temp, json_mode, timeout=30):
    cfg = {'temperature': temp, 'maxOutputTokens': max_tokens}
    if json_mode: cfg['responseMimeType'] = 'application/json'
    body = {'systemInstruction': {'parts': [{'text': system}]}, 'contents': [{'role': 'user', 'parts': [{'text': prompt}]}], 'generationConfig': cfg}
    resp = HTTP.post(f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent',
                     json=body, timeout=timeout, headers={'x-goog-api-key': KEY})
    resp.raise_for_status()
    r = resp.json()
    return r['candidates'][0]['content']['parts'][0]['text']

LAST = {'provider': '', 'err': ''}
def _err(e): return (repr(e) + ' ' + (e.read()[:200].decode('utf-8','replace') if hasattr(e, 'read') else ''))[:300]
def _skippable(e):
    err = _err(e).lower()
    return isinstance(e, httpx.TimeoutException) or 'timeout' in err or '429' in err or '503' in err

def _chain(json_mode=False):
    # ترتیب (تصمیم مالک، ۲۳ دسامبر): OpenRouter GLM رایگان ← Gemini مستقیم ← Sandbase (DeepSeek) ← ALT.
    # وقتی سهمیهٔ رایگان تمام شود (429) آن مدل ۳۰ دقیقه کنار گذاشته می‌شود و بعدی جواب می‌دهد.
    # گسترش پرسش (JSON) روی Gemini می‌ماند: هم JSON مطمئن‌تر است، هم سهمیهٔ ۵۰/روز GLM فقط برای پاسخ خرج می‌شود.
    stages = []
    pri = [m.strip() for m in os.environ.get('PRIMARY_MODELS', '').split(',') if m.strip()] or ['deepseek/deepseek-v4.1-flash-1214:free', 'deepseek/deepseek-v4.1-flash:free']
    if OR_KEY and not json_mode: stages.append(('or', OR_MODEL, OR_TIMEOUT))
    if KEY: stages.append(('gemini', MODEL, 30))
    if PRI_KEY and PRI_BASE:
        stages += [('pri', m, 15) for m in pri if not (json_mode and 'deepseek' in m.lower())]
    if ALT_KEY and ALT_BASE and ALT_MODEL: stages.append(('alt', ALT_MODEL, 8))
    return stages

def gen(system, prompt, max_tokens=900, temp=0.2, json_mode=False):
    skips = LAST.setdefault('skip', {})
    for kind, model, timeout in _chain(json_mode):
        key = f'{kind}:{model}'
        if time.time() < skips.get(key, 0): continue
        try:
            if kind == 'gemini':
                t = gen_gemini(system, prompt, max_tokens, temp, json_mode, timeout)
            elif kind == 'alt':
                t = gen_alt(system, prompt, max_tokens, temp, json_mode, timeout=timeout)
            elif kind == 'or':
                t = gen_alt(system, prompt, max_tokens, temp, json_mode, OR_BASE, OR_KEY, model, timeout)
            else:
                t = gen_alt(system, prompt, max_tokens, temp, json_mode, PRI_BASE, PRI_KEY, model, timeout)
            LAST['provider'] = model; return t
        except Exception as e:
            LAST['err'] = _err(e); print(f'{key} failed:', LAST['err'], flush=True)
            if '404' in LAST['err']: skips[key] = time.time() + 3600
            elif '429' in LAST['err']: skips[key] = time.time() + 1800
            elif _skippable(e): skips[key] = time.time() + 600
    if not (KEY or ALT_KEY or PRI_KEY or OR_KEY): raise HTTPException(503, 'کلید هوش مصنوعی روی سرور تنظیم نشده.')
    raise HTTPException(502, 'هوش مصنوعی فعلاً در دسترس نیست؛ نتایج جستجو را ببینید.')

FA_DIG = str.maketrans('۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩', '01234567890123456789')

def history_text(history):
    lines = []
    for t in history[-3:]:
        lines.append(f"کاربر: {t.get('q', '')[:300]}")
        if t.get('a'): lines.append(f"پاسخ: {re.sub(r'\\s+', ' ', t['a'])[:500]}")
    return '\n'.join(lines)

def expand(q, history=None):
    """یک فراخوانی کوچک مدل: پرسش مستقل (با حل ارجاع به گفتگوی قبلی) + عبارت‌های جستجو"""
    prompt = (f'گفتگوی قبلی:\n{history_text(history)}\n\n' if history else '') + f'آخرین پرسش: {q}'
    try:
        x = json.loads(gen(EXPAND, prompt, 300, 0, True))
        if isinstance(x, list): return q, [str(i) for i in x if isinstance(i, str)][:4]
        sq = str(x.get('question') or '').strip() or q
        return sq[:500], [str(i) for i in (x.get('queries') or []) if isinstance(i, str)][:4]
    except Exception:
        return q, []

def retrieve(q, book=None, k=10, history=None):
    """جستجوی ترکیبی: پرسش اصلی + پرسش بازنویسی‌شده + عبارت‌های گسترش‌یافته، ادغام با Reciprocal Rank Fusion.
    برمی‌گرداند: (پرسش مستقل، تکه‌ها)"""
    t0 = time.time(); direct = search(q, 15, book); LAST['timing'] = {'search_s': round(time.time() - t0, 2)}
    # گسترش فقط وقتی حذف می‌شود که گفتگوی قبلی در کار نباشد و بهترین تکه همهٔ کلمه‌های پرسش را داشته باشد.
    if not history and direct and coverage(q, direct[0]) >= 0.999 and len(WORD.findall(q)) >= 3:
        sq, lists = q, [direct]
    else:
        t0 = time.time(); sq, exps = expand(q, history); LAST['timing']['expand_s'] = round(time.time() - t0, 2)
        lists = [direct]
        if sq != q: lists.append(search(sq, 15, book))
        lists += [search(e, 8, book) for e in exps]
    score, item = {}, {}
    for li, hits in enumerate(lists):
        w = 1.5 if li == 0 or (li == 1 and sq != q) else 1.0
        for r, h in enumerate(hits):
            score[h['i']] = score.get(h['i'], 0) + w / (60 + r); item[h['i']] = h
    ranked = [item[i] for i in sorted(score, key=score.get, reverse=True)]
    # تنوع: وقتی کتاب مشخص نشده، از یک کتاب بیش از ۴ تکه نیاید تا دیدگاه کتاب‌های دیگر هم دیده شود
    out, per = [], collections.Counter()
    for h in ranked:
        if not book and per[h['book']] >= 4: continue
        per[h['book']] += 1; out.append(h)
        if len(out) >= k: break
    return sq, out

def passages(hits, top_neighbors=5, budget=9000):
    """تکه‌های برتر را با تکهٔ قبل و بعدشان (هم‌کتاب، حتی از صفحهٔ مجاور) به قطعه‌های پیوسته تبدیل می‌کند."""
    want = []
    for r, h in enumerate(hits):
        i = h['i']; ids = [i]
        if r < top_neighbors:
            ids = [j for j in (i - 1, i, i + 1) if 0 <= j < len(CHUNKS) and CHUNKS[j][0] == h['book']]
        want.append(ids)
    seen, groups = set(), []
    for ids in want:
        ids = [j for j in ids if j not in seen]
        if not ids: continue
        seen.update(ids)
        # اگر به گروهی موجود چسبیده است، به آن بپیوندد
        for g in groups:
            if CHUNKS[g[0]][0] == CHUNKS[ids[0]][0] and (ids[0] == g[-1] + 1 or ids[-1] == g[0] - 1):
                g[:] = sorted(set(g) | set(ids)); break
        else:
            groups.append(sorted(ids))
    out, used = [], 0
    for g in groups:
        text = ' '.join(CHUNKS[j][2] for j in g)
        if used + len(text) > budget and out: break
        used += len(text)
        c0 = CHUNKS[g[0]]
        pages_ = sorted({CHUNKS[j][1] for j in g})
        out.append({'book': c0[0], 'title': BOOKS[c0[0]]['title'], 'pages': pages_, 'chapter': c0[3], 'text': text,
                    'author': BOOKS[c0[0]].get('author', '')})
    return out

def context(ps):
    blocks = []
    for n, p in enumerate(ps, 1):
        pg = str(p['pages'][0]) if len(p['pages']) == 1 else f"{p['pages'][0]}–{p['pages'][-1]}"
        head = f"[{n}] {p['title']}، صفحه {pg}" + (f"، فصل: {p['chapter']}" if p['chapter'] else '') + (f"، نویسنده: {p['author']}" if p['author'] else '')
        blocks.append(f"{head}\n{p['text']}")
    return '\n\n'.join(blocks)

CITE = re.compile(r'\[\s*([0-9۰-۹٠-٩][0-9۰-۹٠-٩\s,،و\-–]*)\]')

def cite(ans, ps):
    """ارجاع‌های [n] را به (کتاب، ص X) تبدیل می‌کند و فقط منابعی را برمی‌گرداند که واقعاً در پاسخ آمده‌اند.
    شماره‌ای که در متن‌ها نبوده حذف می‌شود."""
    used = []
    def fa(n): return str(n).translate(str.maketrans('0123456789', '۰۱۲۳۴۵۶۷۸۹'))
    def rep(m):
        nums = [int(x) for x in re.findall(r'\d+', m.group(1).translate(FA_DIG))]
        parts = []
        for n in nums:
            if 1 <= n <= len(ps):
                p = ps[n - 1]
                if n not in used: used.append(n)
                pg = fa(p['pages'][0]) if len(p['pages']) == 1 else f"{fa(p['pages'][0])}–{fa(p['pages'][-1])}"
                parts.append(f"{p['title']}، ص {pg}")
        return f" ({'؛ '.join(dict.fromkeys(parts))})" if parts else ''
    out = re.sub(r'\s+(?=[.،؛!؟])', '', re.sub(r' {2,}', ' ', CITE.sub(rep, ans)))
    src = [{'book': ps[n - 1]['book'], 'title': ps[n - 1]['title'], 'page': ps[n - 1]['pages'][0]} for n in used]
    if not src:
        # مدل به شماره ارجاع نداده (مثلاً مدل پشتیبان)؛ ارجاع‌های «(کتاب، ص N)» معتبر را نگه دار
        valid = {(p['title'], pg): p for p in ps for pg in p['pages']}
        for t, pg in re.findall(r'\(([^()،]+)،\s*ص\s*([0-9۰-۹]+)', ans):
            k = (t.strip(), int(pg.translate(FA_DIG)))
            if k in valid: src.append({'book': valid[k]['book'], 'title': k[0], 'page': k[1]})
        if not src and 'پیدا نشد' not in ans:
            src = [{'book': p['book'], 'title': p['title'], 'page': p['pages'][0]} for p in ps[:3]]
    seen, uniq = set(), []
    for s in src:
        if (s['book'], s['page']) not in seen: seen.add((s['book'], s['page'])); uniq.append(s)
    return out.strip(), uniq

def gemini(prompt):
    return gen(SYSTEM, prompt, 1400)

PROMPT_VER = hashlib.sha256((SYSTEM + EXPAND).encode()).hexdigest()[:8]
CACHE_TTL = int(os.environ.get('CACHE_TTL_DAYS', '30')) * 86400

app = FastAPI(title='Ketab AI')

@app.get('/health')
def health(): return {'ok': True, 'books': len(BOOKS), 'chunks': len(CHUNKS), 'model': (_chain()[0][1] if _chain() else MODEL), 'fallback': [m for _, m, _ in _chain()[1:]], 'last': LAST['provider'], 'primary_error': LAST['err'], 'key': bool(KEY), 'timing': LAST.get('timing', {})}

@app.get('/books')
def books(): return [{'id': b['id'], 'title': b['title'], 'author': b.get('author', ''), 'source': b.get('source', ''), 'pages': len(b['pages']), 'version': b.get('_v', 0)} for b in BOOKS.values()]

@app.get('/books/{bid}/pages')
def pages(bid: str, start: int = 1, count: int = Query(10, le=50)):
    b = BOOKS.get(bid) or (_ for _ in ()).throw(HTTPException(404, 'not found'))
    return [p for p in b['pages'] if start <= p['page'] < start + count]

@app.get('/search')
def do_search(q: str, k: int = Query(10, le=30), book: str | None = None): return search(q, k, book)

class Turn(BaseModel):
    q: str
    a: str = ''

class Ask(BaseModel):
    question: str
    book: str | None = None
    history: list[Turn] = []

def check_quota(device):
    """فقط بررسی؛ مصرف بعد از پاسخ موفق ثبت می‌شود تا خطای مدل سهمیهٔ کاربر را نسوزاند"""
    tot = db.execute('select coalesce(sum(n),0) from usage where day=?', (today(),)).fetchone()[0]
    if GLOBAL_DAILY and tot >= GLOBAL_DAILY: raise HTTPException(429, 'سقف روزانه سرویس پر شده؛ فردا دوباره امتحان کنید.')
    left = quota_left(device)
    if left is not None and left <= 0: raise HTTPException(429, f'سهمیه امروز شما ({USER_DAILY} پرسش) تمام شده.')

def cache_key(q, book):
    return hashlib.sha256(f'{" ".join(WORD.findall(norm(q)))}|{book}|{PROMPT_VER}|{BOOKS_VER}'.encode()).hexdigest()

def cache_get(h):
    row = db.execute('select answer, sources, ts from cache where h=?', (h,)).fetchone()
    if row and time.time() - row[2] < CACHE_TTL: return row[0], json.loads(row[1])
    return None

@app.post('/ask')
def ask(a: Ask, x_device_id: str = Header('anon')):
    q = a.question.strip()[:500]
    if not q: raise HTTPException(400, 'empty')
    history = [t.model_dump() for t in a.history if t.q.strip()][-3:]
    if not history:
        hit = cache_get(cache_key(q, a.book))
        if hit: return {'answer': hit[0], 'sources': hit[1], 'cached': True, 'remaining': quota_left(x_device_id)}
    check_quota(x_device_id)
    sq, hits = retrieve(q, a.book, history=history)
    if history and sq != q:
        hit = cache_get(cache_key(sq, a.book))
        if hit: return {'answer': hit[0], 'sources': hit[1], 'cached': True, 'remaining': quota_left(x_device_id), 'question': sq}
    if not hits: return {'answer': 'در کتاب‌ها مطلبی درباره این پرسش پیدا نشد.', 'sources': [], 'remaining': quota_left(x_device_id)}
    ps = passages(hits)
    conv = (f'گفتگوی قبلی (فقط برای فهم منظور کاربر، نه منبع):\n{history_text(history)}\n\n' if history else '')
    ask_line = f'پرسش: {q}' + (f'\n(یعنی: {sq})' if sq != q else '')
    t0 = time.time(); raw = gemini(f'متن‌های کتاب:\n{context(ps)}\n\n{conv}{ask_line}')
    LAST.setdefault('timing', {})['gen_s'] = round(time.time() - t0, 2)
    LAST['timing']['total_s'] = round(LAST['timing'].get('search_s', 0) + LAST['timing'].get('expand_s', 0) + LAST['timing']['gen_s'], 2)
    ans, src = cite(raw, ps)
    left = bump(x_device_id)
    # فقط پاسخ مدل اصلی کش می‌شود تا پاسخ ضعیف‌تر مدل پشتیبان ماندگار نشود
    chain = _chain()
    if not chain or LAST['provider'] == chain[0][1]:
        db.execute('insert or replace into cache values(?,?,?,?)', (cache_key(sq, a.book), ans, json.dumps(src, ensure_ascii=False), int(time.time()))); db.commit()
    res = {'answer': ans, 'sources': src, 'remaining': left}
    if sq != q: res['question'] = sq
    return res

@app.get('/quota')
def quota(x_device_id: str = Header('anon')):
    left = quota_left(x_device_id)
    return {'limit': USER_DAILY or None, 'remaining': left}
