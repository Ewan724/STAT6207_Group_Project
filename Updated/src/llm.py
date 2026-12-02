import hashlib, json, re
import requests

GENERIC_STOPWORDS = {"experience","experiences","skills","skill","work","team","ability","strong","good","excellent","responsible","develop","manage","build","support","knowledge","understanding"}

def prompt_hash(system_prompt, user_prompt, model):
    h = hashlib.sha256()
    h.update(model.encode()); h.update(b"\0")
    h.update(system_prompt.encode()); h.update(b"\0")
    h.update(user_prompt.encode())
    return h.hexdigest()

def call_ollama(base_url, model, system_prompt, user_prompt, options, timeout=300):
    url = base_url.rstrip('/') + '/api/chat'
    base = {
        "model": model,
        "messages": [{"role":"system","content":system_prompt},{"role":"user","content":user_prompt}],
        "stream": False,
        "options": dict(options),
    }
    last_err = None
    for payload in [dict(base, think=False), dict(base)]:
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            if r.status_code >= 400:
                last_err = RuntimeError(f"{r.status_code} {r.reason}: {r.text[:300]}")
                continue
            msg = r.json().get("message", {})
            content = msg.get("content", "") or msg.get("thinking", "") or ""
            return content, r.json()
        except Exception as e:
            last_err = e
    raise last_err or RuntimeError("ollama call failed")

def extract_json(text):
    if not text: return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```$", "", t)
    try: return json.loads(t, strict=False)
    except Exception: pass
    for s in [m.start() for m in re.finditer(r"\{", t)]:
        for e in range(len(t), s+1, -1):
            if t[e-1] != '}': continue
            try: return json.loads(t[s:e], strict=False)
            except Exception: continue
    return None

def normalize_keyword(kw):
    if kw is None: return None
    s = re.sub(r"\s+", " ", str(kw).replace("\n"," ")).strip(" -•,.;:/")
    return s

def valid_keyword_phrase(kw):
    if not kw: return False
    words = [w for w in re.split(r"\s+", kw) if w]
    if not (1 <= len(words) <= 5): return False
    if kw.lower() in GENERIC_STOPWORDS or len(kw) < 2: return False
    if any(p in kw for p in [". ", "!", "?"]): return False
    return True

def keyword_in_text(kw, text):
    k = kw.lower().strip()
    low = (text or "").lower()
    if not k: return False
    if k in low: return True
    abbr = {'gcp':'google cloud','aws':'amazon web services','k8s':'kubernetes','js':'javascript','ts':'typescript','ml':'machine learning','ai':'artificial intelligence','nlp':'natural language processing','sql':'structured query language','ui':'user interface','ux':'user experience','ci/cd':'continuous integration','cicd':'ci/cd','postgres':'postgresql','nodejs':'node.js','reactjs':'react','nextjs':'next.js','powerbi':'power bi','.net':'dotnet','p&l':'profit and loss','fp&a':'financial planning'}
    # Reverse lookup: a canonical form extracted by the LLM is grounded if any
    # of its common aliases appears in the source text.
    canonical_aliases = {
        'google cloud platform': ['gcp', 'google cloud'],
        'amazon web services': ['aws'],
        'machine learning': ['ml'],
        'artificial intelligence': ['ai'],
        'natural language processing': ['nlp'],
        'javascript': ['js'],
        'typescript': ['ts'],
        'kubernetes': ['k8s'],
        'postgresql': ['postgres'],
        'node.js': ['nodejs'],
        'react': ['reactjs', 'react.js'],
        'next.js': ['nextjs'],
        'power bi': ['powerbi'],
        'user interface': ['ui'],
        'user experience': ['ux'],
        'continuous integration': ['ci/cd', 'cicd'],
        'financial planning': ['fp&a'],
        'profit and loss': ['p&l'],
    }
    for alias in canonical_aliases.get(k, []):
        if alias in low: return True
    if k in abbr and abbr[k] in low: return True
    toks = [t for t in re.split(r"[^a-z0-9+#./&]+", k) if t]
    if toks and all(t in low for t in toks): return True
    if k.endswith('s') and len(k)>3 and k[:-1] in low: return True
    return False
