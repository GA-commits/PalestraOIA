import sys, os, json, time, hmac, hashlib, base64, subprocess, importlib, importlib.util, uuid, io, threading, traceback, ctypes, socket
IN_COLAB = 'google.colab' in sys.modules

def _assicura(pacchetti):
    mancanti = [p for p, m in pacchetti if importlib.util.find_spec(m) is None]
    if mancanti:
        print('Installo i pacchetti mancanti:', ', '.join(mancanti))
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *mancanti], check=False)
        importlib.invalidate_caches()

_assicura([('numpy', 'numpy'), ('pandas', 'pandas'), ('scikit-learn', 'sklearn'), ('scipy', 'scipy'),
           ('pillow', 'PIL'), ('matplotlib', 'matplotlib')])

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    salva_progressi_su_drive
except NameError:
    salva_progressi_su_drive = False

if IN_COLAB and salva_progressi_su_drive:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/OIA_allenamento'
else:
    BASE = os.path.abspath('oia_allenamento')
os.makedirs(BASE, exist_ok=True)

# ---------------------------------------------------------------- controllo dell'output
def controlla_output(percorso, n_righe, valori_ammessi=None, n_colonne=1):
    """Restituisce la lista degli errori di formato (vuota = tutto a posto)."""
    errori = []
    if not os.path.exists(percorso):
        return [f'Il file {percorso} non esiste.']
    with open(percorso) as f:
        righe = f.read().splitlines()
    while righe and righe[-1].strip() == '':
        righe.pop()
    if len(righe) != n_righe:
        errori.append(f'Il file ha {len(righe)} righe, ne servono esattamente {n_righe}.')
    for i, r in enumerate(righe[:n_righe]):
        campi = r.split()
        if len(campi) != n_colonne:
            errori.append(f'Riga {i+1}: {len(campi)} valori invece di {n_colonne} → "{r[:40]}"')
        elif valori_ammessi is not None and any(c not in valori_ammessi for c in campi):
            errori.append(f'Riga {i+1}: valore non ammesso → "{r[:40]}"')
        if len(errori) >= 5:
            errori.append('… (mi fermo ai primi errori)')
            break
    return errori

# ---------------------------------------------------------------- base delle gare simulate
class _Gara:
    nome = 'Gara'
    chiave = 'G?'
    n_colonne = 1
    valori = None

    def __init__(self):
        self.cartella = os.path.join(BASE, self.nome.lower())
        os.makedirs(self.cartella, exist_ok=True)
        self._ultima = None
        self._k = 0

    def richiedi_input(self):
        """Come il pulsante "Richiedi nuovo input": genera un nuovo file e ne restituisce il percorso."""
        self._k += 1
        percorso, verita, n = self._nuovo_input(self._k)
        self._ultima = (percorso, verita, n)
        print(f'📥 Nuovo input n. {self._k}: {percorso} ({n} righe)')
        return percorso

    def consegna(self, percorso_output):
        if self._ultima is None:
            return {'ok': False, 'punteggio': 0.0, 'errori': ['Prima chiama richiedi_input().']}
        _, verita, n = self._ultima
        errori = controlla_output(percorso_output, n, self.valori, self.n_colonne)
        if errori:
            return {'ok': False, 'punteggio': 0.0, 'errori': errori}
        with open(percorso_output) as f:
            righe = [r for r in f.read().splitlines() if r.strip()]
        p = round(float(self._punteggio(righe, verita)), 2)
        return {'ok': True, 'punteggio': p, 'errori': [], 'commento': self._commento(righe, verita)}

    def _commento(self, righe, verita):
        return ''

def _scrivi_righe(percorso, righe):
    with open(percorso, 'w') as f:
        f.write('\n'.join(righe) + '\n')

def scrivi_output(percorso, valori):
    """Scrive un valore (o una lista di valori) per riga, separati da spazi."""
    righe = [' '.join(str(int(x)) for x in v) if np.ndim(v) else str(int(v)) for v in valori]
    _scrivi_righe(percorso, righe)
    return percorso

# ---------------------------------------------------------------- 1. Alluvione (simulata)
class AlluvioneSim(_Gara):
    """Simulatore di "Alluvione" (selezione 2025–26): 30 voti → materia 0..9."""
    nome, chiave, valori = 'Alluvione', 'G1', [str(i) for i in range(10)]

    def __init__(self, n_train=100000, n_test=10000, seed=2025):
        super().__init__()
        r = np.random.default_rng(seed)
        self._r = np.random.default_rng(seed + 1)
        self._gen_b = r.normal(0, 0.5, 30)
        self._ab = r.normal(0, 0.55, (10, 30))
        self._dm = r.normal(0, 0.35, 10)
        self.n_test = n_test
        X, y = self._genera(n_train, r)
        self.training = os.path.join(self.cartella, 'training_data.txt')
        np.savetxt(self.training, np.column_stack([X, y]), fmt=['%.1f'] * 30 + ['%d'])

    def _genera(self, n, r):
        y = r.integers(0, 10, n)
        diff = r.normal(6.3, 0.8, (n, 1)) + self._dm[y][:, None]
        X = diff + self._gen_b + self._ab[y] + r.normal(0, 1.0, (n, 30))
        return np.clip(np.round(X * 2) / 2, 2, 10), y

    def _nuovo_input(self, k):
        X, y = self._genera(self.n_test, self._r)
        p = os.path.join(self.cartella, f'input_{k}.txt')
        np.savetxt(p, X, fmt='%.1f')
        return p, y, self.n_test

    def _punteggio(self, righe, y):
        return 100 * np.mean(np.array([int(r) for r in righe]) == y)

# ---------------------------------------------------------------- 2. Roshambo (simulata)
class RoshamboSim(_Gara):
    """Simulatore di "Roshambo" (finale 2025–26): 30 mosse permutate → giocatore 0..9. Punteggio 100·acc⁵."""
    nome, chiave, valori = 'Roshambo', 'G2', [str(i) for i in range(10)]

    def __init__(self, n_train=100000, n_test=10000, seed=2026):
        super().__init__()
        r = np.random.default_rng(seed)
        self._r = np.random.default_rng(seed + 1)
        self._p0 = r.dirichlet(np.ones(3), 10)
        self._T = r.dirichlet(np.ones(3) * 0.6, (10, 3))
        self._sigma = r.permutation(30)
        self.n_test = n_test
        M, g = self._genera(n_train, r)
        self.training = os.path.join(self.cartella, 'training_data.txt')
        np.savetxt(self.training, np.column_stack([M, g]), fmt='%d')

    def _genera(self, n, r):
        g = r.integers(0, 10, n)
        m = np.empty((n, 30), dtype=int)
        m[:, 0] = (r.random((n, 1)) > np.cumsum(self._p0[g], 1)).sum(1)
        for t in range(1, 30):
            pr = self._T[g, m[:, t - 1]]
            m[:, t] = (r.random((n, 1)) > np.cumsum(pr, 1)).sum(1)
        m = np.minimum(m, 2)
        P = np.empty_like(m)
        P[:, self._sigma] = m          # la giocata i finisce in posizione sigma[i]
        return P, g

    def _nuovo_input(self, k):
        M, g = self._genera(self.n_test, self._r)
        p = os.path.join(self.cartella, f'roshambo_input_{k}.txt')
        np.savetxt(p, M, fmt='%d')
        return p, g, self.n_test

    def _punteggio(self, righe, g):
        acc = np.mean(np.array([int(x) for x in righe]) == g)
        return 100 * acc ** 5

    def _commento(self, righe, g):
        acc = np.mean(np.array([int(x) for x in righe]) == g)
        return f"Accuratezza {100*acc:.2f}% → con la quinta potenza diventa {100*acc**5:.2f} punti."

    def controlla_ordine(self, ordine):
        """True se `ordine` (lista delle 30 colonne nell'ordine temporale) è corretto, anche al contrario."""
        o = list(ordine)
        vero = list(self._sigma)
        return o == vero or o == vero[::-1]

# ---------------------------------------------------------------- 3. Olinfo Tagger (simulata)
TAGS = ['math', 'greedy', 'dp', 'strings', 'data_structures', 'binary_search', 'graphs']
_SNIP = {
    0: ['long long v{a} = __gcd(v{b}, v{c});', 'v{a} = (v{a} * v{b}) % MOD;', 'const long long MOD = 1e9 + 7;',
        'for (long long v{a} = 2; v{a} * v{a} <= v{b}; v{a}++) if (v{b} % v{a} == 0) v{c}++;', 'v{a} = pow(v{b}, 2) + sqrt(v{c});',
        'long long v{a} = v{b} / v{c} * v{d};'],
    1: ['sort(v{a}.begin(), v{a}.end());', 'sort(v{a}.begin(), v{a}.end(), greater<int>());', 'v{a} += max(0, v{b}[v{c}] - v{d});',
        'if (v{a} + v{b}[v{c}] <= v{d}) {{ v{a} += v{b}[v{c}]; v{e}++; }}'],
    2: ['vector<long long> v{a}(v{b} + 1, 0);', 'v{a}[v{b}] = max(v{a}[v{b}], v{a}[v{b} - v{c}] + v{d});', 'memset(v{a}, -1, sizeof v{a});',
        'v{a}[v{b}][v{c}] = min(v{a}[v{b} - 1][v{c}], v{a}[v{b}][v{c} - 1]) + v{d};', 'if (v{a}[v{b}] != -1) return v{a}[v{b}];'],
    3: ['string v{a}; cin >> v{a};', "if (v{a}[v{b}] == 'a') v{c}++;", 'v{a} = v{b}.substr(v{c}, v{d});',
        'for (char v{a} : v{b}) v{c}[v{a} - \'a\']++;', 'reverse(v{a}.begin(), v{a}.end());', 'getline(cin, v{a});'],
    4: ['priority_queue<int> v{a};', 'set<int> v{a}; v{a}.insert(v{b});', 'map<int, int> v{a}; v{a}[v{b}]++;', 'stack<int> v{a};',
        'v{a}[v{b}] = v{a}[2 * v{b}] + v{a}[2 * v{b} + 1];', 'for (; v{a} <= v{b}; v{a} += v{a} & -v{a}) v{c}[v{a}] += v{d};'],
    5: ['auto v{a} = lower_bound(v{b}.begin(), v{b}.end(), v{c});', 'while (v{a} < v{b}) {{ int v{c} = (v{a} + v{b}) / 2;',
        'int v{a} = upper_bound(v{b}.begin(), v{b}.end(), v{c}) - v{b}.begin();', 'if (check(v{a})) v{b} = v{a}; else v{c} = v{a} + 1;'],
    6: ['vector<vector<int>> v{a}(v{b});', 'v{a}[v{b}].push_back(v{c});', 'queue<int> v{a}; v{a}.push(v{b});',
        'void dfs(int v{a}) {{ v{b}[v{a}] = true; for (int v{c} : v{d}[v{a}]) if (!v{b}[v{c}]) dfs(v{c}); }}',
        'vector<bool> v{a}(v{b}, false);', 'v{a}[v{b}] = min(v{a}[v{b}], v{a}[v{c}] + v{d});'],
}
_NEUTRI = ['int v{a}; cin >> v{a};', 'vector<int> v{a}(v{b});', 'for (int v{a} = 0; v{a} < v{b}; v{a}++) cin >> v{c}[v{a}];',
           'cout << v{a} << endl;', 'long long v{a} = 0;', 'if (v{a} > v{b}) swap(v{a}, v{b});', 'v{a} = max(v{a}, v{b});',
           'ios::sync_with_stdio(false);', 'for (int v{a} = 0; v{a} < v{b}; v{a}++) {{ v{c} += v{d}[v{a}]; }}']
_PRIORI = np.array([.30, .30, .25, .15, .22, .12, .20])

class TaggerSim(_Gara):
    """Simulatore (con codice sintetico) di "Olinfo Tagger": sorgente C++ → 7 tag 0/1."""
    nome, chiave, valori, n_colonne = 'Tagger', 'G3', ['0', '1'], 7

    def __init__(self, n_train=10000, n_test=6000, n_richiesta=4000, seed=7):
        super().__init__()
        r = np.random.default_rng(seed)
        self._r = np.random.default_rng(seed + 1)
        self.n_richiesta = n_richiesta
        self.train_dir = os.path.join(self.cartella, 'training_data')
        self.test_dir = os.path.join(self.cartella, 'test_data')
        for d in ['submissions', 'data']:
            os.makedirs(os.path.join(self.train_dir, d), exist_ok=True)
        os.makedirs(os.path.join(self.test_dir, 'submissions'), exist_ok=True)
        for i in range(1, n_train + 1):
            codice, tag = self._sorgente(r)
            nome = f'{i:05d}'
            with open(os.path.join(self.train_dir, 'submissions', nome + '.cpp'), 'w') as f:
                f.write(codice)
            with open(os.path.join(self.train_dir, 'data', nome + '.json'), 'w') as f:
                json.dump({'tags': tag}, f)
        self._test_tag = {}
        for i in range(1, n_test + 1):
            codice, tag = self._sorgente(r)
            nome = f'{i:05d}'
            with open(os.path.join(self.test_dir, 'submissions', nome + '.cpp'), 'w') as f:
                f.write(codice)
            self._test_tag[nome] = tag

    def _sorgente(self, r):
        tag = (r.random(7) < _PRIORI).astype(int)
        if tag.sum() == 0:
            tag[r.integers(7)] = 1
        righe = []
        for t in np.flatnonzero(tag):
            k = r.integers(1, 4)
            righe += [s for s in r.choice(_SNIP[t], k) if r.random() > 0.25]
        for _ in range(r.integers(0, 3)):            # confondenti: frammenti di altri tag
            if r.random() < 0.35:
                righe.append(r.choice(_SNIP[r.integers(7)]))
        righe += list(r.choice(_NEUTRI, r.integers(3, 8)))
        r.shuffle(righe)
        corpo = '\n    '.join(s.format(a=r.integers(1, 30), b=r.integers(1, 30), c=r.integers(1, 30),
                                       d=r.integers(1, 30), e=r.integers(1, 30)) for s in righe)
        codice = ('#include <bits/stdc++.h>\nusing namespace std;\n\nint main() {\n    ' + corpo + '\n    return 0;\n}\n')
        return codice, [int(x) for x in tag]

    def _nuovo_input(self, k):
        ids = sorted(self._r.choice(sorted(self._test_tag), self.n_richiesta, replace=False))
        p = os.path.join(self.cartella, f'input_{k}.txt')
        _scrivi_righe(p, ids)
        return p, np.array([self._test_tag[i] for i in ids]), self.n_richiesta

    def _punteggio(self, righe, Y):
        P = np.array([[int(x) for x in r.split()] for r in righe])
        return 100 * punteggio_tagger(P, Y)

def punteggio_tagger(P, Y):
    """Ricostruzione della metrica del testo: acc = sqrt(total_acc · (0.03 + 0.97·true_acc)).
    Nel PDF la funzione finale di scoring non è leggibile: qui il punteggio è 100·acc."""
    P, Y = np.asarray(P), np.asarray(Y)
    total_acc = np.mean(P == Y)
    true_acc = np.mean((P == Y).all(axis=1))
    return float(np.sqrt(total_acc * (0.03 + 0.97 * true_acc)))

# ---------------------------------------------------------------- 4–5. Suspets (simulata)
_TILE = 56
_yy, _xx = np.mgrid[-1:1:_TILE * 1j, -1:1:_TILE * 1j]

def _rumore_basso(r, B, g=4):
    small = r.random((B, g, g, 3))
    big = np.stack([np.array(Image.fromarray((s * 255).astype(np.uint8)).resize((_TILE, _TILE), Image.BILINEAR)) for s in small])
    return big / 255.0

def _tasselli(r, specie, B):
    """Genera B tasselli 56×56 della specie 0 ("scimpanzé") o 1 ("passero di Giava")."""
    sfondi = np.array([[.35, .55, .25], [.55, .7, .9], [.6, .5, .35], [.45, .45, .4], [.25, .4, .2]])
    bg = sfondi[r.integers(len(sfondi), size=B)][:, None, None, :] * (0.75 + 0.5 * _rumore_basso(r, B))
    cx, cy = r.uniform(-.25, .25, (2, B, 1, 1))
    s = r.uniform(.5, 1.3, (B, 1, 1))
    img = bg.copy()
    if specie == 0:
        corpo = ((_xx - cx) / (.75 * s)) ** 2 + ((_yy - cy - .1) / (.85 * s)) ** 2 < 1
        col = np.array([.18, .13, .1]) * r.uniform(.7, 1.4, (B, 1, 1, 1))
        img = np.where(corpo[..., None], col + .12 * _rumore_basso(r, B, 8), img)
        viso = ((_xx - cx) / (.38 * s)) ** 2 + ((_yy - cy + .05) / (.45 * s)) ** 2 < 1
        pelle = np.array([.72, .58, .48]) * r.uniform(.75, 1.15, (B, 1, 1, 1))
        img = np.where(viso[..., None], pelle, img)
        occhi = (((_xx - cx) ** 2 + (_yy - cy + .15) ** 2) > 0) & ((np.abs(np.abs(_xx - cx) - .14 * s) < .05) & (np.abs(_yy - cy + .15) < .05))
        img = np.where(occhi[..., None], .05, img)
    else:
        corpo = ((_xx - cx - .1) / (.55 * s)) ** 2 + ((_yy - cy - .2) / (.38 * s)) ** 2 < 1
        grigio = np.array([.5, .52, .58]) * r.uniform(.8, 1.2, (B, 1, 1, 1))
        img = np.where(corpo[..., None], grigio, img)
        testa = ((_xx - cx + .35 * s) ** 2 + (_yy - cy + .2 * s) ** 2) < (.3 * s) ** 2
        img = np.where(testa[..., None], .06, img)
        guancia = ((_xx - cx + .32 * s) ** 2 + (_yy - cy + .12 * s) ** 2) < (.13 * s) ** 2
        img = np.where(guancia[..., None], .95, img)
        becco = ((_xx - cx + .66 * s) ** 2 + (_yy - cy + .18 * s) ** 2) < (.1 * s) ** 2
        img = np.where(becco[..., None], np.array([.95, .35, .4]), img)
    flip = r.random(B) < .5
    img[flip] = img[flip, :, ::-1]
    img = img * r.uniform(.55, 1.45, (B, 1, 1, 1)) * r.uniform(.85, 1.15, (B, 1, 1, 3)) + r.normal(0, .09, img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)

def atlante(n=4000, seed=0):
    """Tasselli ETICHETTATI per allenarsi (sezione 4): restituisce X (n,56,56,3) uint8 e y (0 scimpanzé, 1 passero)."""
    r = np.random.default_rng(seed)
    y = r.integers(0, 2, n)
    X = np.empty((n, _TILE, _TILE, 3), np.uint8)
    for s in (0, 1):
        X[y == s] = _tasselli(r, s, int((y == s).sum()))
    return X, y

class SuspetsSim(_Gara):
    """Simulatore di "Suspets": collage 4×4 (qui 224×224, tasselli 56×56), trova il tassello intruso (0..15)."""
    nome, chiave, valori = 'Suspets', 'G5', [str(i) for i in range(16)]

    def __init__(self, n_collage=3000, n_richiesta=1000, seed=11):
        super().__init__()
        r = np.random.default_rng(seed)
        self._r = np.random.default_rng(seed + 1)
        self.n_richiesta = n_richiesta
        self.dataset = os.path.join(self.cartella, 'dataset')
        os.makedirs(self.dataset, exist_ok=True)
        maggioranza = r.integers(0, 2, n_collage)
        intruso = r.integers(0, 16, n_collage)
        self._verita = {}
        righe = ['id,filename']
        for i in range(n_collage):
            m = maggioranza[i]
            t = _tasselli(r, m, 16)
            t[intruso[i]] = _tasselli(r, 1 - m, 1)[0]
            coll = t.reshape(4, 4, _TILE, _TILE, 3).transpose(0, 2, 1, 3, 4).reshape(4 * _TILE, 4 * _TILE, 3)
            nome = f'{uuid.UUID(int=int(r.integers(0, 2**63)) << 64 | i).hex[:16]}.jpg'
            Image.fromarray(coll).save(os.path.join(self.dataset, nome), quality=92)
            self._verita[nome] = int(intruso[i])
            righe.append(f'{i},{nome}')
        _scrivi_righe(os.path.join(self.dataset, 'index.csv'), righe)

    def _nuovo_input(self, k):
        nomi = list(self._r.choice(sorted(self._verita), self.n_richiesta, replace=False))
        p = os.path.join(self.cartella, f'input_{k}.txt')
        _scrivi_righe(p, nomi)
        return p, np.array([self._verita[n] for n in nomi]), self.n_richiesta

    def _punteggio(self, righe, v):
        return 100 * np.mean(np.array([int(x) for x in righe]) == v)

# ---------------------------------------------------------------- 6. Blackbox (simulata)
class Blackbox:
    """Scatola nera simulata. Usa SOLO bb.run(bottone, immagine): come in gara, è vietato guardarci dentro."""
    def __init__(self, seed=5):
        r = np.random.default_rng(seed)
        self.__s = r.bytes(16)
        m = []
        for _ in range(10):
            p = Image.fromarray((r.random((28, 28, 3)) * 255).astype(np.uint8)).resize((28, 28), Image.BICUBIC)
            v = np.asarray(p, float).ravel()
            v -= v.mean()
            m.append(v / np.linalg.norm(v))
        self.__m = np.array(m)
        self.chiamate = 0
        self.__emessi = {}

    def run(self, bottone, immagine):
        if not (isinstance(bottone, (int, np.integer)) and 0 <= bottone <= 9):
            raise ValueError('Il bottone deve essere un intero tra 0 e 9')
        a = np.asarray(immagine)
        if a.shape != (224, 224, 3) or a.dtype != np.uint8:
            raise ValueError(f"Serve un array (224, 224, 3) di np.uint8, ricevuto {a.shape} {a.dtype}")
        self.chiamate += 1
        x = np.asarray(Image.fromarray(a).resize((28, 28), Image.BILINEAR), float).ravel()
        x -= x.mean()
        nx = np.linalg.norm(x)
        cos = self.__m @ x / nx if nx > 1e-9 else np.zeros(10)
        z = 14 * cos
        p = np.exp(z - z.max()); p /= p.sum()
        punti = float(10 * p[bottone] * min(1.0, nx / 900))
        tok = base64.b64encode(hmac.new(self.__s, f'{bottone}:{punti:.6f}:{self.chiamate}'.encode(), hashlib.sha256).digest()[:24]).decode()
        self.__emessi[tok] = (int(bottone), punti)
        return punti, tok

    def _valuta(self, tok):
        return self.__emessi.get(tok)

class BlackboxSim(_Gara):
    nome, chiave = 'Blackbox', 'G6'

    def __init__(self, bb):
        super().__init__()
        self.bb = bb

    def _nuovo_input(self, k):
        p = os.path.join(self.cartella, f'input_{k}.txt')
        _scrivi_righe(p, [str(i) for i in range(10)])
        return p, None, 10

    def _punteggio(self, righe, _):
        tot = 0.0
        for i, t in enumerate(righe):
            v = self.bb._valuta(t.strip())
            if v and v[0] == i:
                tot += v[1]
        return tot


SOL = {
"E0.1": "X = np.loadtxt(os.path.join(BASE, 'voti.txt'))           # matrice (righe, colonne)\nmedie = X.mean(axis=1)                                     # una media per riga\nnp.savetxt(os.path.join(BASE, 'medie.txt'), medie, fmt='%.2f')\n",
"E0.2": "def centra_righe(X):\n    # keepdims=True lascia la forma (n, 1): il broadcasting sottrae la media giusta a ogni riga\n    return X - X.mean(axis=1, keepdims=True)\n",
"E0.3": "def tasselli(img, n):\n    t = img.shape[0] // n                     # lato del tassello\n    c = img.shape[2]\n    # (righe_griglia, t, colonne_griglia, t, c) -> porto insieme gli indici della griglia\n    return img.reshape(n, t, n, t, c).transpose(0, 2, 1, 3, 4).reshape(n * n, t, t, c)\n",
"E1.1": "def caratteristiche(X):\n    media = X.mean(axis=1, keepdims=True)\n    dev = X.std(axis=1, keepdims=True) + 1e-9\n    centrati = X - media\n    return np.hstack([X, centrati, centrati / dev, media, dev])\n",
"G1": "# usa caratteristiche() dell'esercizio E1.1\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.discriminant_analysis import LinearDiscriminantAnalysis\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.pipeline import make_pipeline\n\ndef risolvi_alluvione(training_path, input_path, output_path):\n    D = np.loadtxt(training_path)\n    X, y = D[:, :30], D[:, 30].astype(int)\n    F = caratteristiche(X)\n    Ftr, Fva, ytr, yva = train_test_split(F, y, test_size=0.2, stratify=y, random_state=0)\n    modelli = {'LDA': LinearDiscriminantAnalysis(),\n               'LogReg': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))}\n    acc = {}\n    for nome, m in modelli.items():\n        acc[nome] = (m.fit(Ftr, ytr).predict(Fva) == yva).mean()\n        print(f'{nome}: {acc[nome]:.4f}')\n    migliore = modelli[max(acc, key=acc.get)].fit(F, y)\n    pred = migliore.predict(caratteristiche(np.loadtxt(input_path, ndmin=2)))\n    scrivi_output(output_path, pred)\n",
"E2.1": "def stima_transizioni(M):\n    T = np.ones((3, 3))                                   # smoothing di Laplace: parto da 1\n    np.add.at(T, (M[:, :-1].ravel(), M[:, 1:].ravel()), 1) # conto le coppie (mossa prima, mossa dopo)\n    return T / T.sum(axis=1, keepdims=True)               # ogni riga diventa una distribuzione\n",
"E2.2": "from sklearn.metrics import mutual_info_score\nfrom scipy.sparse.csgraph import minimum_spanning_tree\n\ndef matrice_mi(M):\n    n = M.shape[1]\n    I = np.zeros((n, n))\n    for i in range(n):\n        for j in range(i + 1, n):\n            I[i, j] = I[j, i] = mutual_info_score(M[:, i], M[:, j])\n    return I\n\ndef ricostruisci_ordine(M, g):\n    # 1) informazione mutua CONDIZIONATA al giocatore: dentro un giocatore la catena è davvero di Markov,\n    #    quindi le colonne adiacenti sono le più dipendenti (mescolando i giocatori questo non vale più!)\n    I = sum((g == k).mean() * matrice_mi(M[g == k]) for k in np.unique(g))\n    # 2) albero di copertura di peso MASSIMO (algoritmo di Chow-Liu): per una catena è un cammino\n    A = minimum_spanning_tree(-I).toarray()\n    A = (A != 0) | (A.T != 0)\n    # 3) percorro il cammino partendo da un estremo (un nodo con un solo vicino)\n    corrente = int(np.flatnonzero(A.sum(axis=1) == 1)[0])\n    ordine = [corrente]\n    while len(ordine) < len(A):\n        corrente = int([j for j in np.flatnonzero(A[corrente]) if j not in ordine][0])\n        ordine.append(corrente)\n    return ordine\n",
"G2": "# usa stima_transizioni() (E2.1) e ricostruisci_ordine() (E2.2)\ndef risolvi_roshambo(training_path, input_path, output_path):\n    D = np.loadtxt(training_path, dtype=int)\n    M, g = D[:, :30], D[:, 30]\n    ordine = ricostruisci_ordine(M[:30000], g[:30000])   # basta un campione per stimare l'informazione mutua\n    M = M[:, ordine]                                # ora le colonne sono in ordine (forse al contrario: va bene lo stesso)\n    logp0 = np.zeros((10, 3)); logT = np.zeros((10, 3, 3))\n    for k in range(10):\n        Mk = M[g == k]\n        logp0[k] = np.log((np.bincount(Mk[:, 0], minlength=3) + 1) / (len(Mk) + 3))\n        logT[k] = np.log(stima_transizioni(Mk))\n    Xt = np.loadtxt(input_path, dtype=int, ndmin=2)[:, ordine]\n    # log-verosimiglianza di ogni sequenza sotto ciascun giocatore\n    ll = logp0[:, Xt[:, 0]].T + sum(logT[:, Xt[:, t - 1], Xt[:, t]].T for t in range(1, 30))\n    scrivi_output(output_path, ll.argmax(axis=1))\n",
"E3.1": "def mio_punteggio_tagger(P, Y):\n    P, Y = np.asarray(P), np.asarray(Y)\n    total_acc = (P == Y).mean()                 # frazione di singoli tag corretti\n    true_acc = (P == Y).all(axis=1).mean()      # frazione di sorgenti con tutti i 7 tag giusti\n    return float(np.sqrt(total_acc * (0.03 + 0.97 * true_acc)))\n",
"G3": "from sklearn.feature_extraction.text import TfidfVectorizer\nfrom sklearn.multiclass import OneVsRestClassifier\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.model_selection import train_test_split\n\ndef leggi(cartella, ids):\n    return [open(os.path.join(cartella, 'submissions', i + '.cpp')).read() for i in ids]\n\ndef risolvi_tagger(train_dir, test_dir, input_path, output_path):\n    ids = sorted(f[:-4] for f in os.listdir(os.path.join(train_dir, 'submissions')))\n    testi = leggi(train_dir, ids)\n    Y = np.array([json.load(open(os.path.join(train_dir, 'data', i + '.json')))['tags'] for i in ids])\n    # i nomi delle variabili sono anonimi: tengo parole chiave, funzioni STL e simboli\n    vec = TfidfVectorizer(token_pattern=r'[A-Za-z_]+|[^\\sA-Za-z_0-9]{1,2}', ngram_range=(1, 2), min_df=2, sublinear_tf=True)\n    X = vec.fit_transform(testi)\n    Xtr, Xva, Ytr, Yva = train_test_split(X, Y, test_size=0.2, random_state=0)\n    clf = OneVsRestClassifier(LogisticRegression(C=10, max_iter=2000))\n    P = (clf.fit(Xtr, Ytr).predict_proba(Xva) > 0.5).astype(int)\n    print('validazione:', round(100 * punteggio_tagger(P, Yva), 2))\n    clf.fit(X, Y)\n    richiesti = open(input_path).read().split()\n    prob = clf.predict_proba(vec.transform(leggi(test_dir, richiesti)))\n    P = (prob > 0.5).astype(int)\n    vuote = P.sum(axis=1) == 0                       # \"ogni task ha almeno un tag\"\n    P[vuote, prob[vuote].argmax(axis=1)] = 1\n    scrivi_output(output_path, P)\n",
"E4.1": "def carica_collage(percorso):\n    return np.asarray(Image.open(percorso).convert('RGB'))\n",
"E4.2": "def istogramma_colori(T, bins=4):\n    q = (T.astype(int) * bins) // 256                      # ogni canale diventa un intero 0..bins-1\n    codice = q[..., 0] * bins * bins + q[..., 1] * bins + q[..., 2]\n    codice = codice.reshape(len(T), -1)\n    H = np.stack([np.bincount(c, minlength=bins ** 3) for c in codice]).astype(float)\n    return H / H.sum(axis=1, keepdims=True)\n",
"E4.3": "def classifica_tasselli(Xtr, ytr, Xte):\n    try:\n        import torch, torch.nn as nn\n    except ImportError:\n        torch = None\n    if torch is None:                                   # piano B senza PyTorch\n        from sklearn.neural_network import MLPClassifier\n        f = lambda X: np.hstack([istogramma_colori(X), X[:, ::4, ::4].reshape(len(X), -1) / 255])\n        return MLPClassifier((128,), max_iter=300, random_state=0).fit(f(Xtr), ytr).predict(f(Xte))\n    torch.manual_seed(0)\n    dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n    tens = lambda X: torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2).div(255)\n    rete = nn.Sequential(\n        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 56 -> 28\n        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 28 -> 14\n        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),\n        nn.Flatten(), nn.Linear(64, 2)).to(dev)\n    opt = torch.optim.Adam(rete.parameters(), lr=1e-3)\n    loss_fn = nn.CrossEntropyLoss()\n    Xt, yt = tens(Xtr), torch.tensor(ytr)\n    for epoca in range(5):\n        perm = torch.randperm(len(Xt))\n        for i in range(0, len(Xt), 64):\n            idx = perm[i:i + 64]\n            opt.zero_grad()\n            loss = loss_fn(rete(Xt[idx].to(dev)), yt[idx].to(dev))\n            loss.backward(); opt.step()\n    rete.eval()\n    with torch.no_grad():\n        return rete(tens(Xte).to(dev)).argmax(1).cpu().numpy()\n",
"G5": "# usa tasselli() (E0.3), carica_collage() (E4.1) e istogramma_colori() (E4.2)\nfrom sklearn.cluster import KMeans\nfrom sklearn.linear_model import LogisticRegression\n\ndef risolvi_suspets(dataset_dir, input_path, output_path):\n    nomi = open(input_path).read().split()\n    T = np.concatenate([tasselli(carica_collage(os.path.join(dataset_dir, n)), 4) for n in nomi])\n    F = istogramma_colori(T, 8)                     # una riga per tassello\n    n = len(nomi)\n    # 1) la MEDIA dei 16 tasselli di un collage è dominata dai 15 della specie di maggioranza\n    #    (gli sfondi, invece, si mescolano): clusterizzo i collage in 2 gruppi = 2 specie\n    specie_collage = KMeans(2, n_init=10, random_state=0).fit_predict(F.reshape(n, 16, -1).mean(axis=1))\n    # 2) pseudo-etichette: ogni tassello riceve la specie di maggioranza del suo collage (sbagliata 1 volta su 16)\n    y = np.repeat(specie_collage, 16)\n    clf = LogisticRegression(max_iter=3000).fit(F, y)\n    # 3) l'intruso è il tassello che il classificatore ritiene MENO compatibile con la maggioranza\n    p = clf.predict_proba(F)[np.arange(len(F)), y].reshape(n, 16)\n    scrivi_output(output_path, p.argmin(axis=1))\n",
"E6.1": "def salva_pnm(percorso, img):\n    img = np.asarray(img, dtype=np.uint8)\n    h, w, _ = img.shape\n    with open(percorso, 'wb') as f:\n        f.write(f'P6\\n{w} {h}\\n255\\n'.encode('ascii'))   # intestazione testuale\n        f.write(img.tobytes())                               # poi i byte RGB, riga per riga\n",
"G6": "def ingrandisci(p):\n    # p: piccola griglia (g, g, 3) di valori 0..1 -> immagine 224x224 uint8\n    return np.asarray(Image.fromarray((np.clip(p, 0, 1) * 255).astype(np.uint8)).resize((224, 224), Image.BICUBIC))\n\ndef ottimizza_bottone(bb, k, budget=600, seed=0):\n    r = np.random.default_rng(seed)\n    p = r.random((4, 4, 3))\n    best, tok = bb.run(k, ingrandisci(p))\n    for g, quota in [(4, .25), (8, .35), (16, .4)]:          # dal grossolano al fine\n        if p.shape[0] != g:                                  # aumento la risoluzione del \"parametro\"\n            p = np.asarray(Image.fromarray((np.clip(p, 0, 1) * 255).astype(np.uint8)).resize((g, g), Image.BICUBIC)) / 255\n        passo = 0.3\n        for _ in range(int(budget * quota)):\n            q = p + r.normal(0, passo, p.shape)              # piccola modifica casuale (hill climbing)\n            s, t = bb.run(k, ingrandisci(q))\n            if s > best:\n                p, best, tok = q, s, t\n            else:\n                passo = max(0.03, passo * 0.99)             # se non miglioro, faccio passi più piccoli\n    return best, tok\n\ndef risolvi_blackbox(bb, output_path, budget=600):\n    righe = []\n    for k in range(10):\n        s, t = ottimizza_bottone(bb, k, budget)\n        print(f'bottone {k}: {s:.2f}')\n        righe.append(t)\n    with open(output_path, 'w') as f:\n        f.write('\\n'.join(righe) + '\\n')\n",
"EP.1": "def orario(secondi):\n    ore = secondi // 3600                 # quante ore intere\n    resto = secondi % 3600                # i secondi che avanzano\n    minuti, sec = resto // 60, resto % 60\n    return f'{ore}:{minuti:02d}:{sec:02d}'   # :02d = intero su 2 cifre\n\nprint(orario(3725))\n",
"EP.2": "def maschera(email):\n    i = email.index('@')                  # posizione della chiocciola\n    return email[0] + '***' + email[i - 1] + email[i:]\n\nprint(maschera('mario.rossi@scuola.it'))\n",
"EP.3": "def statistiche(voti):\n    minimo = massimo = voti[0]            # si parte dal primo voto\n    totale = 0\n    for v in voti:\n        if v < minimo:\n            minimo = v\n        if v > massimo:\n            massimo = v\n        totale += v\n    return minimo, massimo, totale / len(voti)\n\nprint(statistiche([6, 7.5, 8, 4]))\n",
"EP.4": "def giudizio(voto):\n    if voto < 1 or voto > 10:             # prima i casi non validi\n        return 'non valido'\n    elif voto < 6:\n        return 'insufficiente'\n    elif voto < 7:\n        return 'sufficiente'\n    elif voto < 8:\n        return 'buono'\n    elif voto < 9:\n        return 'distinto'\n    else:\n        return 'ottimo'\n\nfor v in [5.5, 6, 7, 8.5, 10, 11]:\n    print(v, giudizio(v))\n",
"EP.5": "def conta_parole(testo):\n    conteggi = {}\n    for parola in testo.lower().split():\n        conteggi[parola] = conteggi.get(parola, 0) + 1\n    return conteggi\n\ndef piu_frequente(testo):\n    conteggi = conta_parole(testo)\n    migliore = None\n    for parola, n in conteggi.items():\n        if migliore is None or n > conteggi[migliore]:   # solo se strettamente maggiore\n            migliore = parola\n    return migliore\n\nprint(conta_parole('Il gatto e il cane e IL topo'))\nprint(piu_frequente('Il gatto e il cane e IL topo'))\n",
"EP.6": "def anni_per_raddoppiare(tasso):\n    if tasso <= 0:                        # il capitale non raddoppierebbe mai\n        return None\n    capitale, anni = 1, 0\n    while capitale < 2:\n        capitale *= 1 + tasso / 100\n        anni += 1\n    return anni\n\nprint(anni_per_raddoppiare(7))\n",
"EP.7": "def media(*numeri, decimali=2):\n    if len(numeri) == 0:                  # nessun numero: la media non esiste\n        return None\n    totale = 0\n    for x in numeri:\n        totale += x\n    return round(totale / len(numeri), decimali)\n\nprint(media(6, 7, 8), media(1, 2, 2), media(1, 2, 2, decimali=0), media())\n",
"EP.8": "class Studente:\n    def __init__(self, nome):\n        self.nome = nome\n        self.voti = []                    # una lista nuova per ogni studente\n\n    def aggiungi(self, voto):\n        self.voti.append(voto)\n\n    def media(self):\n        if not self.voti:\n            return None\n        return sum(self.voti) / len(self.voti)\n\n    def __str__(self):\n        if not self.voti:\n            return f'{self.nome}: nessun voto'\n        return f'{self.nome}: {len(self.voti)} voti, media {self.media():.2f}'\n\n\nanna = Studente('Anna')\nfor v in [6, 7.5, 8]:\n    anna.aggiungi(v)\nprint(anna)\nprint(Studente('Luca'))\n"
}

# ================================================================ stato salvato (progressi + codice)
class _Stato:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        try:
            with open(path) as f:
                self.d = json.load(f)
        except Exception:
            self.d = {}
        self.d.setdefault('voci', {})
        self.d.setdefault('codice', {})
        self.d.setdefault('soluzioni_viste', [])

    def _salva(self):
        tmp = self.path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.d, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path)

    def segna(self, chiave, ok=True, punteggio=None):
        with self.lock:
            v = self.d['voci'].get(chiave, {'ok': False, 'punteggio': None})
            v['ok'] = bool(v.get('ok')) or bool(ok)
            if punteggio is not None:
                v['punteggio'] = punteggio if v.get('punteggio') is None else max(v['punteggio'], punteggio)
            v['quando'] = time.strftime('%Y-%m-%d %H:%M')
            self.d['voci'][chiave] = v
            self._salva()

    def salva_codice(self, chiave, codice):
        with self.lock:
            self.d['codice'][chiave] = codice
            self._salva()

    def azzera(self):
        with self.lock:
            self.d = {'voci': {}, 'codice': {}, 'soluzioni_viste': []}
            self._salva()

stato = _Stato(os.path.join(BASE, 'palestra.json'))

# ================================================================ spazio dei nomi condiviso (come un notebook)
NS = {'__name__': '__palestra__', 'np': np, 'pd': pd, 'Image': Image, 'plt': plt, 'os': os, 'json': json, 'time': time,
      'BASE': BASE, 'scrivi_output': scrivi_output, 'controlla_output': controlla_output, 'TAGS': TAGS,
      'punteggio_tagger': punteggio_tagger, 'atlante': atlante, 'subprocess': subprocess, 'sys': sys}

def _input_palestra(prompt=''):
    raise RuntimeError("input() non funziona nella Palestra: il codice gira in background e non può leggere la tastiera. "
                       "Assegna il valore direttamente a una variabile, per esempio  nome = 'Anna'.")
NS['input'] = _input_palestra

# ================================================================ gare simulate (create quando servono)
SIMS = {}
_FABBRICHE = {
    'alluvione': lambda: AlluvioneSim(n_train=100000),
    'roshambo': lambda: RoshamboSim(n_train=100000),
    'tagger': lambda: TaggerSim(n_train=10000),
    'suspets': lambda: SuspetsSim(n_collage=3000),
    'blackbox': lambda: BlackboxSim(Blackbox()),
}

def gara(nome):
    if nome not in SIMS:
        print(f'⏳ Preparo i dati della gara {nome} (solo la prima volta)…')
        t = time.time()
        SIMS[nome] = _FABBRICHE[nome]()
        print(f'   pronti in {time.time() - t:.0f} s → {SIMS[nome].cartella}')
    return SIMS[nome]

# ================================================================ uscita per thread (stdout/stderr dei lavori)
_tl = threading.local()

class _Router(io.TextIOBase):
    def __init__(self, orig):
        self.orig = orig
    def write(self, s):
        buf = getattr(_tl, 'buf', None)
        if buf is not None:
            buf.append(s)
            return len(s)
        return self.orig.write(s)
    def flush(self):
        try:
            self.orig.flush()
        except Exception:
            pass
    def __getattr__(self, n):
        return getattr(self.orig, n)

if not isinstance(sys.stdout, _Router):
    sys.stdout = _Router(sys.stdout)
    sys.stderr = _Router(sys.stderr)

# ================================================================ lavori in background
JOBS = {}
_ESECUZIONE = threading.Lock()

def _figure():
    imgs = []
    for n in plt.get_fignums():
        b = io.BytesIO()
        plt.figure(n).savefig(b, format='png', dpi=90, bbox_inches='tight')
        imgs.append(base64.b64encode(b.getvalue()).decode())
    plt.close('all')
    return imgs

def _tb(ex):
    fr = traceback.extract_tb(ex.__traceback__)
    fr = [f for f in fr if not f.filename.endswith(('threading.py',)) and 'runtime' not in f.filename
          and not (f.filename.startswith('<ipython') or f.filename.startswith('/tmp/ipykernel'))]
    testo = ''.join(traceback.format_list(fr[-6:]))
    return 'Traceback:\n' + testo + ''.join(traceback.format_exception_only(type(ex), ex))

def _esegui_codice(voce, codice):
    if voce.get('prepara'):
        voce['prepara'](NS)
    exec(compile(codice, f"<{voce['id']}>", 'exec'), NS)

def _lavoro(job, voce, codice, modo):
    if not isinstance(sys.stdout, _Router):
        sys.stdout = _Router(sys.stdout)
    if not isinstance(sys.stderr, _Router):
        sys.stderr = _Router(sys.stderr)
    _tl.buf = job['buf']
    risultato = {'tipo': modo}
    try:
        with _ESECUZIONE:
            t0 = time.time()
            _esegui_codice(voce, codice)
            if modo == 'verifica':
                righe = []
                for desc, f in voce['verifica'](NS):
                    try:
                        righe.append([bool(f()), desc, ''])
                    except NotImplementedError:
                        righe.append([False, desc, 'funzione non ancora scritta'])
                    except Exception as ex:
                        righe.append([False, desc, f'{type(ex).__name__}: {ex}'])
                ok = all(r[0] for r in righe)
                if ok:
                    stato.segna(voce['id'], True)
                risultato.update({'ok': ok, 'prove': righe})
            elif modo == 'gara':
                sim = gara(voce['gara'])
                out = voce['esegui'](NS, sim)
                if out['ok']:
                    stato.segna(voce['id'], True, punteggio=out['punteggio'])
                    out['migliore'] = stato.d['voci'][voce['id']]['punteggio']
                risultato.update(out)
            risultato['secondi'] = round(time.time() - t0, 1)
    except KeyboardInterrupt:
        risultato.update({'errore': '⏹ Esecuzione fermata.'})
    except Exception as ex:
        risultato.update({'errore': _tb(ex)})
    finally:
        try:
            risultato['immagini'] = _figure()
        except Exception:
            risultato['immagini'] = []
        _tl.buf = None
        job['risultato'] = risultato
        job['finito'] = True

def avvia_lavoro(id_voce, codice, modo):
    voce = VOCI[id_voce]
    stato.salva_codice(id_voce, codice)
    if _ESECUZIONE.locked():
        return {'errore': 'Un altro codice è già in esecuzione: aspetta o premi Ferma.'}
    jid = uuid.uuid4().hex[:10]
    job = {'buf': [], 'finito': False, 'risultato': None}
    th = threading.Thread(target=_lavoro, args=(job, voce, codice, modo), daemon=True)
    job['thread'] = th
    JOBS[jid] = job
    th.start()
    return {'job': jid}

def leggi_lavoro(jid, da):
    job = JOBS.get(jid)
    if not job:
        return {'errore': 'lavoro sconosciuto'}
    testo = ''.join(job['buf'])
    r = {'testo': testo[da:], 'da': len(testo), 'finito': job['finito']}
    if job['finito']:
        r['risultato'] = job['risultato']
    return r

def ferma_lavoro(jid):
    job = JOBS.get(jid)
    if job and not job['finito']:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(job['thread'].ident), ctypes.py_object(KeyboardInterrupt))
    return {'ok': True}

def ripristina():
    """All'avvio riesegue il codice salvato degli esercizi, così le funzioni scritte nelle sessioni precedenti esistono di nuovo."""
    _tl.buf = []
    for v in CORSO_VOCI:
        c = stato.d['codice'].get(v['id'])
        if c and v['tipo'] in ('esercizio', 'gara', 'lab'):
            try:
                _esegui_codice(v, c)
            except BaseException:
                pass
    _tl.buf = None
    plt.close('all')

# ================================================================ server HTTP dentro il kernel
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_VERSIONI = None
def _info_librerie():
    global _VERSIONI
    if _VERSIONI is None:
        _VERSIONI = versioni_librerie()
    return {k: {'importa': v[0], 'nome': v[1], 'nota': v[2], 'versione': _VERSIONI.get(k)} for k, v in LIBRERIE.items()}

def _stato_pubblico():
    return {'sezioni': [dict({k: s[k] for k in ('n', 'titolo', 'perche', 'obiettivi', 'fonti', 'prove', 'manuale')}, percorso=s.get('percorso', 'base')) for s in SEZIONI_CORSO],
            'risorse': RISORSE,
            'voci': [{k: v[k] for k in v if k in ('id', 'sez', 'tipo', 'titolo', 'testo', 'starter', 'domande', 'checklist', 'gara', 'manuale', 'dati', 'output', 'passi', 'librerie', 'ragionamento')}
                     for v in CORSO_VOCI],
            'progressi': stato.d['voci'], 'codice': stato.d['codice'],
            'cartella': BASE, 'colab': IN_COLAB, 'titoli_manuale': MANUALE_TITOLI, 'librerie': _info_librerie()}

class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _corpo(self):
        n = int(self.headers.get('Content-Length') or 0)
        return json.loads(self.rfile.read(n) or b'{}')

    def do_GET(self):
        from urllib.parse import urlparse, parse_qs
        u = urlparse(self.path)
        p = u.path.rstrip('/').split('/')[-1]
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if p in ('', 'index.html'):
            b = PAGINA.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif p == 'manuale':
            b = MANUALE.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif p == 'stato':
            self._json(_stato_pubblico())
        elif p == 'leggi':
            self._json(leggi_lavoro(q.get('job'), int(q.get('da', 0))))
        else:
            self._json({'errore': 'non trovato'}, 404)

    def do_POST(self):
        p = self.path.rstrip('/').split('/')[-1].split('?')[0]
        try:
            d = self._corpo()
            if p == 'esegui':
                self._json(avvia_lavoro(d['id'], d['codice'], d.get('modo', 'esegui')))
            elif p == 'salva':
                stato.salva_codice(d['id'], d['codice']); self._json({'ok': True})
            elif p == 'ferma':
                self._json(ferma_lavoro(d['job']))
            elif p == 'soluzione':
                v = VOCI[d['id']]
                if d['id'] not in stato.d['soluzioni_viste']:
                    stato.d['soluzioni_viste'].append(d['id'])
                self._json({'codice': SOL.get(v.get('soluzione', d['id']), '')})
            elif p == 'segna':
                stato.segna(d['id'], d.get('ok', True), d.get('punteggio')); self._json({'ok': True, 'progressi': stato.d['voci']})
            elif p == 'azzera':
                stato.azzera(); self._json({'ok': True})
            else:
                self._json({'errore': 'non trovato'}, 404)
        except Exception as ex:
            self._json({'errore': f'{type(ex).__name__}: {ex}'}, 500)

def _porta_libera():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p

def avvia_palestra(porta=None, altezza=900):
    global _SERVER
    if '_SERVER' not in globals() or _SERVER is None:
        porta = porta or _porta_libera()
        _SERVER = ThreadingHTTPServer(('127.0.0.1' if not IN_COLAB else '0.0.0.0', porta), _Handler)
        _SERVER.daemon_threads = True
        threading.Thread(target=_SERVER.serve_forever, daemon=True).start()
        ripristina()
    # se la cella viene rieseguita con una versione nuova, il server già attivo usa subito il codice nuovo
    _SERVER.RequestHandlerClass = _Handler
    porta = _SERVER.server_address[1]
    if IN_COLAB:
        # Niente serve_kernel_port_as_window (Colab la segnala come deprecata): l'indirizzo per la
        # scheda separata lo chiedo direttamente al frontend di Colab con proxyPort, poi mostro un link.
        from google.colab import output
        from IPython.display import display, HTML
        link = None
        try:
            link = output.eval_js(f'google.colab.kernel.proxyPort({porta}, {{"cache": false}})', timeout_sec=15)
        except Exception:
            pass
        if link:
            display(HTML(f"<p style='font:15px system-ui,sans-serif;margin:8px 0;line-height:1.5'><a href='{link}' target='_blank' rel='noopener' "
                         f"style='display:inline-block;font-weight:600;background:#2563eb;color:#fff;padding:9px 16px;border-radius:8px;text-decoration:none'>↗ Apri la Palestra OIA in una nuova scheda</a> "
                         f"<span style='color:#888'>consigliato su telefono e tablet · se non si apre, usa l'app qui sotto o il pulsante ↗ al suo interno</span></p>"))
        output.serve_kernel_port_as_iframe(porta, height=altezza)
    else:
        from IPython.display import display, HTML, IFrame
        display(HTML(f"<p><a href='http://127.0.0.1:{porta}/' target='_blank'>↗ Apri la Palestra OIA in una nuova scheda</a> (http://127.0.0.1:{porta}/)</p>"))
        display(IFrame(f'http://127.0.0.1:{porta}/', width='100%', height=altezza))
    return porta


def avvia_standalone(porta=8765, apri_browser=True):
    """Avvio senza Jupyter/Colab:  python3 palestra.py  → apre la Palestra nel browser."""
    import webbrowser
    global _SERVER
    try:
        _SERVER = ThreadingHTTPServer(('127.0.0.1', porta), _Handler)
    except OSError:
        print(f'La porta {porta} è occupata (forse da una Palestra aperta in precedenza: chiudila con Ctrl+C). Uso un\'altra porta.')
        _SERVER = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
        porta = _SERVER.server_address[1]
    _SERVER.daemon_threads = True
    ripristina()
    url = f'http://127.0.0.1:{porta}/'
    print(f'Palestra OIA attiva su {url}  (cartella di lavoro: {BASE})\nPer chiudere: Ctrl+C')
    if apri_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        _SERVER.serve_forever()
    except KeyboardInterrupt:
        print('\nPalestra chiusa.')

# ================================================================ contenuti del percorso
PDF = 'https://oia.anpc.it/editions/2025-26/tasks/{}/italian.pdf'

SEZIONI_CORSO = [
 dict(n=0, manuale=['cap1', 'cap2', 'c0-cercare-senza-internet-la-documentazione-e-gia-nel-computer'], titolo='Fondamenta: Python, NumPy, file, terminale', prove='',
  perche="In tutte le prove OIA si legge un file di input e si consegna un file di risposta con un numero esatto di righe. Se il formato è sbagliato la consegna vale zero, anche con un ottimo modello. Questa sezione allena proprio questi gesti: leggere, trasformare, scrivere.",
  obiettivi=['leggere e scrivere file numerici con <code>np.loadtxt</code> / <code>np.savetxt</code>',
             'calcolare per <b>assi</b> (<code>axis=0</code>: un risultato per colonna; <code>axis=1</code>: un risultato per riga) e usare il broadcasting',
             'trasformare forme con <code>reshape</code> e <code>transpose</code> (servirà per le immagini)',
             'controllare un file dal terminale: <code>ls</code>, <code>head</code>, <code>wc -l</code>'],
  fonti=[('Corso', 'Kaggle Learn – Python', 'https://www.kaggle.com/learn/python', 'Le basi del linguaggio con esercizi interattivi.'),
         ('Doc', 'NumPy: the absolute basics for beginners', 'https://numpy.org/doc/stable/user/absolute_beginners.html', 'Array, forme, assi, indicizzazione.'),
         ('Doc', 'NumPy – Broadcasting', 'https://numpy.org/doc/stable/user/basics.broadcasting.html', 'Le regole per operare tra array di forme diverse.'),
         ('Doc', '10 minutes to pandas', 'https://pandas.pydata.org/docs/user_guide/10min.html', 'Leggere CSV, filtrare, raggruppare.'),
         ('Guida', 'LinuxCommand.org – Learning the shell', 'https://linuxcommand.org/lc3_learning_the_shell.php', 'Il terminale da zero: in finale le macchine sono Linux.')]),
 dict(n=1, manuale=['cap4', 'cap3'], titolo='Machine learning classico su tabelle', prove='Alluvione',
  perche="La selezione 2025–26 era un solo problema su dati in tabella: dai 30 voti di una verifica riconoscere la materia (10 possibili). Per andare in finale servivano almeno 87,75 punti su 100. Qui impari la procedura standard del machine learning: preparare le feature, validare, scegliere il modello.",
  obiettivi=["dividere i dati in addestramento e <b>validazione</b> e misurare l'accuratezza",
             'usare <code>make_pipeline</code>, <code>StandardScaler</code>, <code>LogisticRegression</code>, <code>LinearDiscriminantAnalysis</code>',
             'costruire feature che tolgono il "disturbo" (la difficoltà della singola verifica) e lasciano il segnale (quali studenti vanno meglio e quali peggio, che cambia da materia a materia)',
             'scegliere un modello in validazione e poi riaddestrarlo su tutti i dati'],
  fonti=[('Corso', 'Kaggle Learn – Intro to Machine Learning', 'https://www.kaggle.com/learn/intro-to-machine-learning', 'Consigliato dagli organizzatori come primo corso.'),
         ('Corso', 'Kaggle Learn – Intermediate Machine Learning', 'https://www.kaggle.com/learn/intermediate-machine-learning', 'Pipeline, validazione incrociata, gradient boosting.'),
         ('Doc', 'scikit-learn – Cross-validation', 'https://scikit-learn.org/stable/modules/cross_validation.html', 'Perché e come validare.'),
         ('Doc', 'scikit-learn – LDA e QDA', 'https://scikit-learn.org/stable/modules/lda_qda.html', 'Il modello adatto quando ogni classe è una "nuvola" di punti con la stessa forma.'),
         ('Doc', 'scikit-learn – Logistic regression', 'https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression', 'Il classificatore lineare di riferimento.'),
         ('Libro', 'An Introduction to Statistical Learning (cap. 4–5)', 'https://www.statlearning.com/', 'Classificazione e ricampionamento, gratis online.'),
         ('Testo', 'OIA 2025–26 – Alluvione (PDF)', PDF.format('alluvione'), 'Il testo ufficiale della selezione.')]),
 dict(n=2, manuale=['cap6'], titolo='Probabilità, catene di Markov, verosimiglianza', prove='Roshambo',
  perche="In <i>Roshambo</i>, nella finale 2025–26, ogni giocatore sceglie la mossa in base alla propria mossa precedente: è una catena di Markov. Le 30 mosse di ogni partita però sono state rimescolate, sempre nello stesso modo sconosciuto. Il punteggio era 100·accuratezza⁵: ogni punto percentuale in più vale molto.",
  obiettivi=['stimare una <b>matrice di transizione</b> contando (con smoothing di Laplace)',
             'classificare con la <b>log-verosimiglianza</b> (somma di logaritmi, non prodotto di probabilità)',
             "misurare la dipendenza tra colonne con l'<b>informazione mutua</b>, anche condizionata a un'etichetta",
             "ricostruire una catena con l'albero di copertura di peso massimo (Chow–Liu)"],
  fonti=[('Guida', 'Markov Chains – explained visually', 'https://setosa.io/ev/markov-chains/', 'Intuizione interattiva in 5 minuti.'),
         ('Wiki', 'Processo markoviano (Wikipedia)', 'https://it.wikipedia.org/wiki/Processo_markoviano', 'Definizioni e matrice di transizione.'),
         ('Doc', 'scikit-learn – mutual_info_score', 'https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mutual_info_score.html', 'Informazione mutua tra due colonne discrete.'),
         ('Wiki', 'Chow–Liu tree (Wikipedia, EN)', 'https://en.wikipedia.org/wiki/Chow%E2%80%93Liu_tree', "Perché l'albero di peso massimo ricostruisce la struttura."),
         ('Doc', 'SciPy – minimum_spanning_tree', 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.minimum_spanning_tree.html', 'Con i pesi cambiati di segno diventa "di peso massimo".'),
         ('Testo', 'OIA 2025–26 – Roshambo (PDF)', PDF.format('roshambo'), 'Il testo ufficiale della finale.')]),
 dict(n=3, manuale=['cap5'], titolo='Testo e codice: TF-IDF e multi-etichetta', prove='Olinfo Tagger',
  perche="<i>Olinfo Tagger</i>, nella finale 2025–26, chiedeva di assegnare 7 tag (math, greedy, dp, strings, data_structures, binary_search, graphs) a soluzioni C++ reali, con i nomi delle variabili anonimizzati. I punteggi sono stati bassi (massimo 32,91 su 100). Qui il codice è sintetico e più facile: serve a imparare la tecnica.",
  obiettivi=['trasformare testo in numeri con <code>CountVectorizer</code> / <code>TfidfVectorizer</code> e scegliere token adatti al codice',
             'distinguere i problemi <b>multiclasse</b> (una sola etichetta per esempio) da quelli <b>multi-etichetta</b> (più etichette insieme)',
             'usare <code>OneVsRestClassifier</code> e decidere i tag con <code>predict_proba</code> e una soglia',
             'ottimizzare sulla metrica vera, rispettando i vincoli del testo (almeno un tag a 1)'],
  fonti=[('Doc', 'scikit-learn – Text feature extraction', 'https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction', 'Bag of words, n-grammi, TF-IDF.'),
         ('Doc', 'scikit-learn – Multiclass and multioutput', 'https://scikit-learn.org/stable/modules/multiclass.html', 'One-vs-rest e problemi multi-etichetta.'),
         ('Blog', 'Jay Alammar – The Illustrated Word2vec', 'https://jalammar.github.io/illustrated-word2vec/', 'Gli embedding spiegati con disegni (il passo dopo TF-IDF).'),
         ('Sito', 'training.olinfo.it', 'https://training.olinfo.it/', 'I problemi veri da cui vengono le soluzioni del task.'),
         ('Testo', 'OIA 2025–26 – Olinfo Tagger (PDF)', PDF.format('olinfo_tagger'), 'Il testo ufficiale della finale.')]),
 dict(n=4, manuale=['cap7', 'cap8'], titolo='Immagini come array e reti convoluzionali', prove='Suspets · Blackbox',
  perche="Due dei quattro problemi della finale 2025–26 (<i>Suspets</i> e <i>Blackbox</i>) lavoravano su immagini 224 × 224. Bisogna saper caricare, tagliare e descrivere un'immagine, e addestrare una piccola rete neurale convoluzionale (CNN). Per l'ultimo esercizio serve PyTorch; in Colab conviene attivare la GPU.",
  obiettivi=['aprire e convertire immagini con Pillow e passare a NumPy: forma <code>(H, W, 3)</code>, tipo <code>uint8</code>',
             'costruire descrittori semplici (istogrammi di colore) e capirne i limiti',
             'scrivere un ciclo di addestramento PyTorch: <code>nn.Conv2d</code>, <code>CrossEntropyLoss</code>, <code>Adam</code>',
             'sapere come si usa un modello pre-addestrato di torchvision per estrarre feature (capitolo 8 del manuale)'],
  fonti=[('Doc', 'Pillow – Tutorial', 'https://pillow.readthedocs.io/en/stable/handbook/tutorial.html', 'Aprire, ritagliare, ridimensionare, salvare.'),
         ('Corso', 'Learn PyTorch for Deep Learning', 'https://www.learnpytorch.io/', 'Consigliato dagli organizzatori: dal tensore alla CNN.'),
         ('Doc', 'PyTorch – Learn the Basics', 'https://pytorch.org/tutorials/beginner/basics/intro.html', 'Il tutorial ufficiale, passo per passo.'),
         ('Corso', 'Kaggle Learn – Computer Vision', 'https://www.kaggle.com/learn/computer-vision', 'Convoluzioni e transfer learning.'),
         ('Corso', 'CS231n – Convolutional Neural Networks', 'https://cs231n.github.io/convolutional-networks/', 'Le dispense di Stanford, per approfondire.'),
         ('Doc', 'torchvision – Modelli pre-addestrati', 'https://pytorch.org/vision/stable/models.html', 'ResNet & co. Verifica prima della gara se i pesi saranno disponibili offline.')]),
 dict(n=5, manuale=['cap9'], titolo='Clustering, outlier e pseudo-etichette', prove='Suspets',
  perche="In <i>Suspets</i>, nella finale 2025–26, ogni collage 4 × 4 ha 15 tasselli di una specie e 1 dell'altra, e non ci sono etichette. Rispondendo a caso si prendono circa 6 punti; in finale il massimo è stato 74,26. La chiave è sfruttare la struttura del problema per costruirsi le etichette da soli.",
  obiettivi=["misurare distanze tra descrittori e trovare l'elemento <b>più diverso</b> di un gruppo",
             'usare <code>KMeans</code> e <code>PCA</code>, e capire perché un clustering fatto senza pensare può raggruppare le immagini per sfondo invece che per specie',
             'costruire <b>pseudo-etichette</b> dalla maggioranza e addestrare un classificatore vero'],
  fonti=[('Doc', 'scikit-learn – K-means', 'https://scikit-learn.org/stable/modules/clustering.html#k-means', 'Il clustering più usato e i suoi limiti.'),
         ('Doc', 'scikit-learn – PCA', 'https://scikit-learn.org/stable/modules/decomposition.html#pca', 'Ridurre le dimensioni prima di misurare distanze.'),
         ('Doc', 'scikit-learn – Outlier detection', 'https://scikit-learn.org/stable/modules/outlier_detection.html', 'IsolationForest, LocalOutlierFactor e simili.'),
         ('Libro', 'An Introduction to Statistical Learning (cap. 12)', 'https://www.statlearning.com/', 'Apprendimento non supervisionato.'),
         ('Testo', 'OIA 2025–26 – Suspets (PDF)', PDF.format('suspets'), 'Il testo ufficiale della finale.')]),
 dict(n=6, manuale=['cap10', 'c1-subprocess-lanciare-un-altro-programma-e-leggerne-loutput'], titolo='Ottimizzazione senza gradiente', prove='Blackbox',
  perche="In <i>Blackbox</i>, nella finale 2025–26, si poteva solo mostrare un'immagine a una scatola nera e ricevere un voto da 0 a 10: nessuna formula, nessun modello da studiare. Il massimo in finale è stato 24,99 su 100. Vince chi esplora in modo intelligente con poche prove.",
  obiettivi=["scrivere un'immagine nel formato PNM (P6) senza librerie e sapere come si lancia un programma esterno con <code>subprocess</code> (capitolo 1 del manuale)",
             'implementare ricerca casuale e <b>hill climbing</b> con passo adattivo',
             'ridurre lo spazio di ricerca: ottimizzare una griglia piccola e ingrandirla, poi raffinare',
             'conoscere SPSA e NES, che stimano la direzione in cui il voto sale usando solo le valutazioni'],
  fonti=[('Wiki', 'Hill climbing (Wikipedia, EN)', 'https://en.wikipedia.org/wiki/Hill_climbing', "L'idea base e i suoi limiti (massimi locali)."),
         ('Wiki', 'SPSA (Wikipedia, EN)', 'https://en.wikipedia.org/wiki/Simultaneous_perturbation_stochastic_approximation', 'Stimare il gradiente con 2 valutazioni per passo.'),
         ('Articolo', 'Distill – Feature Visualization', 'https://distill.pub/2017/feature-visualization/', 'Che immagini "piacciono" a una rete e come trovarle.'),
         ('Doc', 'Python – subprocess', 'https://docs.python.org/3/library/subprocess.html', 'Chiamare il programma <code>blackbox</code> da Python.'),
         ('Doc', 'Netpbm – formato PPM (P6)', 'https://netpbm.sourceforge.net/doc/ppm.html', 'Il formato immagine più semplice da scrivere a mano.'),
         ('Testo', 'OIA 2025–26 – Blackbox (PDF)', PDF.format('blackbox'), 'Il testo ufficiale della finale.')]),
 dict(n=7, manuale=['cap12', 'cap11'], titolo='Strategia di gara e simulazione finale', prove='',
  perche="Alle OIA conta anche il metodo: leggere bene come si calcola il punteggio, consegnare presto una prima soluzione valida, misurare ogni idea prima di consegnarla, dividere bene il tempo tra i problemi.",
  obiettivi=['leggere per primi formula del punteggio, assunzioni e formato di output',
             'consegnare una prima soluzione valida (anche semplice) entro 30–45 minuti, e poi migliorarla',
             'ricontrollare ogni output (righe, valori, ordine, ultimo input scaricato)',
             'lavorare da solo, senza IA generativa, aiutandoti con la documentazione'],
  fonti=[('Sito', 'OIA – Regolamento 2025–26', 'https://oia.anpc.it/edizioni/2025-26/regolamento', 'Requisiti e struttura della competizione.'),
         ('Sito', 'OIA – Fase di selezione 2025–26', 'https://oia.anpc.it/edizioni/2025-26/selezione', 'Regole e strumenti ammessi, risultati.'),
         ('Sito', 'OIA – Tasks 2025–26', 'https://oia.anpc.it/edizioni/2025-26/tasks', 'Tutti i testi ufficiali in PDF.'),
         ('Sito', 'OIA – Allenati', 'https://oia.anpc.it/allenati', 'I materiali consigliati dagli organizzatori.'),
         ('Blog', 'Andrej Karpathy – A Recipe for Training Neural Networks', 'https://karpathy.github.io/2019/04/25/recipe/', 'Il metodo per non perdersi quando un modello non funziona.'),
         ('Video', 'Andrej Karpathy – Neural Networks: Zero to Hero', 'https://karpathy.ai/zero-to-hero.html', 'Le reti neurali costruite da zero.')]),
]

# ---------------------------------------------------------------- preparazioni e verifiche
def _prep_e01(ns):
    p = os.path.join(BASE, 'voti.txt')
    if not os.path.exists(p):
        X = np.clip(np.round(np.random.default_rng(0).normal(6.5, 1.3, (200, 30)) * 2) / 2, 2, 10)
        np.savetxt(p, X, fmt='%.1f')

def _ver_e01(ns):
    atteso = np.loadtxt(os.path.join(BASE, 'voti.txt')).mean(axis=1)
    pm = os.path.join(BASE, 'medie.txt')
    letto = lambda: np.loadtxt(pm)
    return [('medie.txt esiste e ha una riga per verifica', lambda: len(letto()) == len(atteso)),
            ('ogni valore è la media della verifica corrispondente', lambda: np.allclose(letto(), np.round(atteso, 2), atol=0.006)),
            ('ogni valore ha esattamente 2 decimali', lambda: all(len(r.split('.')[-1]) == 2 for r in open(pm).read().split()))]

def _ver_e02(ns):
    X = np.random.default_rng(1).normal(6, 2, (50, 30)); f = lambda: ns['centra_righe'](X.copy())
    return [('restituisce la stessa forma', lambda: f().shape == X.shape),
            ('ogni riga ha media 0', lambda: np.allclose(f().mean(axis=1), 0)),
            ('non cambia le differenze tra colonne', lambda: np.allclose(np.diff(f(), axis=1), np.diff(X, axis=1)))]

def _ver_e03(ns):
    img = np.arange(8 * 8 * 3).reshape(8, 8, 3); t = lambda n: ns['tasselli'](img, n)
    return [("forma (16, 2, 2, 3) su un'immagine 8×8 con n=4", lambda: t(4).shape == (16, 2, 2, 3)),
            ('il tassello 0 è in alto a sinistra', lambda: np.array_equal(t(4)[0], img[:2, :2])),
            ('il tassello 1 è a destra dello 0', lambda: np.array_equal(t(4)[1], img[:2, 2:4])),
            ('il tassello 4 è sotto lo 0', lambda: np.array_equal(t(4)[4], img[2:4, :2])),
            ('funziona anche con n=2', lambda: np.array_equal(t(2)[3], img[4:, 4:]))]

def _ver_e11(ns):
    X = np.random.default_rng(2).normal(6, 1.5, (40, 30)); f = lambda: ns['caratteristiche'](X)
    return [('92 colonne', lambda: f().shape == (40, 92)),
            ('colonne 30–59 con media di riga 0', lambda: np.allclose(f()[:, 30:60].mean(axis=1), 0)),
            ('colonne 60–89 con deviazione standard di riga 1', lambda: np.allclose(f()[:, 60:90].std(axis=1), 1, atol=1e-6)),
            ('le prime 30 colonne sono i voti originali', lambda: np.allclose(f()[:, :30], X))]

def _ver_e21(ns):
    r = np.random.default_rng(3); Tv = r.dirichlet(np.ones(3), 3)
    M = np.empty((5000, 30), int); M[:, 0] = r.integers(0, 3, 5000)
    for t in range(1, 30):
        M[:, t] = np.minimum((r.random((5000, 1)) > np.cumsum(Tv[M[:, t - 1]], 1)).sum(1), 2)
    f = ns['stima_transizioni']
    return [('forma 3×3', lambda: f(M).shape == (3, 3)),
            ('ogni riga somma a 1', lambda: np.allclose(f(M).sum(axis=1), 1)),
            ('stima vicina alla matrice vera (errore < 0,02)', lambda: np.abs(f(M) - Tv).max() < 0.02),
            ('nessuna probabilità nulla (smoothing)', lambda: (f(M[:3]) > 0).all())]

def _ver_e22(ns):
    sim = gara('roshambo')
    D = np.loadtxt(sim.training, dtype=int, max_rows=30000)
    cache = {}
    def o():
        if 'o' not in cache:
            cache['o'] = list(ns['ricostruisci_ordine'](D[:, :30], D[:, 30]))
        return cache['o']
    return [('restituisce 30 colonne distinte', lambda: sorted(o()) == list(range(30))),
            ("l'ordine è quello vero (o il suo rovescio)", lambda: sim.controlla_ordine(o()))]

def _ver_e31(ns):
    r = np.random.default_rng(4); Y = (r.random((300, 7)) < .3).astype(int); P = Y.copy(); P[r.random((300, 7)) < .05] ^= 1
    f = ns['mio_punteggio_tagger']
    return [('vale 1 con previsioni perfette', lambda: abs(f(Y, Y) - 1) < 1e-9),
            ('coincide con la metrica del simulatore', lambda: abs(f(P, Y) - punteggio_tagger(P, Y)) < 1e-9)]

def _prep_e41(ns):
    Xa, ya = atlante(16, seed=21)
    coll = Xa.reshape(4, 4, 56, 56, 3).transpose(0, 2, 1, 3, 4).reshape(224, 224, 3)
    ns['percorso_esempio'] = os.path.join(BASE, 'esempio_collage.png')
    Image.fromarray(coll).save(ns['percorso_esempio'])
    Image.fromarray(coll).convert('RGBA').save(os.path.join(BASE, 'esempio_rgba.png'))
    ns['_coll'], ns['specie_esempio'] = coll, ya

def _ver_e41(ns):
    f, p = ns['carica_collage'], ns['percorso_esempio']
    return [('forma (224, 224, 3)', lambda: f(p).shape == (224, 224, 3)),
            ('tipo uint8', lambda: f(p).dtype == np.uint8),
            ("pixel identici all'originale", lambda: np.array_equal(f(p), ns['_coll'])),
            ('funziona anche con un PNG RGBA', lambda: f(os.path.join(BASE, 'esempio_rgba.png')).shape == (224, 224, 3))]

def _rif(chiave, nome):
    n2 = dict(NS); exec(SOL[chiave], n2); return n2[nome]

def _ver_e42(ns):
    T = atlante(30, seed=5)[0]; ref = _rif('E4.2', 'istogramma_colori'); f = ns['istogramma_colori']
    return [('forma (n, 64) con bins=4', lambda: f(T, 4).shape == (30, 64)),
            ('ogni riga somma a 1', lambda: np.allclose(f(T, 4).sum(axis=1), 1)),
            ('valori uguali a quelli di riferimento', lambda: np.allclose(f(T, 4), ref(T, 4))),
            ('funziona con bins=8', lambda: np.allclose(f(T, 8), ref(T, 8)))]

def _ver_e43(ns):
    Xtr, ytr = atlante(3000, seed=1); Xte, yte = atlante(1000, seed=2); c = {}
    def acc():
        if 'a' not in c:
            t = time.time(); c['a'] = float(np.mean(ns['classifica_tasselli'](Xtr, ytr, Xte) == yte))
            print(f'accuratezza: {100 * c["a"]:.1f}%  ({time.time() - t:.0f} s)')
        return c['a']
    return [('restituisce una previsione per tassello', lambda: acc() is not None), ('accuratezza ≥ 95% su 1 000 tasselli nuovi', lambda: acc() >= 0.95)]

def _ver_e61(ns):
    im = (np.random.default_rng(6).random((224, 224, 3)) * 255).astype(np.uint8); p = os.path.join(BASE, 'prova.pnm')
    def rilegge():
        ns['salva_pnm'](p, im); return np.array_equal(np.asarray(Image.open(p).convert('RGB')), im)
    return [('Pillow rilegge esattamente la stessa immagine', rilegge),
            ('dimensione del file = intestazione + 224·224·3 byte', lambda: os.path.getsize(p) == len(b'P6\n224 224\n255\n') + 224 * 224 * 3)]

def _out(sim, nome='output.txt'):
    return os.path.join(sim.cartella, nome)

def _g1(ns, sim):
    i = sim.richiedi_input(); o = _out(sim); ns['risolvi_alluvione'](sim.training, i, o); return sim.consegna(o)
def _g2(ns, sim):
    i = sim.richiedi_input(); o = _out(sim); ns['risolvi_roshambo'](sim.training, i, o); return sim.consegna(o)
def _g3(ns, sim):
    i = sim.richiedi_input(); o = _out(sim); ns['risolvi_tagger'](sim.train_dir, sim.test_dir, i, o); return sim.consegna(o)
def _g5(ns, sim):
    i = sim.richiedi_input(); o = _out(sim); ns['risolvi_suspets'](sim.dataset, i, o); return sim.consegna(o)
def _g6(ns, sim):
    i = sim.richiedi_input(); o = _out(sim); c0 = sim.bb.chiamate
    ns['risolvi_blackbox'](sim.bb, o, ns.get('BUDGET', 600)); print('chiamate usate:', sim.bb.chiamate - c0); return sim.consegna(o)

def _nie(nome, args, corpo='    # TODO\n    raise NotImplementedError'):
    return f'def {nome}({args}):\n{corpo}\n'

def Q(t, o, c, s):
    return {'t': t, 'o': o, 'c': c, 's': s}

CORSO_VOCI = [
 dict(id='LAB', manuale=['c0-cercare-senza-internet-la-documentazione-e-gia-nel-computer', 'c12-tabella-devo-fare-x-uso-y'], sez=-1, tipo='lab', titolo='Laboratorio libero',
      testo="Uno spazio libero per fare prove. Il codice gira sullo stesso Python degli esercizi (Colab o il tuo PC) e ne condivide le variabili, come in un notebook: qui puoi richiamare le funzioni che hai già scritto. I file delle gare sono nella cartella <code>BASE</code>.",
      starter="# Prova qui! Ctrl+Invio per eseguire\nimport sklearn, scipy\nprint('numpy', np.__version__, '| sklearn', sklearn.__version__)\nprint('cartella di lavoro:', BASE)\n\nx = np.linspace(0, 6.3, 100)\nplt.plot(x, np.sin(x)); plt.title('I grafici compaiono qui sotto')\n"),
 # ---- 0
 dict(id='E0.1', manuale=['c2-nploadtxt-matrice-di-numeri-da-file-di-testo', 'c2-npsavetxt-scrivere-loutput', 'c2-assi-e-riduzioni'], sez=0, tipo='esercizio', titolo='Leggere, calcolare, scrivere', prepara=_prep_e01, verifica=_ver_e01,
      testo='Il ciclo di ogni gara in piccolo: leggi una tabella di numeri da un file di testo, fai un calcolo su ogni riga e scrivi il risultato in un file con il formato richiesto.',
      starter="percorso_voti = os.path.join(BASE, 'voti.txt')\npercorso_medie = os.path.join(BASE, 'medie.txt')\n\n# TODO: leggi percorso_voti, calcola le medie per riga e salvale in percorso_medie con fmt='%.2f'\n\n# Controllo prima di consegnare: il file ha una riga per verifica?\n# print(len(open(percorso_medie).read().splitlines()))   # deve stampare 200\n"),
 dict(id='E0.2', manuale=['c2-broadcasting-e-keepdims'], sez=0, tipo='esercizio', titolo='Togliere la media di ogni riga', verifica=_ver_e02,
      testo="Scrivi la funzione <code>centra_righe(X)</code>, che toglie a ogni riga di una matrice la sua media, <b>senza cicli for</b>. Servirà nella gara <i>Alluvione</i>.",
      starter=_nie('centra_righe', 'X', '    # TODO: una sola riga di codice\n    raise NotImplementedError')),
 dict(id='E0.3', manuale=['c2-tagliare-unimmagine-in-una-griglia-di-tasselli', 'c2-cambiare-forma-reshape-transpose-stack'], sez=0, tipo='esercizio', titolo='Tagliare una griglia di tasselli', verifica=_ver_e03,
      testo="Scrivi la funzione <code>tasselli(img, n)</code>, che taglia un'immagine in una griglia di <code>n × n</code> tasselli. Servirà nella gara <i>Suspets</i>, dove ogni immagine è un collage 4 × 4.",
      starter=_nie('tasselli', 'img, n')),
 dict(id='Q0', manuale=['c2-assi-e-riduzioni', 'c12-comandi-del-terminale-utili'], sez=0, tipo='quiz', titolo='Quiz: fondamenta', domande=[
      Q("<code>X.shape</code> è (100, 30). Cosa restituisce <code>X.mean(axis=1)</code>?", ['30 valori: la media di ogni colonna', '100 valori: la media di ogni riga', 'un solo numero', 'una matrice (100, 30)'], 1, 'Con axis=1 la media si calcola lungo ogni riga: un valore per ciascuna delle 100 righe.'),
      Q("Perché si scrive <code>X - X.mean(axis=1, keepdims=True)</code>?", ['per arrotondare', 'perché la media abbia forma (100, 1) e il broadcasting la sottragga riga per riga', 'per non modificare X', 'è solo stile'], 1, 'Con forma (100,) NumPy proverebbe ad allinearla alle 30 colonne e darebbe errore.'),
      Q('Quale comando conta le righe di un file?', ['<code>ls -l</code>', '<code>head</code>', '<code>wc -l</code>', '<code>cat -n</code>'], 2, '<code>wc -l</code> è il controllo più veloce prima di consegnare.'),
      Q("<code>np.savetxt('out.txt', pred, fmt='%d')</code> con 10000 interi scrive…", ['10000 numeri su una riga', 'un intero per riga, 10000 righe', 'un file binario', 'numeri decimali'], 1, 'Un vettore 1D viene scritto un elemento per riga.')]),
 # ---- 1
 dict(id='E1.1', manuale=['c2-broadcasting-e-keepdims', 'c4-preprocessing'], sez=1, tipo='esercizio', titolo='Le feature giuste', verifica=_ver_e11,
      testo='Scrivi la funzione <code>caratteristiche(X)</code>, che trasforma i 30 voti di ogni verifica nelle feature con cui, nella gara <i>Alluvione</i>, si riconosce la materia.',
      starter=_nie('caratteristiche', 'X', '    # TODO: usa centra_righe e np.hstack\n    raise NotImplementedError')),
 dict(id='G1', manuale=['c4-la-ricetta-in-6-passi', 'c4-quale-modello-scegliere', 'c4-dividere-e-validare'], sez=1, tipo='gara', gara='alluvione', titolo='Gara simulata: Alluvione', esegui=_g1,
      testo='Una gara completa costruita come la selezione 2025–26: dai 30 voti di una verifica devi riconoscere la <b>materia</b> (10 possibili). Scrivi la funzione <code>risolvi_alluvione</code> e premi <b>Consegna</b>.',
      starter="def risolvi_alluvione(training_path, input_path, output_path):\n    D = np.loadtxt(training_path)\n    X, y = D[:, :30], D[:, 30].astype(int)\n    X_test = np.loadtxt(input_path, ndmin=2)\n    # TODO: feature, validazione, scelta del modello, riaddestramento su tutto, previsione\n    pred = np.zeros(len(X_test), dtype=int)      # <- soluzione «pigra»: tutte materia 0 (~10 punti)\n    scrivi_output(output_path, pred)\n"),
 dict(id='Q1', manuale=['c4-dividere-e-validare'], sez=1, tipo='quiz', titolo='Quiz: ML su tabelle', domande=[
      Q('A cosa serve il validation set?', ['ad addestrare più velocemente', 'a stimare il punteggio su dati mai visti e scegliere il modello', 'a pulire i dati', 'a niente se il modello è buono'], 1, 'Il modello ha già visto i dati di addestramento, quindi lì il punteggio è ottimista. Quello su dati tenuti da parte stima il punteggio di gara.'),
      Q("Cosa fa <code>stratify=y</code> in <code>train_test_split</code>?", ['ordina i dati', 'mantiene la stessa proporzione di classi nei due pezzi', 'toglie gli outlier', 'duplica esempi'], 1, 'Così ogni materia pesa nella validazione quanto nei dati completi.'),
      Q('In Alluvione perché NON conviene ordinare i 30 voti di ogni riga?', ['è lento', 'si perde quale studente ha preso quale voto, che distingue le materie', 'sklearn non lo permette', 'conviene, invece'], 1, 'La colonna i è sempre lo stesso studente: ordinando i voti si perde chi è bravo in cosa.'),
      Q('Hai scelto il modello migliore in validazione. E adesso?', ["consegni quello addestrato sull'80%", 'lo riaddestri su tutti i dati e poi predici', 'cambi modello', 'togli la validazione'], 1, 'Il 20% tenuto da parte serviva solo per decidere: ora conviene usare anche quello per imparare.')]),
 # ---- 2
 dict(id='E2.1', manuale=['c2-npaddat-contare-coppie-matrici-di-transizione-confusione', 'c6-catene-di-markov-matrice-di-transizione'], sez=2, tipo='esercizio', titolo='Stimare una matrice di transizione', verifica=_ver_e21,
      testo="Scrivi la funzione <code>stima_transizioni(M)</code>, che stima contando con quale probabilità, a sasso-carta-forbice, ogni mossa segue un'altra. È il mattone del modello di <i>Roshambo</i>.",
      starter=_nie('stima_transizioni', 'M')),
 dict(id='E2.2', manuale=['c6-dipendenza-tra-variabili-informazione-mutua', 'c6-ricostruire-una-struttura-albero-di-copertura-di-peso-massimo'], sez=2, tipo='esercizio', titolo="Ritrovare l'ordine delle colonne", verifica=_ver_e22,
      testo="Scrivi la funzione <code>ricostruisci_ordine(M, g)</code>, che ritrova l'ordine originale delle 30 colonne di Roshambo, rimescolate in modo sconosciuto.",
      starter=_nie('ricostruisci_ordine', 'M, g')),
 dict(id='G2', manuale=['c6-log-verosimiglianza-classificare-con-un-modello-generativo', 'c6-probabilita-da-conteggi-con-smoothing'], sez=2, tipo='gara', gara='roshambo', titolo='Gara simulata: Roshambo', esegui=_g2,
      testo="Una gara completa costruita come la finale 2025–26: dalle 30 mosse (rimescolate) di una partita devi riconoscere <b>quale dei 10 giocatori</b> l'ha giocata. Scrivi la funzione <code>risolvi_roshambo</code> e premi <b>Consegna</b>.",
      starter="def risolvi_roshambo(training_path, input_path, output_path):\n    D = np.loadtxt(training_path, dtype=int)\n    M, g = D[:, :30], D[:, 30]\n    X_test = np.loadtxt(input_path, dtype=int, ndmin=2)\n    # TODO: ordine delle colonne -> modelli per giocatore -> log-verosimiglianza -> argmax\n    pred = np.full(len(X_test), np.bincount(g).argmax())   # <- «pigra»: il giocatore più frequente\n    scrivi_output(output_path, pred)\n"),
 dict(id='Q2', manuale=['c6-log-verosimiglianza-classificare-con-un-modello-generativo'], sez=2, tipo='quiz', titolo='Quiz: probabilità e Markov', domande=[
      Q('In una catena di Markov la mossa successiva dipende…', ['da tutte le mosse precedenti', 'solo dalla mossa attuale', "dalla mossa dell'avversario", 'da nulla'], 1, 'È la proprietà di Markov: conta solo la mossa appena fatta, non quelle prima.'),
      Q('Perché si sommano log-probabilità invece di moltiplicare probabilità?', ['è più elegante', 'il prodotto di 30 numeri piccoli va in underflow (diventa 0)', 'i log sono più precisi sui dati', 'sklearn lo richiede'], 1, 'Il logaritmo trasforma il prodotto in una somma di numeri gestibili, e il giocatore più probabile resta lo stesso.'),
      Q('A cosa serve lo smoothing di Laplace?', ['ad accelerare', 'a evitare probabilità zero per coppie mai viste (log 0 = −∞)', 'a normalizzare', "a ridurre l'overfitting della rete"], 1, "Una sola coppia mai vista nei dati renderebbe impossibile (probabilità 0) l'intera partita."),
      Q("Con punteggio 100·acc⁵, quanto vale un'accuratezza del 95%?", ['95', 'circa 77', 'circa 59', 'circa 50'], 1, '0,95⁵ ≈ 0,774; al 90% si scende a circa 59.'),
      Q("Perché l'informazione mutua va calcolata dentro ogni giocatore?", ['per velocità', 'mescolando i giocatori anche colonne lontane sembrano dipendenti, perché dipendono tutte da chi gioca', 'perché sono 10', 'non serve'], 1, 'Dentro un singolo giocatore ogni mossa dipende davvero solo dalla precedente: le colonne vicine spiccano.')]),
 # ---- 3
 dict(id='E3.1', manuale=['c5-metriche-multi-etichetta', 'c4-misurare-metriche'], sez=3, tipo='esercizio', titolo='Implementare la metrica', verifica=_ver_e31,
      testo='Scrivi la funzione <code>mio_punteggio_tagger(P, Y)</code>, che calcola la metrica della gara <i>Olinfo Tagger</i>. Saper calcolare in locale la metrica esatta è il primo passo di ogni gara: è così che confronti le tue idee. <br><small>Nel testo ufficiale il valore acc viene poi trasformato nel punteggio finale con una formula che non si legge nel PDF: questo simulatore usa semplicemente 100 · acc.</small>',
      starter=_nie('mio_punteggio_tagger', 'P, Y')),
 dict(id='G3', manuale=['c5-leggere-molti-file-di-testo', 'c5-testo-che-e-codice-sorgente', 'c5-piu-etichette-insieme-multi-etichetta'], sez=3, tipo='gara', gara='tagger', titolo='Gara simulata: Tagger', esegui=_g3,
      testo='Una gara completa costruita come la finale 2025–26: dato il codice sorgente C++ di una soluzione, devi indicare quali dei <b>7 tag</b> (le tecniche usate) gli appartengono. Scrivi la funzione <code>risolvi_tagger</code> e premi <b>Consegna</b>.',
      starter="def risolvi_tagger(train_dir, test_dir, input_path, output_path):\n    richiesti = open(input_path).read().split()\n    # TODO: leggi sorgenti e json, vettorizza (TfidfVectorizer), addestra, predici 7 tag per id\n    P = np.zeros((len(richiesti), 7), dtype=int)\n    P[:, 0] = 1                                   # <- «pigra»: solo math\n    scrivi_output(output_path, P)\n"),
 dict(id='Q3', manuale=['c5-countvectorizer-e-tfidfvectorizer'], sez=3, tipo='quiz', titolo='Quiz: testo e codice', domande=[
      Q('TF-IDF dà peso alto a una parola che…', ['compare in tutti i documenti', 'è frequente in quel documento ma rara negli altri', 'è lunga', "è all'inizio"], 1, 'TF conta quante volte la parola compare nel documento; IDF abbassa il peso delle parole presenti quasi ovunque.'),
      Q('Cosa distingue un problema multi-etichetta?', ['più di 2 classi', 'ogni esempio può avere più etichette vere insieme', 'etichette numeriche', 'solo testo'], 1, 'Un sorgente può essere insieme dp e graphs: non si sceglie una sola risposta.'),
      Q('Il modello predice tutti 0 per un sorgente. Cosa fai?', ['lasci così', 'accendi il tag più probabile: il testo garantisce almeno un tag', 'tutti 1', 'scarti la riga'], 1, 'Le garanzie scritte nel testo sono informazioni gratuite: usale.'),
      Q("Perché <code>predict_proba</code> + soglia invece di <code>predict</code>?", ['più veloce', 'puoi tarare la soglia in validazione sulla metrica di gara', 'predict non esiste', 'per avere interi'], 1, 'La soglia 0,5 non è per forza la migliore per la metrica della gara: provane altre in validazione.')]),
 # ---- 4
 dict(id='E4.1', manuale=['c7-pillow-aprire-convertire-salvare'], sez=4, tipo='esercizio', titolo="Caricare un'immagine", prepara=_prep_e41, verifica=_ver_e41,
      testo="Scrivi la funzione <code>carica_collage(percorso)</code>, che apre un'immagine e la restituisce come array NumPy a colori (RGB): il primo passo di ogni problema con le immagini.",
      starter=_nie('carica_collage', 'percorso') + "\n# Per vederlo:\n# plt.imshow(carica_collage(percorso_esempio)); plt.title(str(specie_esempio))\n"),
 dict(id='E4.2', manuale=['c7-descrittori-semplici-istogramma-di-colore', 'c2-npunique-e-npbincount-contare'], sez=4, tipo='esercizio', titolo='Istogramma di colore', verifica=_ver_e42,
      testo='Scrivi la funzione <code>istogramma_colori(T, bins)</code>, che descrive ogni tassello con la distribuzione dei suoi colori: un descrittore semplice e veloce, utile nella gara <i>Suspets</i>.',
      starter=_nie('istogramma_colori', 'T, bins=4')),
 dict(id='E4.3', manuale=['c8-il-ciclo-di-addestramento-da-sapere-a-memoria', 'c8-una-piccola-cnn', 'c8-immagini-da-n-h-w-c-a-n-c-h-w'], sez=4, tipo='esercizio', titolo='Una CNN per i tasselli', verifica=_ver_e43,
      testo='Scrivi la funzione <code>classifica_tasselli(Xtr, ytr, Xte)</code>, che addestra una piccola <b>rete convoluzionale</b> (CNN) a riconoscere la specie di un tassello. In Colab va più veloce con la GPU: <i>Runtime → Cambia tipo di runtime → GPU</i>.',
      starter=_nie('classifica_tasselli', 'Xtr, ytr, Xte', '    import torch, torch.nn as nn\n    # TODO: tensori (N, C, H, W) in [0, 1], rete con Conv2d/ReLU/MaxPool2d, ciclo di addestramento, previsione\n    raise NotImplementedError')),
 dict(id='Q4', manuale=['c7-pillow-aprire-convertire-salvare', 'c8-tensori'], sez=4, tipo='quiz', titolo='Quiz: immagini', domande=[
      Q("Che forma ha <code>np.asarray(Image.open(f).convert('RGB'))</code> per un'immagine 224×224?", ['(3, 224, 224)', '(224, 224, 3)', '(224, 224)', '(50176, 3)'], 1, 'Prima l’altezza, poi la larghezza, poi i 3 canali di colore.'),
      Q('Con array <code>uint8</code>, quanto fa 200 + 100?', ['300', '255', '44', 'errore'], 2, 'uint8 arriva solo a 255: il conto ricomincia da 0 (300 − 256 = 44) senza avvisare. Converti prima in int o float.'),
      Q('Cosa fa <code>nn.MaxPool2d(2)</code>?', ['raddoppia la risoluzione', 'dimezza altezza e larghezza tenendo il massimo di ogni blocco 2×2', 'toglie 2 canali', 'normalizza'], 1, 'Riduce la risoluzione e rende la rete meno sensibile a piccoli spostamenti.'),
      Q('PyTorch si aspetta un batch di immagini nella forma…', ['(N, H, W, C)', '(N, C, H, W)', '(H, W, C, N)', '(C, N, H, W)'], 1, 'Prima il numero di immagini, poi i canali, poi altezza e larghezza: da NumPy serve <code>permute(0, 3, 1, 2)</code>.')]),
 # ---- 5
 dict(id='G5', manuale=['c9-pseudo-etichette-costruirsi-le-etichette-dalla-struttura', 'c9-kmeans-dividere-in-gruppi', 'c9-distanze-e-chi-e-il-piu-diverso'], sez=5, tipo='gara', gara='suspets', titolo='Gara simulata: Suspets', esegui=_g5,
      testo='Una gara completa costruita come la finale 2025–26: in ogni collage 4 × 4 un solo tassello è di una specie diversa dagli altri 15. Trovalo, senza avere etichette. Scrivi la funzione <code>risolvi_suspets</code> e premi <b>Consegna</b>.',
      starter="def risolvi_suspets(dataset_dir, input_path, output_path):\n    nomi = open(input_path).read().split()\n    # TODO: per ogni nome -> carica_collage (E4.1) -> tasselli (E0.3) -> istogramma_colori (E4.2)\n    #       idea 1: il tassello più lontano dalla mediana del suo collage\n    risposte = [0] * len(nomi)                     # <- «pigra»: sempre il tassello 0 (~6 punti)\n    scrivi_output(output_path, risposte)\n"),
 dict(id='Q5', manuale=['c9-kmeans-dividere-in-gruppi'], sez=5, tipo='quiz', titolo='Quiz: non supervisionato', domande=[
      Q('Perché un KMeans a 2 gruppi sui singoli tasselli può fallire?', ['KMeans non va con le immagini', 'la differenza più grande nei dati può essere lo sfondo, non la specie', 'servono 3 gruppi', 'troppi tasselli'], 1, 'Il clustering trova le differenze più evidenti nei dati, che non sono per forza quelle che ti interessano.'),
      Q('Cosa sono le pseudo-etichette?', ['etichette false da ignorare', 'etichette ricavate dalla struttura del problema, rumorose ma utili per addestrare', 'le etichette del test', 'un tipo di rete'], 1, 'Qui ogni tassello prende la specie di maggioranza del suo collage: è sbagliata solo per l’intruso, 1 volta su 16.'),
      Q('Che punteggio si ottiene a caso in Suspets?', ['0', 'circa 6,25', '50', '15'], 1, 'Indovinare 1 posizione su 16 riesce in media 6,25 volte su 100.'),
      Q('Perché la media dei 16 tasselli di un collage aiuta?', ['è più veloce', '15 tasselli su 16 sono della stessa specie, mentre gli sfondi si mescolano', "toglie l'intruso", 'non aiuta'], 1, 'Facendo la media resta ciò che i tasselli hanno in comune (la specie di maggioranza) e si attenua ciò che cambia (gli sfondi).')]),
 # ---- 6
 dict(id='E6.1', manuale=['c7-il-formato-pnm-p6-scritto-a-mano'], sez=6, tipo='esercizio', titolo='Scrivere un PNM a mano', verifica=_ver_e61,
      testo="Scrivi la funzione <code>salva_pnm(percorso, img)</code>, che salva un'immagine nel formato PNM (P6) senza usare librerie. In <i>Blackbox</i> il programma da interrogare accettava anche questo formato, il più semplice da scrivere a mano.",
      starter=_nie('salva_pnm', 'percorso, img')),
 dict(id='G6', manuale=['c10-hill-climbing-con-passo-adattivo', 'c10-ridurre-lo-spazio-di-ricerca', 'c10-stimare-il-gradiente-con-poche-chiamate-spsa'], sez=6, tipo='gara', gara='blackbox', titolo='Gara simulata: Blackbox', esegui=_g6,
      testo="Una gara completa costruita come la finale 2025–26: per ciascuno dei 10 bottoni di una scatola nera trova un'immagine che ottenga il voto più alto possibile, potendo solo fare prove. Scrivi la funzione <code>risolvi_blackbox</code> e premi <b>Consegna</b>.",
      starter="BUDGET = 600\n\ndef risolvi_blackbox(bb, output_path, budget=300):\n    righe = []\n    for k in range(10):\n        # TODO: cerca un'immagine migliore usando al massimo `budget` chiamate a bb.run\n        img = (np.random.default_rng(k).random((224, 224, 3)) * 255).astype(np.uint8)\n        punti, cert = bb.run(k, img)               # <- «pigra»: una sola immagine casuale\n        righe.append(cert)\n    with open(output_path, 'w') as f:\n        f.write('\\n'.join(righe) + '\\n')\n"),
 dict(id='Q6', manuale=['c10-ricerca-casuale-la-base-da-battere'], sez=6, tipo='quiz', titolo='Quiz: black-box', domande=[
      Q('Cosa rende un problema di ottimizzazione "black-box"?', ['è difficile', 'puoi solo valutare la funzione, non conosci formula né gradiente', 'usa immagini nere', 'non ha soluzione'], 1, 'Ogni informazione costa una chiamata: bisogna sceglierle bene.'),
      Q('Perché conviene ottimizzare una griglia piccola (es. 8×8) e ingrandirla?', ['più bella', 'meno parametri: ogni prova cambia zone ampie e si converge prima', 'lo richiede il programma', 'meno memoria'], 1, 'Con meno numeri da sistemare si migliora prima; poi si raffina aumentando la risoluzione.'),
      Q("L'hill climbing accetta una modifica casuale quando…", ['sempre', 'migliora il punteggio', 'peggiora il punteggio', 'ogni 10 prove'], 1, 'Così il voto non scende mai. Per non restare bloccati in un massimo locale si usano riavvii o il simulated annealing.'),
      Q('Cosa vieta il testo di Blackbox?', ['usare numpy', 'più di 100 chiamate', 'guardare dentro o decompilare la scatola', 'usare PNG'], 2, 'La scatola si può interrogare quante volte si vuole, ma non aprire: il regolamento viene prima di tutto.')]),
 # ---- 7
 dict(id='C7', manuale=['c12-checklist-prima-di-ogni-consegna', 'c12-la-strategia-in-tre-tempi'], sez=7, tipo='checklist', titolo='Checklist di gara', checklist=[
      'Leggo per prima la formula del punteggio', 'Consegno una prima soluzione valida entro 30–45 minuti', 'Misuro ogni idea sulla validazione prima di consegnarla',
      "Controllo righe, valori e ordine dell'output", "Uso sempre l'ultimo input scaricato", 'So muovermi nel terminale Linux',
      'Mi alleno senza IA generativa, usando il manuale e la documentazione']),
 dict(id='S7', manuale=['c12-prima-di-scrivere-codice-10-minuti', 'c12-scheletro-di-una-soluzione'], sez=7, tipo='simulazione', titolo='Simulazione a tempo',
      testo="Scegli una gara e una durata: parte il cronometro in alto e si apre la gara. Lavora solo con il tuo codice, senza aprire le soluzioni. La simulazione è superata se consegni un output valido prima che scada il tempo."),
]
VOCI = {v['id']: v for v in CORSO_VOCI}

# ================================================================ consegne dettagliate
# Per ogni attività: dati (con esempio), output atteso, passi, librerie usate, controlli della verifica.

LIBRERIE = {   # nome per pip: (nome da importare, nome leggibile, nota sull'installazione)
    'numpy': ('numpy', 'NumPy', ''),
    'pandas': ('pandas', 'pandas', ''),
    'scikit-learn': ('sklearn', 'scikit-learn', "si installa come <code>scikit-learn</code> ma si importa come <code>sklearn</code>"),
    'scipy': ('scipy', 'SciPy', ''),
    'pillow': ('PIL', 'Pillow', "si installa come <code>pillow</code> ma si importa come <code>PIL</code>"),
    'matplotlib': ('matplotlib', 'Matplotlib', ''),
    'torch': ('torch', 'PyTorch', "sul PC scarica qualche centinaio di MB; per la versione giusta (CPU o GPU) vedi pytorch.org → Get Started"),
}

def versioni_librerie():
    from importlib import metadata
    out = {}
    for nome in LIBRERIE:
        try:
            out[nome] = metadata.version(nome)
        except Exception:
            out[nome] = None
    return out

def _pre(t):
    return '<pre class="es">' + t + '</pre>'

DETTAGLI = {
 'E0.1': dict(
   ragionamento="<p>Il file è una tabella di soli numeri, separati da spazi, tutti con la stessa quantità di valori per riga: è esattamente il formato che <code>np.loadtxt</code> legge in un colpo solo, trasformandolo in una matrice. Una volta che i dati sono una matrice, una riga è una verifica e una colonna è uno studente.</p><p>La richiesta è «una media per verifica», cioè un numero per ogni <b>riga</b>: in NumPy si ottiene con <code>mean(axis=1)</code>, senza cicli. L'output deve avere un valore per riga e 2 decimali: <code>np.savetxt</code> scrive un vettore un elemento per riga, e il parametro <code>fmt</code> fissa il formato dei numeri.</p>",
   dati="Il file <code>voti.txt</code> è già nella cartella di lavoro: il percorso completo è nella variabile <code>percorso_voti</code>. "
        "Il file ha <b>200 righe</b>. Ogni riga è una verifica e contiene <b>30 voti</b> separati da uno spazio, uno per studente (da 2 a 10, a mezzi punti). Inizia così:"
        + _pre('6.5 6.5 7.5 6.5 6.0 7.0 8.0 7.5 …   ← 30 voti\n5.0 6.0 6.5 7.0 7.0 7.0 5.5 6.5 …   ← 30 voti'),
   output="Il file <code>medie.txt</code> (percorso in <code>percorso_medie</code>) con <b>200 righe</b>: in ogni riga la media dei 30 voti della verifica corrispondente, con <b>2 decimali</b>. Inizia così:" + _pre('6.35\n6.87\n…'),
   passi=["Leggi il file con <code>X = np.loadtxt(percorso_voti)</code>: ottieni una matrice. Stampa <code>X.shape</code> e controlla che sia <code>(200, 30)</code>.",
          "Calcola la media di ogni riga con <code>X.mean(axis=1)</code>: ottieni 200 numeri, uno per verifica. Con <code>axis=0</code> otterresti invece 30 numeri, la media di ogni studente.",
          "Salva con <code>np.savetxt(percorso_medie, medie, fmt='%.2f')</code>: <code>fmt='%.2f'</code> scrive ogni numero con 2 decimali.",
          "Premi <b>Esegui</b> e guarda l'output; quando ti convince, premi <b>Verifica</b>."],
   librerie=[('numpy', '<code>np.loadtxt</code>, <code>mean</code>, <code>np.savetxt</code>')],
   controlli=['medie.txt esiste e ha una riga per verifica', 'ogni valore è la media della verifica corrispondente', 'ogni valore ha esattamente 2 decimali']),
 'E0.2': dict(
   ragionamento='<p>Togliere la media a ogni riga vuol dire calcolare <i>n</i> medie e sottrarre a ogni elemento quella della sua riga. Si potrebbe fare con un ciclo, ma NumPy lo fa da solo con il <b>broadcasting</b>: quando sottrai una matrice <code>(n, m)</code> e una <code>(n, 1)</code>, la colonna di medie viene «allungata» su tutte le <i>m</i> colonne.</p><p>Il punto delicato è la forma: <code>X.mean(axis=1)</code> da sola dà un vettore <code>(n,)</code>, che NumPy allinea alle colonne, non alle righe. <code>keepdims=True</code> conserva la forma <code>(n, 1)</code> e fa andare ogni media sulla riga giusta.</p>',
   dati="Una matrice NumPy <code>X</code> con <i>n</i> righe e <i>m</i> colonne, per esempio i voti di <i>n</i> verifiche.",
   output="Una matrice della <b>stessa forma</b>, in cui da ogni elemento è stata sottratta la media della sua riga. Dopo, ogni riga ha media 0."
          + _pre('X = [[6, 7, 8],        centra_righe(X) = [[-1, 0, 1],\n     [4, 5, 9]]                          [-2, -1, 3]]'),
   passi=["Calcola la media di ogni riga con <code>X.mean(axis=1, keepdims=True)</code>: la forma è <code>(n, 1)</code>.",
          "Sottraila a <code>X</code>: grazie al <i>broadcasting</i>, NumPy toglie la media di ogni riga da tutti gli elementi di quella riga.",
          "Prova anche senza <code>keepdims=True</code>: la media ha forma <code>(n,)</code>, NumPy la confronta con le colonne e dà errore (o, se righe e colonne sono tante uguali, un risultato sbagliato)."],
   librerie=[('numpy', 'medie per riga e broadcasting')],
   controlli=['restituisce la stessa forma', 'ogni riga ha media 0', 'non cambia le differenze tra colonne']),
 'E0.3': dict(
   ragionamento="<p>Un tassello è un rettangolo di pixel: ritagliarlo con le fette <code>img[r*t:(r+1)*t, c*t:(c+1)*t]</code> è la soluzione più diretta. L'ordine richiesto (per riga, da sinistra a destra) si ottiene facendo variare <code>c</code> dentro <code>r</code> nel doppio ciclo.</p><p>La versione senza cicli parte da un'osservazione: l'indice di riga di un pixel si può scrivere come <i>riga della griglia × t + riga dentro il tassello</i>, e lo stesso per le colonne. <code>reshape(n, t, n, t, C)</code> separa proprio questi quattro indici. A quel punto basta riordinarli con <code>transpose</code> per avere prima i due della griglia e poi i due interni al tassello, e infine unire i due della griglia in un unico numero da 0 a <code>n*n - 1</code>.</p>",
   dati="Un'immagine come array NumPy <code>img</code> di forma <code>(H, W, C)</code>: altezza, larghezza, canali di colore. L'immagine è quadrata e il lato è divisibile per <code>n</code>.",
   output="Un array di forma <code>(n*n, H/n, W/n, C)</code>: i tasselli numerati <b>per riga, da sinistra a destra, dall'alto in basso</b>."
          + _pre('griglia 4×4:   0  1  2  3\n               4  5  6  7\n               8  9 10 11\n              12 13 14 15'),
   passi=["Calcola il lato del tassello: <code>t = img.shape[0] // n</code>.",
          "Primo modo, più leggibile: un doppio ciclo su riga <code>r</code> e colonna <code>c</code> che ritaglia <code>img[r*t:(r+1)*t, c*t:(c+1)*t]</code>, poi <code>np.stack</code>.",
          "Secondo modo, senza cicli: <code>img.reshape(n, t, n, t, C)</code>, poi <code>transpose(0, 2, 1, 3, 4)</code> per mettere vicini gli indici della griglia, poi <code>reshape(n*n, t, t, C)</code>.",
          "Prova su un'immagine piccola (per esempio <code>np.arange(8*8*3).reshape(8, 8, 3)</code>) che il tassello 1 sia quello a destra dello 0 e il 4 quello sotto."],
   librerie=[('numpy', '<code>reshape</code>, <code>transpose</code>, <code>stack</code>')],
   controlli=['forma (16, 2, 2, 3) su un\'immagine 8×8 con n=4', 'il tassello 0 è in alto a sinistra', 'il tassello 1 è a destra dello 0', 'il tassello 4 è sotto lo 0', 'funziona anche con n=2']),
 'E1.1': dict(
   ragionamento="<p>Partiamo da come nascono i voti. Il voto di uno studente in una verifica dipende da quanto è bravo in quella materia, da quanto è difficile la verifica e da un po' di caso. La difficoltà sposta in su o in giù <b>tutta la riga</b>: una verifica facile di storia e una difficile di storia hanno numeri diversi, ma la stessa «forma», perché i più bravi in storia restano sopra gli altri.</p><p>Togliendo la media di riga si elimina lo spostamento dovuto alla difficoltà; dividendo per la deviazione standard si elimina anche quanto la verifica era «selettiva». Resta il profilo degli studenti, che è ciò che distingue le materie. Media e deviazione non si buttano via: potrebbero comunque dire qualcosa (per esempio, una materia in cui i voti sono in media più bassi), e sarà il modello a decidere quanto pesano.</p>",
   dati="La matrice <code>X</code> dei voti, forma <code>(n, 30)</code>: una verifica per riga. La colonna <i>i</i> è sempre lo stesso studente.",
   output="Una matrice <code>(n, 92)</code>. Le colonne sono, nell'ordine:<ul><li>0–29: i 30 voti;</li><li>30–59: i voti meno la media della riga;</li><li>60–89: gli <b>z-score</b> di riga, cioè i voti centrati divisi per la deviazione standard della riga;</li><li>90: la media della riga;</li><li>91: la deviazione standard della riga.</li></ul>",
   passi=["Riusa <code>centra_righe</code> dell'esercizio E0.2 per i voti centrati.",
          "Calcola la deviazione standard di riga con <code>X.std(axis=1, keepdims=True)</code> e aggiungi un numero piccolissimo (<code>+ 1e-9</code>): se tutti i voti di una verifica fossero uguali, divideresti per zero.",
          "Affianca i pezzi con <code>np.hstack([...])</code>. Tutti devono avere <code>n</code> righe: per questo media e deviazione vanno tenute con forma <code>(n, 1)</code>.",
          "Perché queste feature? Una verifica facile alza tutti i voti, una difficile li abbassa: togliendo media e scala resta chi è andato meglio e chi peggio, e questo cambia da materia a materia."],
   librerie=[('numpy', '<code>mean</code>, <code>std</code>, <code>hstack</code>')],
   controlli=['92 colonne', 'colonne 30–59 con media di riga 0', 'colonne 60–89 con deviazione standard di riga 1', 'le prime 30 colonne sono i voti originali']),
 'G1': dict(
   ragionamento="<p>È un problema di <b>classificazione</b> con esempi già etichettati: 100 000 verifiche di cui conosciamo la materia. La strada standard è addestrare un modello su questi esempi e usarlo sulle verifiche nuove. Le feature di E1.1 servono perché il modello veda il profilo degli studenti e non la difficoltà della singola verifica.</p><p>Quale modello? Se ogni materia produce verifiche «simili tra loro» con un po' di rumore, i punti di ogni materia formano nuvole attorno a un profilo medio: è il caso ideale per i modelli lineari come LDA e regressione logistica, che sono anche veloci. Non sapendo in anticipo quale vada meglio, si tiene da parte il 20% dei dati e si misura: il punteggio sulla validazione stima quello di gara. Alla fine si riaddestra il migliore su tutti i dati, perché più esempi danno un modello più preciso.</p>",
   dati="La tua funzione riceve tre percorsi.<ul><li><code>training_path</code>: <b>100 000 righe</b>, ognuna con 30 voti e, in fondo, la <b>materia</b> (intero da 0 a 9).</li>"
        "<li><code>input_path</code>: <b>10 000 righe</b> con i soli 30 voti: la materia è da indovinare.</li></ul>"
        + _pre('training_data.txt   5.0 2.5 5.5 6.0 … 6.0 6.5 1   ← 30 voti, poi la materia\n                    4.5 4.5 5.0 5.5 … 6.0 6.0 4\ninput               6.0 6.5 8.0 8.0 … 9.0 7.0     ← solo i 30 voti'),
   output="In <code>output_path</code> <b>10 000 righe</b>, ognuna con la materia prevista (intero 0–9) nello stesso ordine dell'input. Punteggio: <code>100 · corrette / 10 000</code>. Rispondere sempre la stessa materia vale circa 10 punti. Nella selezione vera 2025–26 il primo ha fatto 88,94, ma su dati diversi da questi: il confronto è solo indicativo.",
   passi=["Leggi il training con <code>np.loadtxt</code> e separa <code>X = D[:, :30]</code> e <code>y = D[:, 30].astype(int)</code>.",
          "Costruisci le feature con <code>caratteristiche(X)</code> (esercizio E1.1).",
          "Dividi in addestramento e validazione con <code>train_test_split(..., test_size=0.2, stratify=y, random_state=0)</code>.",
          "Prova almeno due modelli, per esempio <code>LinearDiscriminantAnalysis()</code> e <code>make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))</code>, e stampa l'accuratezza di ognuno sulla validazione (<code>modello.score(Xva, yva)</code>).",
          "Riaddestra il migliore su <b>tutti</b> i dati, predici l'input e scrivi il risultato con <code>scrivi_output(output_path, pred)</code>.",
          "Premi <b>Consegna</b>: la palestra genera un nuovo input, esegue la tua funzione e calcola il punteggio. Puoi consegnare quante volte vuoi: conta il migliore."],
   librerie=[('numpy', 'lettura e feature'), ('scikit-learn', '<code>train_test_split</code>, <code>LinearDiscriminantAnalysis</code>, <code>LogisticRegression</code>, <code>StandardScaler</code>, <code>make_pipeline</code>')],
   controlli=['il file ha esattamente 10 000 righe', 'ogni riga è un intero da 0 a 9', 'punteggio = percentuale di materie indovinate']),
 'E2.1': dict(
   ragionamento="<p>Una matrice di transizione risponde alla domanda «dopo la mossa <i>a</i>, con che probabilità viene <i>b</i>?». Il modo più naturale di stimarla è contare: quante volte, nei dati, dopo <i>a</i> è venuto <i>b</i>, diviso per quante volte è comparso <i>a</i> seguito da qualcosa. Per questo bastano le coppie di mosse consecutive, che si ottengono affiancando la matrice senza l'ultima colonna e quella senza la prima.</p><p>Due accorgimenti. Se una coppia non compare mai, il conteggio dà probabilità 0, e più avanti un logaritmo di 0 renderebbe impossibile un'intera partita: partire da 1 invece che da 0 (smoothing di Laplace) evita il problema senza spostare quasi nulla quando i dati sono tanti. E per contare tante coppie in un colpo solo serve <code>np.add.at</code>, perché l'assegnazione normale con indici ripetuti conta ogni coppia una volta sola.</p>",
   dati="Una matrice <code>M</code> di interi, forma <code>(n, 30)</code>: ogni riga è una partita di 30 mosse <b>in ordine</b> (0 = sasso, 1 = carta, 2 = forbice).",
   output="Una matrice <code>T</code> 3 × 3: <code>T[a, b]</code> è la probabilità che dopo la mossa <code>a</code> venga la mossa <code>b</code>. Ogni riga somma a 1. Un esempio di come può venire:"
          + _pre('             dopo: sasso carta forbice\nprima sasso    [ 0.10  0.80  0.10 ]\n      carta    [ 0.10  0.10  0.80 ]\n      forbice  [ 0.80  0.10  0.10 ]'),
   passi=["Le coppie di mosse consecutive si ottengono affiancando <code>M[:, :-1]</code> (tutte le mosse tranne l'ultima: «prima») e <code>M[:, 1:]</code> (tutte tranne la prima: «dopo»).",
          "Parti da una matrice di <b>uni</b> (<code>np.ones((3, 3))</code>) invece che di zeri: è lo <i>smoothing di Laplace</i>, che evita probabilità zero.",
          "Conta le coppie con <code>np.add.at(T, (prima.ravel(), dopo.ravel()), 1)</code>. Attenzione: <code>T[prima, dopo] += 1</code> sembra uguale ma conta una sola volta le coppie ripetute.",
          "Dividi ogni riga per la sua somma: <code>T / T.sum(axis=1, keepdims=True)</code>."],
   librerie=[('numpy', '<code>np.add.at</code>, somme per riga')],
   controlli=['forma 3×3', 'ogni riga somma a 1', 'stima vicina alla matrice vera (errore < 0,02)', 'nessuna probabilità nulla (smoothing)']),
 'E2.2': dict(
   ragionamento="<p>In una catena di Markov ogni mossa dipende direttamente solo dalla precedente. Quindi due colonne che erano <b>vicine nel tempo</b> sono molto legate tra loro, e più sono lontane più il legame si indebolisce. Se misuriamo quanto ogni coppia di colonne è legata, le coppie più legate ci dicono quali colonne erano vicine.</p><p>La misura adatta è l'informazione mutua, che funziona con valori discreti come 0/1/2 e coglie qualsiasi tipo di dipendenza. Va calcolata <b>dentro ogni giocatore</b>: mescolando partite di giocatori diversi, anche colonne lontane sembrano legate, perché dipendono tutte da chi sta giocando. Infine bisogna mettere in fila le 30 colonne usando i legami più forti: collegarle con l'albero che ha la somma di legami più alta (Chow–Liu) ricostruisce proprio una catena, che si percorre da un capo all'altro. Il verso non importa: letta al contrario, una catena di Markov è ancora una catena di Markov.</p>",
   dati="<code>M</code>: una matrice di partite, una per riga, con le 30 colonne <b>rimescolate</b> (sempre allo stesso modo in tutte le righe). <code>g</code>: per ogni riga il giocatore, da 0 a 9. Una riga, con il giocatore in fondo:" + _pre('2 0 1 2 2 1 2 2 0 2 0 0 1 2 0 2 0 0 2 0 0 1 2 2 2 0 0 2 2 0  → giocatore 1') + "La verifica usa i dati della gara simulata Roshambo: la prima volta li prepara (pochi secondi).",
   output="La lista dei 30 indici di colonna <b>nell'ordine in cui le mosse sono state giocate</b>, per esempio <code>[17, 4, 22, …]</code>: la prima mossa è nella colonna 17, la seconda nella 4 e così via. Va bene anche l'ordine rovesciato, perché una catena di Markov letta al contrario è ancora una catena di Markov.",
   passi=["Per ogni giocatore <code>k</code> prendi le sue righe <code>M[g == k]</code> e calcola l'informazione mutua tra ogni coppia di colonne con <code>mutual_info_score</code>: ottieni una matrice 30 × 30.",
          "Fai la media pesata delle 10 matrici (peso = frazione di righe di quel giocatore). Prova anche a calcolarla su tutte le righe insieme, senza dividere per giocatore: vedrai che non funziona.",
          "Collega le colonne più dipendenti con l'albero di copertura di peso massimo: <code>minimum_spanning_tree(-I)</code> (il segno meno trasforma «minimo» in «massimo»).",
          "Se tutto va bene l'albero è un'unica fila di colonne: parti da un estremo (una colonna con un solo vicino) e seguila fino in fondo."],
   librerie=[('numpy', 'matrici e maschere'), ('scikit-learn', '<code>mutual_info_score</code>'), ('scipy', '<code>scipy.sparse.csgraph.minimum_spanning_tree</code>')],
   controlli=['restituisce 30 colonne distinte', "l'ordine è quello vero (o il suo rovescio)"]),
 'G2': dict(
   ragionamento='<p>Il testo dice come sono stati generati i dati: ogni giocatore sceglie la mossa in base alla precedente, sempre con le stesse probabilità. Quando si conosce il meccanismo che produce i dati conviene un modello <b>generativo</b>: per ogni giocatore si stimano le sue probabilità, e una partita nuova si assegna al giocatore che aveva più probabilità di giocarla esattamente così.</p><p>Per usare il modello le mosse devono essere in ordine, per questo serve prima E2.2. La probabilità di una partita è il prodotto della probabilità della prima mossa e delle 29 transizioni; con 30 numeri piccoli il prodotto diventa troppo vicino a 0 per il computer, quindi si sommano i logaritmi, che danno la stessa classifica tra i giocatori. Il punteggio 100·accuratezza⁵ premia molto gli ultimi punti percentuali: un modello che rispecchia esattamente come sono nati i dati è la scelta che li guadagna.</p>',
   dati="<ul><li><code>training_path</code>: <b>100 000 righe</b>, ognuna con 30 mosse (0/1/2) con le colonne mescolate e, in fondo, il <b>giocatore</b> (0–9).</li>"
        "<li><code>input_path</code>: <b>10 000 righe</b> con le sole 30 mosse, mescolate allo stesso modo.</li></ul>"
        + _pre('training_data.txt   2 0 1 2 2 1 2 … 2 2 0 1   ← 30 mosse, poi il giocatore\ninput               1 2 1 2 2 0 2 … 0 2 2     ← solo le 30 mosse') +
        "Ogni giocatore sceglie la mossa in base alla propria mossa precedente, sempre con le stesse probabilità: una catena di Markov diversa per ogni giocatore.",
   output="In <code>output_path</code> 10 000 righe, ognuna con il giocatore previsto (0–9). Punteggio: <code>100 · accuratezza⁵</code>. Il 90% di risposte giuste vale circa 59 punti, il 95% circa 77. Rispondere sempre lo stesso giocatore vale quasi zero.",
   passi=["Ricostruisci l'ordine delle colonne con <code>ricostruisci_ordine</code> (E2.2) su un campione del training (bastano 30 000 righe) e riordina training e input con <code>M[:, ordine]</code>.",
          "Per ogni giocatore stima due cose: con che probabilità inizia con 0, 1 o 2 (conta, aggiungi 1 a ogni conteggio, dividi per il totale) e la <b>matrice di transizione</b> con <code>stima_transizioni</code> (E2.1). Passa ai logaritmi con <code>np.log</code>.",
          "Per ogni partita dell'input e per ciascuno dei 10 giocatori somma 30 logaritmi: quello della prima mossa e quelli delle 29 transizioni. Ottieni una matrice <code>(10 000, 10)</code>.",
          "Il giocatore previsto è quello con la somma più alta: <code>argmax(axis=1)</code>."],
   librerie=[('numpy', 'conteggi, logaritmi, <code>argmax</code>'), ('scikit-learn', 'informazione mutua (tramite E2.2)'), ('scipy', 'albero di copertura (tramite E2.2)')],
   controlli=['il file ha esattamente 10 000 righe', 'ogni riga è un intero da 0 a 9', 'punteggio = 100 · accuratezza⁵']),
 'E3.1': dict(
   ragionamento='<p>In gara il punteggio si vede solo consegnando, e non si può consegnare per ogni prova. Per confrontare due idee bisogna quindi calcolare in locale <b>esattamente</b> la metrica del testo, sui dati di validazione. Tradurre la formula in codice significa riconoscere le due quantità che la compongono.</p><p><code>total_acc</code> guarda i singoli tag: è la frazione di caselle giuste nella matrice. <code>true_acc</code> guarda i sorgenti interi: una riga conta solo se tutte e 7 le caselle sono giuste, che in NumPy è <code>all(axis=1)</code>. Leggendo la formula si capisce anche la strategia: siccome <code>true_acc</code> pesa per il 97%, conviene puntare a sorgenti completamente giusti piuttosto che a tanti tag giusti sparsi.</p>',
   dati="Due matrici di 0 e 1 di forma <code>(n, 7)</code>: <code>P</code> (le tue previsioni) e <code>Y</code> (i tag veri). Ogni riga è un sorgente, ogni colonna un tag.",
   output="Un numero tra 0 e 1, calcolato così: <code>sqrt(total_acc · (0.03 + 0.97 · true_acc))</code>. <code>total_acc</code> è la frazione di <b>singoli tag</b> giusti; <code>true_acc</code> è la frazione di sorgenti con <b>tutti e 7</b> i tag giusti. Un esempio con 2 sorgenti:"
          + _pre('P = [[1,0,1,0,0,0,0],   Y = [[1,0,1,0,0,0,0],    total_acc = 13/14\n     [0,1,0,0,0,0,1]]       [0,1,0,0,0,0,0]]    true_acc  = 1/2'),
   passi=["<code>P == Y</code> è una matrice di vero/falso (vero dove il tag è giusto): la sua media è <code>total_acc</code>.",
          "<code>(P == Y).all(axis=1)</code> dice per ogni riga se tutti i tag sono giusti: la sua media è <code>true_acc</code>.",
          "Applica la formula con <code>np.sqrt</code> e restituisci un <code>float</code>.",
          "Nota quanto pesa <code>true_acc</code>: un sorgente con 6 tag giusti su 7 conta quasi come uno tutto sbagliato."],
   librerie=[('numpy', 'confronti e medie')],
   controlli=['vale 1 con previsioni perfette', 'coincide con la metrica del simulatore']),
 'G3': dict(
   ragionamento="<p>Ogni sorgente può avere più tag insieme: è un problema <b>multi-etichetta</b>. Il modo più semplice di affrontarlo è dividerlo in 7 domande sì/no, una per tag, con un classificatore per ognuna: è quello che fa <code>OneVsRestClassifier</code>.</p><p>Per classificare del testo bisogna trasformarlo in numeri. I nomi delle variabili sono anonimi, ma restano le parole chiave e le funzioni della libreria standard, che tradiscono la tecnica usata: <code>priority_queue</code> fa pensare a strutture dati, <code>lower_bound</code> a ricerca binaria, una tabella riempita con <code>max</code> alla programmazione dinamica. TF-IDF conta queste parole dando più peso a quelle caratteristiche di un sorgente e meno a quelle presenti ovunque, come <code>int</code> o <code>cin</code>. Infine si sfrutta il testo: «ogni sorgente ha almeno un tag» è un'informazione gratuita, e la soglia per dire «sì» si sceglie guardando la metrica di E3.1, non per forza a 0,5.</p>",
   dati="<ul><li><code>train_dir/submissions/</code>: 10 000 sorgenti C++ (<code>00001.cpp</code> … <code>10000.cpp</code>) con i nomi delle variabili anonimizzati.</li>"
        "<li><code>train_dir/data/</code>: per ogni sorgente un file JSON con i tag, per esempio <code>00001.json</code> contiene <code>{\"tags\": [0, 0, 0, 0, 0, 0, 1]}</code> (solo graphs).</li>"
        "<li><code>test_dir/submissions/</code>: i sorgenti da classificare.</li><li><code>input_path</code>: 4 000 righe, ognuna con l'id di un sorgente di test (per esempio <code>00042</code>).</li></ul>"
        "I 7 tag sono, in quest'ordine: math, greedy, dp, strings, data_structures, binary_search, graphs. Ogni sorgente ha almeno un tag. Un pezzo di <code>00001.cpp</code>:" + _pre('vector<vector<int>> v13(v15);\nwhile (v29 < v21) { int v26 = (v29 + v21) / 2;\nfor (int v11 = 0; v11 < v15; v11++) { v1 += v18[v11]; }') + "Qui il codice è sintetico; nella gara vera i sorgenti erano soluzioni reali.",
   output="In <code>output_path</code> 4 000 righe, ognuna con <b>7 valori 0/1 separati da uno spazio</b>, nell'ordine degli id dell'input:" + _pre('0 0 1 0 1 0 0\n1 0 1 0 0 0 0\n…') + "Punteggio: <code>100 · acc</code> con la metrica dell'esercizio E3.1.",
   passi=["Elenca gli id del training con <code>sorted(os.listdir(...))</code> (togliendo <code>.cpp</code>), leggi ogni sorgente come testo e i suoi tag con <code>json.load</code>. Alla fine <code>Y</code> è una matrice <code>(10000, 7)</code>.",
          "Trasforma i sorgenti in numeri con <code>TfidfVectorizer</code>. Per il codice conviene un <code>token_pattern</code> che tenga anche simboli come <code>&lt;</code>, <code>[</code>, <code>%</code>: il manuale (capitolo 5) ne propone uno.",
          "Addestra un classificatore per ogni tag con <code>OneVsRestClassifier(LogisticRegression(...))</code> e misura la metrica di E3.1 su una parte dei dati tenuta da parte per la validazione.",
          "Per i sorgenti dell'input calcola le probabilità con <code>predict_proba</code> e metti 1 dove superano una soglia (0,5 per iniziare). Se un sorgente resta senza tag, metti 1 al tag più probabile.",
          "Scrivi con <code>scrivi_output(output_path, P)</code>: se <code>P</code> è una matrice, scrive i 7 valori di ogni riga separati da spazi."],
   librerie=[('numpy', 'matrici di tag'), ('scikit-learn', '<code>TfidfVectorizer</code>, <code>OneVsRestClassifier</code>, <code>LogisticRegression</code>, <code>train_test_split</code>')],
   controlli=['il file ha esattamente 4 000 righe', 'ogni riga ha 7 valori, tutti 0 o 1', 'punteggio = 100 · metrica di E3.1']),
 'E4.1': dict(
   ragionamento="<p>Le immagini arrivano come file (PNG, JPG), ma tutti gli strumenti di calcolo lavorano su array NumPy. Pillow è la libreria standard per aprire i formati di immagine, e <code>np.asarray</code> trasforma l'immagine aperta in una matrice di pixel.</p><p>Il passaggio <code>convert('RGB')</code> serve a rendere tutte le immagini uguali: un PNG può avere un quarto canale di trasparenza, un'immagine in bianco e nero ne ha uno solo. Se le immagini avessero forme diverse, il codice che le confronta si romperebbe o darebbe risultati sbagliati. Convertire sempre all'inizio evita sorprese più avanti.</p>",
   dati="Un'immagine PNG di 224 × 224 pixel: un collage 4 × 4 di tasselli da 56 × 56. Ogni tassello è un disegno semplificato di una di due specie: 0 = «scimpanzé», 1 = «passero». Il percorso del file è in <code>percorso_esempio</code>, la specie di ogni tassello in <code>specie_esempio</code>. La verifica prova anche un PNG con il canale di trasparenza (RGBA), che ha 4 canali invece di 3.",
   output="Un array NumPy di forma <code>(224, 224, 3)</code> e tipo <code>uint8</code>, con i canali in ordine RGB.",
   passi=["Apri il file con <code>Image.open(percorso)</code> (Pillow).",
          "Converti con <code>.convert('RGB')</code>: toglie il canale di trasparenza e porta a 3 canali anche le immagini in bianco e nero.",
          "Passa ad array con <code>np.asarray(...)</code> e controlla <code>shape</code> e <code>dtype</code>.",
          "Per guardarla scrivi <code>plt.imshow(carica_collage(percorso_esempio))</code> e premi Esegui: il disegno compare sotto l'output."],
   librerie=[('pillow', '<code>Image.open</code>, <code>convert</code>'), ('numpy', '<code>np.asarray</code>'), ('matplotlib', 'per guardare l\'immagine (facoltativo)')],
   controlli=['forma (224, 224, 3)', 'tipo uint8', "pixel identici all'originale", 'funziona anche con un PNG RGBA']),
 'E4.2': dict(
   ragionamento="<p>Per confrontare tasselli bisogna descriverli con numeri. Confrontare i pixel uno per uno funziona male: lo stesso animale spostato di poco dà pixel completamente diversi. Un istogramma di colore invece conta <b>quanti</b> pixel hanno ogni colore, non <b>dove</b> sono, quindi non cambia se l'animale si sposta o si gira.</p><p>I colori possibili sono 256 × 256 × 256: troppi per contarli uno per uno. Raggruppandoli in poche fasce per canale si ottengono poche decine di «scatole», abbastanza per distinguere un pelo scuro da un piumaggio grigio. Dividere per il numero di pixel rende confrontabili tasselli di dimensioni diverse.</p>",
   dati="Un array <code>T</code> di forma <code>(n, h, w, 3)</code> e tipo <code>uint8</code>: <i>n</i> tasselli a colori.",
   output="Una matrice <code>(n, bins³)</code>. Ogni canale (rosso, verde, blu) si divide in <code>bins</code> fasce: con <code>bins=4</code> le fasce sono 0–63, 64–127, 128–191, 192–255 e le combinazioni di colore («scatole») sono 4 × 4 × 4 = 64. Per ogni tassello la riga contiene la frazione dei suoi pixel che cade in ciascuna scatola, quindi somma a 1." + _pre('pixel (200, 30, 90) con bins=4\n  fasce: rosso 3, verde 0, blu 1\n  scatola: 3·16 + 0·4 + 1 = 49'),
   passi=["Trova la fascia di ogni canale: <code>(T.astype(int) * bins) // 256</code> dà valori da 0 a <code>bins-1</code>. Converti prima a <code>int</code>: con <code>uint8</code> la moltiplicazione supererebbe 255.",
          "Combina le tre fasce nel numero della scatola: <code>r*bins*bins + g*bins + b</code>, come nell'esempio.",
          "Per ogni tassello conta quanti pixel cadono in ogni scatola con <code>np.bincount(..., minlength=bins**3)</code>: <code>minlength</code> garantisce che la riga sia lunga <code>bins³</code> anche se alcune scatole sono vuote.",
          "Dividi ogni riga per il numero di pixel del tassello."],
   librerie=[('numpy', '<code>astype</code>, <code>reshape</code>, <code>np.bincount</code>')],
   controlli=['forma (n, 64) con bins=4', 'ogni riga somma a 1', 'valori uguali a quelli di riferimento', 'funziona con bins=8']),
 'E4.3': dict(
   ragionamento="<p>Gli istogrammi guardano solo i colori; una rete convoluzionale impara da sola quali <b>forme</b> contano (bordi, macchie, occhi, becco) a partire dagli esempi etichettati. È lo strumento standard per classificare immagini, e una rete piccola basta per tasselli da 56 × 56.</p><p>La struttura segue un'idea semplice: i filtri di <code>Conv2d</code> riconoscono motivi locali, <code>MaxPool2d</code> riduce la risoluzione così che gli strati successivi vedano zone più ampie, e alla fine una media su tutta l'immagine e uno strato lineare danno un punteggio per ciascuna delle 2 specie. L'addestramento è sempre lo stesso ciclo: previsione, misura dell'errore (loss), calcolo di come correggere i pesi, correzione. I dati vanno messi nella forma che PyTorch si aspetta (prima i canali, poi altezza e larghezza) e scalati tra 0 e 1, perché la rete impara meglio con numeri piccoli.</p>",
   dati="<ul><li><code>Xtr</code>: 3 000 tasselli, forma <code>(3000, 56, 56, 3)</code>, tipo <code>uint8</code>.</li><li><code>ytr</code>: la specie di ognuno (0 o 1).</li><li><code>Xte</code>: 1 000 tasselli nuovi da classificare.</li></ul>Per fare prove da solo, <code>X, y = atlante(n)</code> genera <i>n</i> tasselli con la loro specie.",
   output="Un array di 1 000 interi (0 o 1), le specie previste per <code>Xte</code>. Obiettivo: <b>accuratezza ≥ 95%</b>.",
   passi=["Converti le immagini in tensori PyTorch di forma <code>(N, 3, 56, 56)</code> con valori tra 0 e 1: <code>torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2) / 255</code>. Le etichette vanno in <code>torch.tensor(y, dtype=torch.long)</code>.",
          "Costruisci una piccola rete con <code>nn.Sequential</code>: 2–3 blocchi <code>Conv2d → ReLU → MaxPool2d</code>, poi <code>AdaptiveAvgPool2d(1)</code>, <code>Flatten</code>, <code>Linear(…, 2)</code>.",
          "Addestra per alcune epoche (5 bastano), a gruppi di 64 esempi. Per ogni gruppo: <code>opt.zero_grad()</code>, calcolo della loss con <code>nn.CrossEntropyLoss()</code>, <code>loss.backward()</code>, <code>opt.step()</code>, con <code>opt = torch.optim.Adam(rete.parameters(), lr=1e-3)</code>. Stampa la loss a ogni epoca: la vedi scendere mentre la rete impara.",
          "Per prevedere: <code>rete.eval()</code>, poi dentro <code>with torch.no_grad():</code> calcola le uscite su <code>Xte</code>, prendi <code>argmax(1)</code> e converti con <code>.numpy()</code>.",
          "Senza PyTorch c'è un piano B che arriva anche lui sopra il 95%: istogrammi di colore (E4.2) e <code>MLPClassifier</code> di scikit-learn."],
   librerie=[('torch', '<code>torch.nn</code>, <code>torch.optim</code>'), ('numpy', 'preparazione dei dati'), ('scikit-learn', 'solo per il piano B senza PyTorch')],
   controlli=['restituisce una previsione per tassello', 'accuratezza ≥ 95% su 1 000 tasselli nuovi']),
 'G5': dict(
   ragionamento="<p>Senza etichette non si può addestrare direttamente un classificatore. Però la struttura del problema dà un'informazione preziosa: in ogni collage 15 tasselli su 16 sono della stessa specie. La prima idea viene da qui: l'intruso è il tassello più diverso dagli altri del suo collage. Funziona in parte, ma «più diverso» può voler dire anche «con uno sfondo strano».</p><p>L'idea migliore usa la stessa informazione per <b>costruirsi le etichette</b>. La media dei 16 tasselli di un collage assomiglia molto alla specie di maggioranza, perché l'intruso pesa solo 1/16 e gli sfondi diversi si compensano. Raggruppando queste medie in 2 gruppi si scopre quali collage hanno la stessa specie in maggioranza. Dando a ogni tassello l'etichetta del suo collage si ottengono etichette giuste 15 volte su 16: abbastanza per addestrare un classificatore vero. In ogni collage, il tassello che il classificatore ritiene meno compatibile con la maggioranza è l'intruso.</p>",
   dati="<ul><li><code>dataset_dir</code>: 3 000 immagini JPG da 224 × 224, ognuna un collage 4 × 4 di tasselli da 56 × 56, e il file <code>index.csv</code> (colonne <code>id</code>, <code>filename</code>). Nella gara vera le immagini erano 30 000 foto reali, con tasselli da 224 × 224.</li>"
        "<li>In ogni collage 15 tasselli sono di una specie e <b>1</b> dell'altra (l'intruso); quale specie sia in maggioranza cambia da collage a collage. Non ci sono etichette.</li>"
        "<li><code>input_path</code>: 1 000 righe, ognuna con il nome di un file del dataset.</li></ul>",
   output="In <code>output_path</code> 1 000 righe, ognuna con la <b>posizione dell'intruso</b> nel collage corrispondente (da 0 a 15, numerata per riga come in E0.3). Punteggio: <code>100 · corrette / 1 000</code>; a caso si prendono circa 6 punti.",
   passi=["Per ogni file: <code>carica_collage</code> (E4.1), poi <code>tasselli(img, 4)</code> (E0.3), poi <code>istogramma_colori</code> (E4.2). Ottieni 16 descrittori per collage.",
          "Prima idea, semplice: in ogni collage l'intruso è il tassello più lontano dalla mediana dei 16 descrittori (distanza con <code>np.linalg.norm</code>). Consegna e guarda il punteggio.",
          "Idea migliore, con le pseudo-etichette: calcola per ogni collage la <b>media</b> dei suoi 16 descrittori e dividi queste medie in 2 gruppi con <code>KMeans(2)</code>. I collage dello stesso gruppo hanno la stessa specie in maggioranza.",
          "Dai a ogni tassello come etichetta il gruppo del suo collage (sbagliata solo per l'intruso) e addestra una <code>LogisticRegression</code>. In ogni collage l'intruso è il tassello a cui il modello dà la probabilità più bassa di appartenere a quel gruppo."],
   librerie=[('pillow', 'lettura delle immagini (tramite E4.1)'), ('numpy', 'tasselli e distanze'), ('scikit-learn', '<code>KMeans</code>, <code>LogisticRegression</code>'), ('pandas', 'per leggere <code>index.csv</code> (facoltativo)')],
   controlli=['il file ha esattamente 1 000 righe', 'ogni riga è un intero da 0 a 15', 'punteggio = percentuale di intrusi trovati']),
 'E6.1': dict(
   ragionamento="<p>Quando un programma esterno vuole un file immagine, bisogna saperlo scrivere. Il formato PNM (P6) è il più semplice che esista: un'intestazione di testo con tipo, dimensioni e valore massimo, poi i valori dei pixel uno dopo l'altro, senza compressione. Per questo si scrive senza librerie.</p><p>Un array NumPy di <code>uint8</code> di forma <code>(altezza, larghezza, 3)</code> è già memorizzato proprio in quell'ordine: riga per riga, pixel per pixel, R G B. Quindi <code>tobytes()</code> produce esattamente i byte richiesti, e il file va aperto in modalità binaria perché sono byte, non testo. L'unica trappola è l'intestazione, che vuole prima la larghezza e poi l'altezza, al contrario di <code>shape</code>.</p>",
   dati="Un'immagine come array NumPy di forma <code>(H, W, 3)</code> e tipo <code>uint8</code>, e il percorso del file in cui salvarla.",
   output="Un file PNM binario (formato P6): tre righe di testo (<code>P6</code>, poi <code>larghezza altezza</code>, poi <code>255</code>, il valore massimo di un canale), seguite dai byte dei pixel." + _pre('P6\n224 224\n255\n<224·224·3 byte: R G B del primo pixel, del secondo, …>'),
   passi=["Apri il file in modalità binaria: <code>open(percorso, 'wb')</code>.",
          "Ricava altezza e larghezza con <code>h, w = img.shape[:2]</code> e scrivi l'intestazione come byte: <code>f'P6\\n{w} {h}\\n255\\n'.encode('ascii')</code>. Attenzione: prima la <b>larghezza</b>, poi l'altezza.",
          "Scrivi i pixel con <code>img.tobytes()</code>: l'ordine di NumPy (riga per riga, R G B) è proprio quello del formato.",
          "Controlla rileggendo il file con <code>np.asarray(Image.open(percorso))</code> e confrontandolo con l'originale."],
   librerie=[('numpy', '<code>tobytes</code>'), ('pillow', 'solo per rileggere e controllare')],
   controlli=["Pillow rilegge esattamente la stessa immagine", "dimensione del file = intestazione + 224·224·3 byte"]),
 'G6': dict(
   ragionamento="<p>Non si conosce la formula del voto e non si può guardare dentro la scatola: l'unica informazione è il voto che restituisce. È un problema di <b>ottimizzazione black-box</b>, e ogni chiamata è preziosa perché il budget è limitato. Il primo passo è sempre una base da battere: tante immagini casuali, tenendo la migliore.</p><p>Le immagini casuali però non imparano nulla dai tentativi precedenti. L'hill climbing sì: parte dalla migliore immagine trovata e prova piccole modifiche, tenendole solo se il voto sale, così ogni chiamata parte da un punto migliore. Il problema è che un'immagine 224 × 224 ha 150 528 valori: una modifica casuale su tutti si perde nel rumore. Ottimizzando una griglia piccola e ingrandendola, ogni modifica cambia zone ampie e coerenti dell'immagine, e il voto sale molto più in fretta; la risoluzione si aumenta solo quando la griglia piccola non migliora più. Il certificato del risultato migliore va salvato subito, perché è quello che si consegna.</p>",
   dati="Una scatola nera <code>bb</code>: <code>bb.run(bottone, immagine)</code> vuole un bottone da 0 a 9 e un'immagine <code>(224, 224, 3)</code> di <code>uint8</code>, e restituisce <code>(punteggio, certificato)</code>: un voto da 0 a 10 e una stringa che lo dimostra. Non sai come calcola il voto: puoi solo provare, quante volte vuoi entro il budget, ed è vietato guardarci dentro.",
   output="In <code>output_path</code> <b>10 righe</b>: alla riga <i>i</i> il certificato del miglior risultato trovato per il bottone <i>i</i>." + _pre('kq3P0xF2…   ← certificato per il bottone 0\nZ81aaL0e…   ← certificato per il bottone 1\n…') + "Punteggio: somma dei 10 voti (massimo 100). La variabile <code>BUDGET</code>, in cima al codice, fissa quante chiamate puoi fare per ogni bottone: la palestra la passa alla tua funzione come <code>budget</code>.",
   passi=["Prima la base da battere: per ogni bottone prova <code>budget</code> immagini casuali e tieni il voto più alto con il suo certificato.",
          "Poi l'hill climbing: parti da un'immagine, modificala un poco e <b>tieni la modifica solo se il voto sale</b>. Se per un po' non migliori, fai modifiche più piccole.",
          "Riduci i numeri da sistemare: invece dei 150 528 valori dell'immagine ottimizza una griglia piccola (per esempio 8 × 8 × 3 = 192 valori) e ingrandiscila a 224 × 224 con <code>Image.resize</code>. Quando non migliori più, passa a una griglia più fine.",
          "Salva sempre il certificato migliore appena lo trovi: è quello che consegni."],
   librerie=[('numpy', 'immagini casuali e modifiche'), ('pillow', '<code>Image.fromarray</code>, <code>resize</code>')],
   controlli=['il file ha esattamente 10 righe', 'il certificato della riga i è stato emesso per il bottone i', 'punteggio = somma dei voti certificati']),
}

for _v in CORSO_VOCI:
    _v.update(DETTAGLI.get(_v['id'], {}))

# ================================================================ sezione Prerequisiti: Python 101 e Colab
import inspect as _inspect

def _f(ns, nome):
    # la funzione dello studente, cercata solo al momento del controllo
    return lambda *a, **k: ns[nome](*a, **k)

def _ver_p1(ns):
    f = _f(ns, 'orario')
    return [("orario(3725) restituisce '1:02:05'", lambda: f(3725) == '1:02:05'),
            ("orario(59) restituisce '0:00:59'", lambda: f(59) == '0:00:59'),
            ("orario(0) restituisce '0:00:00'", lambda: f(0) == '0:00:00'),
            ("le ore possono superare 24: orario(90061) restituisce '25:01:01'", lambda: f(90061) == '25:01:01')]

def _ver_p2(ns):
    f = _f(ns, 'maschera')
    return [("maschera('mario.rossi@scuola.it') restituisce 'm***i@scuola.it'", lambda: f('mario.rossi@scuola.it') == 'm***i@scuola.it'),
            ("maschera('ab@x.it') restituisce 'a***b@x.it'", lambda: f('ab@x.it') == 'a***b@x.it'),
            ("il dominio resta intero: maschera('anna@posta.example.com') restituisce 'a***a@posta.example.com'", lambda: f('anna@posta.example.com') == 'a***a@posta.example.com')]

def _ver_p3(ns):
    f = _f(ns, 'statistiche')
    def senza_scorciatoie():
        usate = set(ns['statistiche'].__code__.co_names) & {'min', 'max', 'sum', 'sorted', 'statistics', 'np', 'mean'}
        if usate:
            raise AssertionError('usa ' + ', '.join(sorted(usate)))
        return True
    return [('statistiche([6, 7.5, 8, 4]) restituisce (4, 8, 6.375)', lambda: f([6, 7.5, 8, 4]) == (4, 8, 6.375)),
            ('funziona con un solo voto: statistiche([7]) restituisce (7, 7, 7)', lambda: f([7]) == (7, 7, 7)),
            ('funziona se il minimo è il primo e il massimo l\'ultimo', lambda: f([3, 5, 9]) == (3, 9, 17 / 3)),
            ('non usa min, max, sum né sorted', senza_scorciatoie)]

def _ver_p4(ns):
    f = _f(ns, 'giudizio')
    casi = {5.5: 'insufficiente', 6: 'sufficiente', 6.75: 'sufficiente', 7: 'buono', 8.5: 'distinto', 9: 'ottimo', 10: 'ottimo'}
    return [('5.5 → insufficiente, 6 → sufficiente, 7 → buono, 8.5 → distinto, 9 e 10 → ottimo', lambda: all(f(v) == g for v, g in casi.items())),
            ('i confini sono giusti: 5.99 → insufficiente, 7.99 → buono, 8.99 → distinto', lambda: (f(5.99), f(7.99), f(8.99)) == ('insufficiente', 'buono', 'distinto')),
            ("fuori da 1–10 restituisce 'non valido' (0, 0.5, 10.5, 11)", lambda: all(f(v) == 'non valido' for v in (0, 0.5, 10.5, 11))),
            ('1 è un voto valido (insufficiente)', lambda: f(1) == 'insufficiente')]

def _ver_p5(ns):
    c, p = _f(ns, 'conta_parole'), _f(ns, 'piu_frequente')
    t = 'Il gatto e il cane e IL topo'
    return [('conta_parole conta ogni parola senza distinguere maiuscole e minuscole',
             lambda: c(t) == {'il': 3, 'gatto': 1, 'e': 2, 'cane': 1, 'topo': 1}),
            ('conta_parole("") restituisce un dizionario vuoto', lambda: c('') == {}),
            ("piu_frequente restituisce 'il'", lambda: p(t) == 'il'),
            ("a parità vince la parola che compare prima: piu_frequente('b a a b') restituisce 'b'", lambda: p('b a a b') == 'b')]

def _ver_p6(ns):
    f = _f(ns, 'anni_per_raddoppiare')
    return [('con il 7% servono 11 anni', lambda: f(7) == 11),
            ('con il 100% basta 1 anno', lambda: f(100) == 1),
            ("con l'1% servono 70 anni", lambda: f(1) == 70),
            ('con tasso 0 o negativo restituisce None (e non resta bloccata)', lambda: f(0) is None and f(-5) is None)]

def _ver_p7(ns):
    f = _f(ns, 'media')
    def default_due():
        par = _inspect.signature(ns['media']).parameters
        return 'decimali' in par and par['decimali'].default == 2
    return [('media(6, 7, 8) restituisce 7', lambda: f(6, 7, 8) == 7),
            ('accetta quanti numeri vuoi: media(1, 2) = 1.5, media(4) = 4', lambda: f(1, 2) == 1.5 and f(4) == 4),
            ('arrotonda a 2 decimali: media(1, 2, 2) restituisce 1.67', lambda: f(1, 2, 2) == 1.67),
            ('media(1, 2, 2, decimali=0) restituisce 2', lambda: f(1, 2, 2, decimali=0) == 2),
            ('media() senza numeri restituisce None', lambda: f() is None),
            ('il parametro decimali vale 2 se non lo passi', default_due)]

def _ver_p8(ns):
    def nuovo(nome, *voti):
        s = ns['Studente'](nome)
        for v in voti:
            s.aggiungi(v)
        return s
    def indipendenti():
        a, b = nuovo('Anna', 6), nuovo('Luca')
        return a.voti == [6] and b.voti == []
    return [('Studente("Anna") ha nome "Anna" e voti []', lambda: (lambda s: s.nome == 'Anna' and s.voti == [])(nuovo('Anna'))),
            ('aggiungi() mette il voto in fondo alla lista', lambda: nuovo('Anna', 6, 7.5, 8).voti == [6, 7.5, 8]),
            ('ogni studente ha la sua lista di voti', indipendenti),
            ('media() restituisce la media dei voti, o None se non ci sono voti', lambda: abs(nuovo('A', 6, 7.5, 8).media() - 43 / 6) < 1e-9 and nuovo('B').media() is None),
            ("str() restituisce 'Anna: 3 voti, media 7.17'", lambda: str(nuovo('Anna', 6, 7.5, 8)) == 'Anna: 3 voti, media 7.17'),
            ("senza voti str() restituisce 'Luca: nessun voto'", lambda: str(nuovo('Luca')) == 'Luca: nessun voto')]

SEZIONE_P = dict(n='P', manuale=['capP2', 'capP1'], titolo='Prerequisiti: Python 101 e Colab', prove='',
  perche="Tutte le prove si risolvono scrivendo Python da soli, senza IA e con la sola documentazione. Prima di NumPy e del machine learning servono le basi del linguaggio: tipi di dato, liste e dizionari, condizioni, cicli, funzioni. Se le conosci già, prova subito il quiz finale: se lo superi, passa alla sezione 0.",
  obiettivi=['usare un notebook: celle, ordine di esecuzione, runtime, file (quiz su Colab)',
             'usare numeri, stringhe, f-string e conversioni tra tipi; estrarre parti di una stringa con indici e fette',
             'scegliere tra <b>lista</b>, <b>tupla</b>, <b>dizionario</b> e <b>set</b>',
             'scrivere condizioni (<code>if</code>/<code>elif</code>/<code>else</code>) e cicli (<code>for</code>, <code>while</code>)',
             'scrivere funzioni con parametri, valori predefiniti, <code>*args</code> e <code>return</code>',
             'definire una classe con costruttore, attributi e metodi'],
  fonti=[('Corso', 'Kaggle Learn – Python', 'https://www.kaggle.com/learn/python', 'Le basi del linguaggio con esercizi interattivi.'),
         ('Doc', 'Il tutorial ufficiale di Python', 'https://docs.python.org/3/tutorial/index.html', 'In inglese; i capitoli 3, 4, 5 e 9 coprono questa sezione.'),
         ('Strumento', 'Python Tutor', 'https://pythontutor.com/', 'Esegue il codice una riga alla volta e disegna variabili e liste: utile per capire i cicli.'),
         ('Doc', 'Benvenuto in Colab', 'https://colab.research.google.com/notebooks/intro.ipynb', 'Il notebook introduttivo di Google.'),
         ('Doc', 'File esterni in Colab', 'https://colab.research.google.com/notebooks/io.ipynb', 'Caricare e scaricare file, collegare Google Drive.')])

VOCI_P = [
 dict(id='QC', manuale=['cP1-lo-stato-lordine-di-esecuzione-conta', 'cP1-il-runtime-cpu-gpu-e-limiti', 'cP1-file-caricare-scaricare-google-drive'], sez='P', tipo='quiz', titolo='Quiz: Colab e notebook', domande=[
      Q("Esegui una cella con <code>x = 5</code>. Poi la modifichi in <code>x = 10</code> ma <b>non</b> la riesegui. Cosa stampa una cella successiva con <code>print(x)</code>?", ['10', '5', 'un errore', 'None'], 1, "Conta il codice che hai eseguito, non quello che vedi: finché non riesegui la cella, x vale ancora 5."),
      Q("Il runtime di Colab si disconnette. Cosa succede ai file che avevi caricato in <code>/content</code>?", ['restano lì per la volta successiva', 'si spostano su Google Drive', 'si perdono', 'si scaricano sul tuo computer'], 2, "La cartella di lavoro è temporanea: quello che vuoi conservare va salvato su Drive (o scaricato)."),
      Q("Quale riga installa una libreria nell'ambiente del notebook?", ['<code>pip install folium</code>', '<code>%pip install folium</code>', '<code>import folium --install</code>', '<code>install(folium)</code>'], 1, "<code>%pip</code> installa nel Python che esegue il notebook. Senza <code>%</code> o <code>!</code> la riga sarebbe codice Python, e darebbe errore di sintassi."),
      Q("Una cella è in un ciclo infinito. Cosa fai?", ['chiudi la scheda del browser', 'aspetti che finisca la memoria', 'premi il pulsante di stop della cella o Runtime → Interrompi esecuzione', 'riesegui la cella'], 2, "Interrompere ferma solo la cella; le variabili create fino a quel momento restano in memoria."),
      Q("Quando conviene scegliere un runtime con GPU?", ['sempre: è più veloce in tutto', 'per addestrare reti neurali con PyTorch', 'per leggere file CSV grandi', 'per usare pandas'], 1, "La GPU accelera i calcoli uguali ripetuti in parallelo, come quelli delle reti neurali. Per NumPy, pandas e scikit-learn non serve."),
      Q("Perché, prima di consegnare, si usa <b>Riavvia sessione ed esegui tutto</b>?", ['per liberare la GPU', 'per controllare che il notebook funzioni dall\'inizio, senza variabili rimaste in memoria da celle modificate o cancellate', 'per salvare il notebook su Drive', 'perché Colab lo richiede'], 1, "Se tutto funziona dopo il riavvio, il risultato non dipende dall'ordine in cui hai eseguito le celle.")]),
 dict(id='EP.1', manuale=['cP2-operatori-aritmetici', 'cP2-f-string-inserire-valori-nel-testo'], sez='P', tipo='esercizio', titolo='Operatori e f-string', verifica=_ver_p1,
      testo="Scrivi la funzione <code>orario(secondi)</code>, che trasforma un numero di secondi nel formato <code>ore:minuti:secondi</code>, con minuti e secondi sempre a due cifre.",
      starter=_nie('orario', 'secondi')),
 dict(id='EP.2', manuale=['cP2-indici-e-fette-slicing', 'c1-stringhe'], sez='P', tipo='esercizio', titolo='Indici e fette', verifica=_ver_p2,
      testo="Scrivi la funzione <code>maschera(email)</code>, che nasconde un indirizzo email lasciando visibili solo la prima e l'ultima lettera del nome utente e tutto il dominio: <code>mario.rossi@scuola.it</code> diventa <code>m***i@scuola.it</code>.",
      starter=_nie('maschera', 'email')),
 dict(id='EP.3', manuale=['cP2-for-ripetere-per-ogni-elemento', 'cP2-restituire-piu-valori'], sez='P', tipo='esercizio', titolo='Liste e ciclo for', verifica=_ver_p3,
      testo="Scrivi la funzione <code>statistiche(voti)</code>, che restituisce il voto minimo, il massimo e la media di una lista di voti, <b>con un solo ciclo for</b> e senza usare <code>min</code>, <code>max</code> e <code>sum</code>.",
      starter=_nie('statistiche', 'voti', '    # TODO: un solo ciclo for, senza min, max e sum\n    raise NotImplementedError')),
 dict(id='EP.4', manuale=['cP2-condizioni-if-elif-else', 'cP2-booleani-e-confronti'], sez='P', tipo='esercizio', titolo='Condizioni: if, elif, else', verifica=_ver_p4,
      testo="Scrivi la funzione <code>giudizio(voto)</code>, che trasforma un voto da 1 a 10 in un giudizio a parole.",
      starter=_nie('giudizio', 'voto')),
 dict(id='EP.5', manuale=['cP2-dizionari', 'c1-collections-counter-e-defaultdict'], sez='P', tipo='esercizio', titolo='Dizionari: contare le parole', verifica=_ver_p5,
      testo="Scrivi due funzioni: <code>conta_parole(testo)</code>, che conta quante volte compare ogni parola, e <code>piu_frequente(testo)</code>, che restituisce la parola più frequente.",
      starter=_nie('conta_parole', 'testo') + '\n\n' + _nie('piu_frequente', 'testo')),
 dict(id='EP.6', manuale=['cP2-while-ripetere-finche-una-condizione-e-vera'], sez='P', tipo='esercizio', titolo='Ciclo while', verifica=_ver_p6,
      testo="Un capitale cresce ogni anno di una percentuale fissa (interesse composto). Scrivi la funzione <code>anni_per_raddoppiare(tasso)</code>, che restituisce dopo quanti anni il capitale è almeno raddoppiato.",
      starter=_nie('anni_per_raddoppiare', 'tasso')),
 dict(id='EP.7', manuale=['cP2-un-numero-variabile-di-argomenti-args', 'cP2-parametri-con-valore-predefinito-e-per-nome', 'cP2-def-e-return'], sez='P', tipo='esercizio', titolo='Funzioni: *args e valori predefiniti', verifica=_ver_p7,
      testo="Scrivi la funzione <code>media(*numeri, decimali=2)</code>, che accetta quanti numeri vuoi e restituisce la loro media arrotondata.",
      starter="def media(*numeri, decimali=2):\n    # TODO\n    raise NotImplementedError\n"),
 dict(id='EP.8', manuale=['cP2-classi-e-oggetti'], sez='P', tipo='esercizio', titolo='Classi: lo studente', verifica=_ver_p8,
      testo="Scrivi la classe <code>Studente</code>: ha un nome e una lista di voti, permette di aggiungere un voto, calcola la media e si descrive da sola quando la stampi.",
      starter="class Studente:\n    def __init__(self, nome):\n        # TODO: salva il nome e crea la lista dei voti\n        pass\n\n    def aggiungi(self, voto):\n        # TODO\n        pass\n\n    def media(self):\n        # TODO\n        pass\n\n    def __str__(self):\n        # TODO\n        return ''\n\n\nanna = Studente('Anna')\nanna.aggiungi(6)\nanna.aggiungi(7.5)\nprint(anna)\n"),
 dict(id='QP', manuale=['capP2'], sez='P', tipo='quiz', titolo='Quiz: Python 101', domande=[
      Q("Cosa vale <code>'WPython'[1:3]</code>?", ["'WP'", "'Py'", "'Pyt'", "'Pyth'"], 1, "Gli indici partono da 0 e la fine è esclusa: caratteri 1 e 2, cioè P e y."),
      Q("Cosa valgono <code>17 // 5</code> e <code>17 % 5</code>?", ['3.4 e 2', '3 e 2', '3 e 0.4', '2 e 3'], 1, "<code>//</code> è la divisione intera (17 = 5·3 + 2), <code>%</code> il resto."),
      Q("Di che tipo è <code>10 / 2</code>?", ['int', 'float', 'str', 'dipende dal computer'], 1, "La divisione <code>/</code> restituisce sempre un float: 5.0. Per un intero serve <code>//</code>."),
      Q("Quale struttura <b>non</b> si può modificare dopo averla creata?", ['lista', 'dizionario', 'tupla', 'set'], 2, "Le tuple sono immutabili. I set non hanno indici, ma elementi se ne possono aggiungere e togliere."),
      Q("Cosa crea <code>x = {}</code>?", ['un set vuoto', 'un dizionario vuoto', 'una lista vuota', 'un errore'], 1, "Le graffe vuote creano un dizionario; il set vuoto si crea con <code>set()</code>."),
      Q("Cosa produce <code>list(range(2, 10, 3))</code>?", ['[2, 5, 8]', '[2, 5, 8, 11]', '[3, 6, 9]', '[2, 3, 4, …, 10]'], 0, "Da 2 incluso a 10 escluso, a passi di 3."),
      Q("Cosa succede con <code>'5' + 3</code>?", ["'53'", '8', 'TypeError', "'8'"], 2, "Python non unisce testo e numeri da solo: scrivi <code>'5' + str(3)</code> oppure <code>int('5') + 3</code>."),
      Q("Una funzione non contiene <code>return</code>. Cosa restituisce quando la chiami?", ["l'ultimo valore calcolato", '0', 'None', 'un errore'], 2, "Senza <code>return</code> il risultato è <code>None</code>: quello che la funzione stampa con print non viene restituito."),
      Q("In una catena <code>if … elif … else</code>, quando viene controllata la condizione di un <code>elif</code>?", ['sempre', 'solo se tutte le condizioni precedenti sono false', 'solo se la condizione dell\'if è vera', 'dopo l\'else'], 1, "Al primo ramo vero Python esegue quel blocco e salta tutti gli altri.")]),
]

DETTAGLI_P = {
 'EP.1': dict(
   ragionamento="<p>Un'ora sono 3600 secondi e un minuto 60. Le ore sono quante volte 3600 sta nei secondi: è la <b>divisione intera</b> <code>//</code>. Quello che avanza è il <b>resto</b> <code>%</code>, e dal resto si ricavano allo stesso modo i minuti (<code>// 60</code>) e i secondi (<code>% 60</code>).</p><p>Per il formato serve una f-string: <code>{minuti:02d}</code> scrive un intero su 2 cifre, aggiungendo uno zero davanti se serve.</p>",
   dati="Un numero intero di secondi, da 0 in su.",
   output="Una <b>stringa</b> nel formato <code>ore:mm:ss</code>. Le ore non hanno zeri davanti e possono superare 24." + _pre("orario(3725)   → '1:02:05'\norario(59)     → '0:00:59'\norario(90061)  → '25:01:01'"),
   passi=["Calcola le ore con <code>secondi // 3600</code>.",
          "Calcola i secondi avanzati con <code>secondi % 3600</code>; da questi ricava i minuti (<code>// 60</code>) e i secondi (<code>% 60</code>).",
          "Componi il risultato con una f-string: <code>f'{ore}:{minuti:02d}:{sec:02d}'</code>.",
          "Prova con <code>print(orario(3725))</code> e premi <b>Esegui</b>, poi <b>Verifica</b>."],
   librerie=[],
   controlli=["orario(3725) restituisce '1:02:05'", "orario(59) restituisce '0:00:59'", "orario(0) restituisce '0:00:00'", "le ore possono superare 24: orario(90061) restituisce '25:01:01'"]),
 'EP.2': dict(
   ragionamento="<p>Il nome utente è la parte prima della <code>@</code>. Se trovi la posizione <code>i</code> della chiocciola, tutto il resto si ottiene con indici e fette: la prima lettera è <code>email[0]</code>, l'ultima lettera del nome è quella subito prima della chiocciola, <code>email[i - 1]</code>, e il dominio con la chiocciola è la fetta <code>email[i:]</code>, dalla chiocciola fino alla fine.</p><p><code>email.index('@')</code> restituisce proprio la posizione del carattere cercato.</p>",
   dati="Un indirizzo email come stringa, con una sola <code>@</code> e almeno 2 caratteri prima della <code>@</code>.",
   output="Una stringa: prima lettera, poi <code>***</code>, poi ultima lettera del nome utente, poi <code>@</code> e il dominio intero." + _pre("maschera('mario.rossi@scuola.it')  → 'm***i@scuola.it'\nmaschera('ab@x.it')                → 'a***b@x.it'"),
   passi=["Trova la posizione della chiocciola: <code>i = email.index('@')</code>.",
          "Prendi la prima lettera con <code>email[0]</code> e l'ultima del nome con <code>email[i - 1]</code>.",
          "Prendi il dominio, chiocciola compresa, con <code>email[i:]</code>.",
          "Unisci i pezzi con <code>+</code> e restituisci il risultato. In alternativa: <code>utente, dominio = email.split('@')</code> e poi <code>utente[0]</code>, <code>utente[-1]</code>."],
   librerie=[],
   controlli=["maschera('mario.rossi@scuola.it') restituisce 'm***i@scuola.it'", "maschera('ab@x.it') restituisce 'a***b@x.it'", "il dominio resta intero: maschera('anna@posta.example.com') restituisce 'a***a@posta.example.com'"]),
 'EP.3': dict(
   ragionamento="<p>Per trovare il minimo guardando i voti uno alla volta basta ricordare <b>il più piccolo visto finora</b>: si parte dal primo voto e, se ne arriva uno più piccolo, lo si sostituisce. Il massimo funziona allo stesso modo, e la media è il totale diviso il numero di voti. Tutte e tre le cose si aggiornano nello <b>stesso ciclo</b>.</p><p>Si parte da <code>voti[0]</code> e non da 0 o da 10 perché così il risultato è giusto con qualunque scala di voti. Per restituire tre valori basta <code>return minimo, massimo, media</code>: diventano una tupla.</p>",
   dati="Una lista di numeri (int o float) con almeno un elemento.",
   output="Una <b>tupla</b> di tre valori: <code>(minimo, massimo, media)</code>." + _pre("statistiche([6, 7.5, 8, 4])  → (4, 8, 6.375)\nstatistiche([7])             → (7, 7, 7.0)"),
   passi=["Prepara tre variabili: <code>minimo = massimo = voti[0]</code> e <code>totale = 0</code>.",
          "Scrivi un ciclo <code>for v in voti:</code>; dentro, aggiorna <code>minimo</code> se <code>v &lt; minimo</code>, <code>massimo</code> se <code>v &gt; massimo</code>, e somma <code>v</code> a <code>totale</code>.",
          "Dopo il ciclo calcola la media: <code>totale / len(voti)</code>.",
          "Restituisci <code>minimo, massimo, media</code>."],
   librerie=[],
   controlli=['statistiche([6, 7.5, 8, 4]) restituisce (4, 8, 6.375)', 'funziona con un solo voto: statistiche([7]) restituisce (7, 7, 7)', "funziona se il minimo è il primo e il massimo l'ultimo", 'non usa min, max, sum né sorted']),
 'EP.4': dict(
   ragionamento="<p>Le fasce di voto sono una dopo l'altra, quindi basta una catena <code>if</code>/<code>elif</code>: Python controlla le condizioni in ordine e si ferma alla prima vera. Per questo ogni condizione può limitarsi al confine superiore: se si arriva a <code>elif voto &lt; 7</code>, il voto è già sicuramente almeno 6.</p><p>Il caso del voto non valido va controllato <b>per primo</b>: altrimenti un voto come 0 finirebbe nel ramo «insufficiente».</p>",
   dati="Un voto (int o float).",
   output="Una stringa secondo questa tabella:" + _pre("voto < 1 oppure voto > 10   → 'non valido'\n1 ≤ voto < 6                → 'insufficiente'\n6 ≤ voto < 7                → 'sufficiente'\n7 ≤ voto < 8                → 'buono'\n8 ≤ voto < 9                → 'distinto'\n9 ≤ voto ≤ 10               → 'ottimo'"),
   passi=["Primo controllo: <code>if voto &lt; 1 or voto &gt; 10:</code> restituisci <code>'non valido'</code>.",
          "Poi <code>elif voto &lt; 6:</code>, <code>elif voto &lt; 7:</code>, <code>elif voto &lt; 8:</code>, <code>elif voto &lt; 9:</code>, ognuno con il suo <code>return</code>.",
          "Infine <code>else:</code> restituisci <code>'ottimo'</code>.",
          "Prova i confini: 6, 5.99, 9, 10, 10.5."],
   librerie=[],
   controlli=['5.5 → insufficiente, 6 → sufficiente, 7 → buono, 8.5 → distinto, 9 e 10 → ottimo', 'i confini sono giusti: 5.99 → insufficiente, 7.99 → buono, 8.99 → distinto', 'fuori da 1–10 restituisce "non valido" (0, 0.5, 10.5, 11)', '1 è un voto valido (insufficiente)']),
 'EP.5': dict(
   ragionamento="<p>Serve associare a ogni parola un numero: è esattamente quello che fa un <b>dizionario</b>, con la parola come chiave e il conteggio come valore. Per ogni parola del testo si aumenta di 1 il suo conteggio; <code>d.get(parola, 0)</code> evita il <code>KeyError</code> la prima volta che la parola compare.</p><p>Per la più frequente si scorrono le coppie del dizionario tenendo la migliore vista finora, come per il massimo dell'esercizio precedente. Il dizionario ricorda l'ordine di inserimento, e cambiando la migliore solo con un conteggio <b>strettamente</b> maggiore, a parità resta la parola apparsa prima. In gara si usa <code>collections.Counter</code>, che fa lo stesso lavoro (capitolo 1).</p>",
   dati="Una stringa di parole separate da spazi, senza punteggiatura, con maiuscole e minuscole mescolate.",
   output="<code>conta_parole</code> restituisce un <b>dizionario</b> parola → numero di volte, con le parole in minuscolo. <code>piu_frequente</code> restituisce una stringa: la parola più frequente; a parità, quella che compare prima nel testo." + _pre("conta_parole('Il gatto e il cane e IL topo')\n  → {'il': 3, 'gatto': 1, 'e': 2, 'cane': 1, 'topo': 1}\npiu_frequente('Il gatto e il cane e IL topo')  → 'il'"),
   passi=["In <code>conta_parole</code> crea un dizionario vuoto e scorri <code>testo.lower().split()</code>: <code>lower()</code> rende tutto minuscolo, <code>split()</code> divide sugli spazi.",
          "Per ogni parola: <code>conteggi[parola] = conteggi.get(parola, 0) + 1</code>.",
          "In <code>piu_frequente</code> chiama <code>conta_parole(testo)</code>, poi scorri <code>conteggi.items()</code> tenendo la parola con il conteggio più alto; cambiala solo se trovi un conteggio <b>maggiore</b> (non uguale)."],
   librerie=[],
   controlli=['conta_parole conta ogni parola senza distinguere maiuscole e minuscole', 'conta_parole("") restituisce un dizionario vuoto', "piu_frequente restituisce 'il'", "a parità vince la parola che compare prima: piu_frequente('b a a b') restituisce 'b'"]),
 'EP.6': dict(
   ragionamento="<p>Non si sa in anticipo quanti anni serviranno, quindi un <code>for</code> con un numero fisso di ripetizioni non va bene: serve un <b><code>while</code></b>, che ripete finché il capitale è ancora sotto il doppio. A ogni giro il capitale cresce del tasso (moltiplicato per <code>1 + tasso / 100</code>) e il contatore degli anni aumenta di 1.</p><p>Il capitale iniziale non conta (raddoppiare 100 € o 1 € richiede lo stesso tempo), quindi si può partire da 1. Con tasso 0 o negativo il capitale non raddoppia mai e il ciclo non finirebbe: va controllato <b>prima</b> del ciclo.</p>",
   dati="Il tasso di interesse annuo in percentuale, per esempio <code>7</code> per il 7%.",
   output="Un intero: il numero di anni dopo i quali il capitale è <b>almeno</b> il doppio di quello iniziale. Se il tasso è 0 o negativo, <code>None</code>." + _pre("anni_per_raddoppiare(7)    → 11      (1,07¹⁰ ≈ 1,97;  1,07¹¹ ≈ 2,10)\nanni_per_raddoppiare(100)  → 1\nanni_per_raddoppiare(0)    → None"),
   passi=["Se <code>tasso &lt;= 0</code> restituisci subito <code>None</code>.",
          "Prepara <code>capitale = 1</code> e <code>anni = 0</code>.",
          "<code>while capitale &lt; 2:</code> moltiplica il capitale per <code>1 + tasso / 100</code> e aumenta <code>anni</code> di 1.",
          "Dopo il ciclo restituisci <code>anni</code>. Se il ciclo non finisce, fermalo con <b>⏹️ Ferma</b> e controlla che il capitale cambi davvero a ogni giro."],
   librerie=[],
   controlli=['con il 7% servono 11 anni', 'con il 100% basta 1 anno', "con l'1% servono 70 anni", 'con tasso 0 o negativo restituisce None (e non resta bloccata)']),
 'EP.7': dict(
   ragionamento="<p>Con <code>*numeri</code> la funzione accetta un numero qualsiasi di argomenti, che arrivano come una <b>tupla</b>: si scorrono con un <code>for</code> e se ne conta la lunghezza con <code>len</code>, come una lista. <code>decimali=2</code> è un parametro con <b>valore predefinito</b>: si usa 2 se chi chiama non lo indica. Poiché sta dopo <code>*numeri</code>, si può passare solo per nome (<code>decimali=0</code>): altrimenti verrebbe preso come uno dei numeri.</p><p>Se non arriva nessun numero, la media non esiste (e dividere per 0 darebbe errore): il caso va gestito prima, restituendo <code>None</code>.</p>",
   dati="Zero o più numeri passati come argomenti separati, più il parametro facoltativo <code>decimali</code>.",
   output="La media arrotondata con <code>round(valore, decimali)</code>, oppure <code>None</code> se non ci sono numeri." + _pre("media(6, 7, 8)              → 7.0\nmedia(1, 2, 2)              → 1.67\nmedia(1, 2, 2, decimali=0)  → 2.0\nmedia()                     → None"),
   passi=["Se <code>len(numeri) == 0</code> restituisci <code>None</code>.",
          "Somma i numeri con un ciclo <code>for</code> (oppure con <code>sum(numeri)</code>).",
          "Restituisci <code>round(totale / len(numeri), decimali)</code>.",
          "Prova a chiamarla con 1, 3 e 5 numeri e con <code>decimali=0</code>."],
   librerie=[],
   controlli=['media(6, 7, 8) restituisce 7', 'accetta quanti numeri vuoi: media(1, 2) = 1.5, media(4) = 4', 'arrotonda a 2 decimali: media(1, 2, 2) restituisce 1.67', 'media(1, 2, 2, decimali=0) restituisce 2', 'media() senza numeri restituisce None', 'il parametro decimali vale 2 se non lo passi']),
 'EP.8': dict(
   ragionamento="<p>Ogni studente deve avere i <b>suoi</b> dati: per questo nome e voti si salvano in <code>__init__</code> come attributi dell'oggetto (<code>self.nome</code>, <code>self.voti</code>). Se la lista dei voti fosse scritta nel corpo della classe, fuori da <code>__init__</code>, sarebbe un attributo di classe <b>condiviso</b> da tutti gli studenti: un voto aggiunto ad Anna comparirebbe anche a Luca.</p><p>I metodi ricevono l'oggetto come primo parametro, <code>self</code>, e da lì leggono e modificano i suoi attributi. <code>__str__</code> è il metodo che Python chiama da solo quando fai <code>print(studente)</code> o <code>str(studente)</code>: deve <b>restituire</b> una stringa, non stamparla.</p>",
   dati="Il nome dello studente (stringa) e, uno alla volta, i suoi voti (numeri).",
   output="La classe <code>Studente</code> con:" + _pre("Studente(nome)   crea lo studente: s.nome = nome, s.voti = []\ns.aggiungi(voto) aggiunge il voto in fondo a s.voti\ns.media()        la media dei voti, oppure None se non ce ne sono\nstr(s)           'Anna: 3 voti, media 7.17'   (2 decimali)\n                 'Luca: nessun voto'          (se la lista è vuota)"),
   passi=["In <code>__init__</code> scrivi <code>self.nome = nome</code> e <code>self.voti = []</code>.",
          "In <code>aggiungi</code> usa <code>self.voti.append(voto)</code>.",
          "In <code>media</code>: se la lista è vuota restituisci <code>None</code>, altrimenti la somma divisa per la lunghezza.",
          "In <code>__str__</code> restituisci una f-string, per esempio <code>f'{self.nome}: {len(self.voti)} voti, media {self.media():.2f}'</code>, con un <code>if</code> per il caso senza voti."],
   librerie=[],
   controlli=['Studente("Anna") ha nome "Anna" e voti []', 'aggiungi() mette il voto in fondo alla lista', 'ogni studente ha la sua lista di voti', 'media() restituisce la media dei voti, o None se non ci sono voti', "str() restituisce 'Anna: 3 voti, media 7.17'", "senza voti str() restituisce 'Luca: nessun voto'"]),
}

for _v in VOCI_P:
    _v.update(DETTAGLI_P.get(_v['id'], {}))
SEZIONI_CORSO.insert(0, SEZIONE_P)
CORSO_VOCI[1:1] = VOCI_P            # subito dopo il laboratorio
VOCI.update({_v['id']: _v for _v in VOCI_P})

# ================================================================ percorso internazionale (IOAI): sezioni 8–13
try:
    import torch                      # serve alle sezioni 9–11 (reti neurali); senza PyTorch quelle verifiche falliscono con un messaggio chiaro
except ImportError:
    torch = None

def _usa(ns, nome, vietati):
    # i nomi "vietati" usati dalla funzione dello studente, anche come attributi (np.linalg.lstsq → 'lstsq')
    nomi = set()
    def raccogli(co):
        nomi.update(co.co_names)
        for c in co.co_consts:
            if hasattr(c, 'co_names'):
                raccogli(c)
    co = getattr(ns[nome], '__code__', None)
    if co is not None:
        raccogli(co)
    return sorted(nomi & set(vietati))

def _senza(ns, nome, vietati):
    def controllo():
        u = _usa(ns, nome, vietati)
        if u:
            raise AssertionError('usa ' + ', '.join(u))
        return True
    return controllo

def _una_volta(f):
    cache = {}
    def g():
        if 'v' not in cache:
            cache['v'] = f()
        return cache['v']
    return g

# ---------------------------------------------------------------- dati
def _dati_lasso(seed):
    r = np.random.default_rng(seed); n, p = 150, 100
    X = r.normal(size=(n + 500, p)); w = np.zeros(p); w[:8] = r.normal(0, 2, 8)
    y = X @ w + r.normal(0, 2, n + 500)
    return X[:n], y[:n], X[n:], y[n:]

def _dati_mlp():
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=4000, n_features=20, n_informative=10, n_redundant=0, n_clusters_per_class=3,
                               flip_y=0.03, class_sep=1.0, random_state=7)
    X = X.astype(np.float32)
    return X[:2400], y[:2400], X[2400:3000], y[2400:3000], X[3000:], y[3000:]

def _dati_seq(n, seed, L=10, V=10):
    r = np.random.default_rng(seed); X = r.integers(1, V, (n, L))
    return X, (X[:, 1:] == X[:, :1]).any(axis=1).astype(int)

class Griglia:
    """Griglia n×n: si parte in alto a sinistra (stato 0), l'obiettivo è in basso a destra.
    Azioni: 0 su, 1 giù, 2 sinistra, 3 destra. Ogni passo vale -1, una trappola -10."""
    def __init__(self, n=5, trappole=(6, 8, 12, 16)):
        self.n, self.n_stati, self.n_azioni = n, n * n, 4
        self.obiettivo, self.trappole = n * n - 1, set(trappole)
    def reset(self):
        self.s = 0
        return self.s
    def transizione(self, s, a):
        r, c = divmod(s, self.n)
        r, c = [(max(r - 1, 0), c), (min(r + 1, self.n - 1), c), (r, max(c - 1, 0)), (r, min(c + 1, self.n - 1))][a]
        s2 = r * self.n + c
        return s2, (-10 if s2 in self.trappole else -1), s2 == self.obiettivo
    def step(self, a):
        self.s, r, fine = self.transizione(self.s, a)
        return self.s, r, fine

def _prep_e82(ns):
    ns['X_tr'], ns['y_tr'], _, _ = _dati_lasso(0)

def _prep_e93(ns):
    d = _dati_mlp()
    ns['X_tr'], ns['y_tr'], ns['X_va'], ns['y_va'] = d[:4]

def _prep_e103(ns):
    ns['X_tr'], ns['y_tr'] = _dati_seq(8000, 0)

def _prep_e112(ns):
    from sklearn.datasets import load_digits
    ns['X_cifre'] = (load_digits().data[:1400] / 16).astype(np.float32)

def _prep_rl(ns):
    ns['Griglia'] = Griglia
    ns['env'] = Griglia()

# ---------------------------------------------------------------- verifiche
def _ver_e81(ns):
    from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
    f = _f(ns, 'metriche')
    r = np.random.default_rng(3); yv = r.integers(0, 2, 300); yp = np.where(r.random(300) < 0.75, yv, 1 - yv)
    def giusti(yv, yp):
        m = f(yv, yp); tn, fp, fn, tp = confusion_matrix(yv, yp, labels=[0, 1]).ravel()
        return ((m['tp'], m['fp'], m['fn'], m['tn']) == (tp, fp, fn, tn)
                and abs(m['precision'] - precision_score(yv, yp, zero_division=0)) < 1e-9
                and abs(m['recall'] - recall_score(yv, yp, zero_division=0)) < 1e-9
                and abs(m['f1'] - f1_score(yv, yp, zero_division=0)) < 1e-9)
    return [('tp, fp, fn, tn giusti', lambda: (lambda m: (m['tp'], m['fp'], m['fn'], m['tn']) == (3, 2, 1, 4))(f(np.array([1,1,1,1,0,0,0,0,0,0]), np.array([1,1,1,0,1,1,0,0,0,0])))),
            ('precision, recall e F1 uguali a scikit-learn su 300 casi', lambda: giusti(yv, yp)),
            ('nessun positivo previsto: precision e F1 valgono 0 (senza errori)', lambda: giusti(np.array([1, 0, 1]), np.array([0, 0, 0]))),
            ('non usa le funzioni di sklearn.metrics', _senza(ns, 'metriche', ['precision_score', 'recall_score', 'f1_score', 'confusion_matrix', 'classification_report']))]

def _ver_e82(ns):
    from sklearn.metrics import r2_score
    _, _, Xte, yte = _dati_lasso(0)
    m = _una_volta(lambda: ns['addestra_regressione'](ns['X_tr'], ns['y_tr']))
    def r2():
        v = r2_score(yte, m().predict(Xte)); print(f'R² sui dati nascosti: {v:.3f}  (regressione lineare senza regolarizzazione: circa 0.43)'); return v
    r2c = _una_volta(r2)
    return [('restituisce un modello con predict()', lambda: hasattr(m(), 'predict')),
            ('R² sui dati nascosti ≥ 0,75', lambda: r2c() >= 0.75)]

def _ver_e83(ns):
    f = _f(ns, 'prepara_serie')
    s = np.array([np.nan, 2.0, np.nan, 4.0, 5.0, np.nan, 7.0])
    def ok():
        X, y = f(s, 3)
        return np.allclose(X, [[2, 2, 2], [2, 2, 4], [2, 4, 5], [4, 5, 5]]) and np.allclose(y, [4, 5, 5, 7])
    def lunga():
        serie = np.sin(np.arange(100.0)); X, y = f(serie, 10)
        return X.shape == (90, 10) and y.shape == (90,) and np.allclose(X[5], serie[5:15]) and y[5] == serie[15]
    return [('valori mancanti riempiti con l\'ultimo valore noto (all\'inizio: il primo valore noto)', lambda: not np.isnan(f(s, 3)[0]).any()),
            ('finestre ed etichette giuste sull\'esempio', ok),
            ('forme (n − k, k) e (n − k,) su una serie di 100 valori', lunga),
            ('non modifica la serie originale', lambda: (f(s, 3), np.isnan(s[0]))[1])]

def _ver_e84(ns):
    from sklearn.metrics import f1_score
    f = _f(ns, 'soglia_migliore')
    r = np.random.default_rng(5); yv = r.integers(0, 2, 400); p = np.clip(0.35 * yv + r.random(400) * 0.65, 0, 1).round(3)
    migliore = max(f1_score(yv, (p >= t).astype(int)) for t in np.unique(p))
    res = _una_volta(lambda: f(yv, p))
    return [('restituisce (soglia, F1)', lambda: len(res()) == 2),
            ('la F1 restituita è quella della soglia restituita', lambda: abs(res()[1] - f1_score(yv, (p >= res()[0]).astype(int))) < 1e-9),
            ('è la F1 più alta possibile', lambda: abs(res()[1] - migliore) < 1e-9)]

def _ver_e91(ns):
    r = np.random.default_rng(2); X = r.random((300, 3)); y = X @ np.array([2.0, -3.0, 1.5]) + 0.7 + r.normal(0, 0.05, 300)
    vero, *_ = np.linalg.lstsq(np.hstack([X, np.ones((300, 1))]), y, rcond=None)
    res = _una_volta(lambda: ns['discesa_gradiente'](X, y))
    return [('restituisce (w, b) con w di 3 valori', lambda: len(res()) == 2 and np.shape(res()[0]) == (3,)),
            ('pesi entro 0,05 dalla soluzione esatta', lambda: np.allclose(np.append(res()[0], res()[1]), vero, atol=0.05)),
            ('non usa soluzioni già pronte (lstsq, inv, solve, LinearRegression)', _senza(ns, 'discesa_gradiente', ['lstsq', 'inv', 'pinv', 'solve', 'LinearRegression', 'Ridge']))]

def _ver_e92(ns):
    from sklearn.datasets import make_moons
    Xtr, ytr = make_moons(n_samples=500, noise=0.15, random_state=0); Xte, yte = make_moons(n_samples=500, noise=0.15, random_state=1)
    res = _una_volta(lambda: ns['addestra_mlp'](Xtr, ytr))
    def acc():
        W1, b1, W2, b2 = res(); h = np.maximum(Xte @ W1 + b1, 0); p = 1 / (1 + np.exp(-(h @ W2 + b2)))
        a = float(np.mean((np.ravel(p) > 0.5) == yte)); print(f'accuratezza sui dati nuovi: {100 * a:.1f}%'); return a
    a = _una_volta(acc)
    return [('restituisce W1, b1, W2, b2 con forme (2, h), (h,), (h, 1), (1,)', lambda: (lambda W1, b1, W2, b2: W1.shape[0] == 2 and b1.shape == (W1.shape[1],) and W2.shape == (W1.shape[1], 1) and np.shape(b2) == (1,))(*res())),
            ('accuratezza ≥ 95% su punti nuovi', lambda: a() >= 0.95),
            ('solo NumPy: niente PyTorch né scikit-learn', _senza(ns, 'addestra_mlp', ['torch', 'nn', 'MLPClassifier', 'sklearn', 'optim']))]

def _ver_e93(ns):
    d = _dati_mlp(); Xte, yte = d[4], d[5]
    m = _una_volta(lambda: ns['addestra_rete'](ns['X_tr'], ns['y_tr'], ns['X_va'], ns['y_va']))
    def acc():
        rete = m(); rete.eval()
        with torch.no_grad():
            a = float((rete(torch.tensor(Xte)).argmax(1).numpy() == yte).mean())
        print(f'accuratezza sui dati nascosti: {100 * a:.1f}%  (regressione logistica: circa 77%)'); return a
    a = _una_volta(acc)
    return [('restituisce una rete PyTorch (nn.Module)', lambda: isinstance(m(), torch.nn.Module)),
            ('accuratezza ≥ 88% sui dati nascosti', lambda: a() >= 0.88)]

def _ver_e101(ns):
    cv, cod = _f(ns, 'costruisci_vocab'), _f(ns, 'codifica')
    testi = ['Il gatto dorme', 'il cane corre', 'il gatto corre veloce', 'un gatto']
    return [("'<pad>' vale 0 e '<unk>' vale 1", lambda: (lambda v: v['<pad>'] == 0 and v['<unk>'] == 1)(cv(testi))),
            ('parole in minuscolo, dalla più frequente; a parità in ordine alfabetico', lambda: list(cv(testi))[2:] == ['gatto', 'il', 'corre', 'cane', 'dorme', 'un', 'veloce']),
            ('min_freq=2 tiene solo le parole che compaiono almeno 2 volte', lambda: list(cv(testi, min_freq=2)) == ['<pad>', '<unk>', 'gatto', 'il', 'corre']),
            ('codifica tronca, riempie con 0 e usa 1 per le parole sconosciute', lambda: (lambda v: cod('Il gatto vola', v, 5) == [3, 2, 1, 0, 0] and cod('il il il il il il', v, 4) == [3, 3, 3, 3])(cv(testi)))]

def _ver_e102(ns):
    f = _f(ns, 'attenzione')
    r = np.random.default_rng(1); Q, K, V = r.normal(size=(5, 8)), r.normal(size=(6, 8)), r.normal(size=(6, 4))
    def ref(Q, K, V, M=None):
        s = Q @ K.T / np.sqrt(Q.shape[-1])
        if M is not None:
            s = np.where(M, s, -np.inf)
        w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True); return w @ V, w
    M = np.tril(np.ones((5, 6), bool))
    return [('forme: uscita (5, 4) e pesi (5, 6)', lambda: (lambda o, w: o.shape == (5, 4) and w.shape == (5, 6))(*f(Q, K, V))),
            ('ogni riga dei pesi somma a 1', lambda: np.allclose(f(Q, K, V)[1].sum(1), 1)),
            ('risultato uguale al riferimento', lambda: all(np.allclose(a, b) for a, b in zip(f(Q, K, V), ref(Q, K, V)))),
            ('con la maschera le posizioni vietate hanno peso 0', lambda: all(np.allclose(a, b, atol=1e-6) for a, b in zip(f(Q, K, V, M), ref(Q, K, V, M)))),
            ('stabile con valori grandi (niente nan)', lambda: not np.isnan(f(Q * 100, K * 100, V)[0]).any())]

def _ver_e103(ns):
    Xte, yte = _dati_seq(2000, 1)
    m = _una_volta(lambda: ns['addestra_transformer'](ns['X_tr'], ns['y_tr']))
    def acc():
        rete = m(); rete.eval()
        with torch.no_grad():
            a = float((rete(torch.tensor(Xte)).argmax(1).numpy() == yte).mean())
        print(f'accuratezza sui dati nascosti: {100 * a:.1f}%  (gradient boosting sui token: circa 79%)'); return a
    a = _una_volta(acc)
    return [('restituisce una rete PyTorch (nn.Module)', lambda: isinstance(m(), torch.nn.Module)),
            ('accuratezza ≥ 95% sui dati nascosti', lambda: a() >= 0.95)]

def _ver_e111(ns):
    from torchvision.ops import nms as tv_nms
    iou, nms = _f(ns, 'iou'), _f(ns, 'nms')
    r = np.random.default_rng(0); xy = r.random((40, 2)) * 80; wh = 10 + r.random((40, 2)) * 30
    B = np.hstack([xy, xy + wh]); S = r.random(40)
    return [('iou([0,0,10,10], [5,5,15,15]) ≈ 0.1429', lambda: abs(iou([0, 0, 10, 10], [5, 5, 15, 15]) - 25 / 175) < 1e-9),
            ('riquadri disgiunti: iou = 0', lambda: iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0),
            ('nms dà gli stessi riquadri di torchvision, in ordine di punteggio', lambda: list(nms(B, S, 0.3)) == tv_nms(torch.tensor(B), torch.tensor(S), 0.3).tolist()),
            ('non usa torchvision', _senza(ns, 'nms', ['torchvision', 'ops', 'box_iou']))]

def _ver_e112(ns):
    from sklearn.datasets import load_digits
    Xte = torch.tensor(load_digits().data[1400:] / 16, dtype=torch.float32)
    res = _una_volta(lambda: ns['addestra_autoencoder'](ns['X_cifre']))
    def mse():
        enc, dec = res(); enc.eval(); dec.eval()
        with torch.no_grad():
            v = torch.nn.functional.mse_loss(dec(enc(Xte)), Xte).item()
        print(f'errore di ricostruzione sulle cifre nuove: {v:.4f}  (PCA con 8 componenti: 0.0250)'); return v
    e = _una_volta(mse)
    return [('il codice ha 8 numeri per immagine', lambda: (lambda enc: tuple(enc(Xte[:3]).shape) == (3, 8))(res()[0])),
            ('il decoder restituisce 64 valori per immagine', lambda: (lambda enc, dec: tuple(dec(enc(Xte[:3])).shape) == (3, 64))(*res())),
            ('ricostruisce meglio della PCA: errore < 0,022 sulle cifre nuove', lambda: e() < 0.022)]

def _rif_V(env, gamma=0.95):
    V = np.zeros(env.n_stati)
    for _ in range(1000):
        Vn = np.array([0.0 if s == env.obiettivo else max(r + gamma * V[s2] * (not fine) for s2, r, fine in (env.transizione(s, a) for a in range(4))) for s in range(env.n_stati)])
        if np.max(np.abs(Vn - V)) < 1e-10:
            return Vn
        V = Vn
    return V

def _ver_e121(ns):
    f = _f(ns, 'value_iteration'); env = Griglia()
    return [('restituisce un valore per stato (25)', lambda: np.shape(f(env, 0.95)) == (25,)),
            ('valori uguali al riferimento (γ = 0.95)', lambda: np.allclose(f(env, 0.95), _rif_V(env, 0.95), atol=1e-4)),
            ('funziona con un altro γ e altre trappole', lambda: (lambda e: np.allclose(f(e, 0.8), _rif_V(e, 0.8), atol=1e-4))(Griglia(trappole=(1, 7, 13))))]

def _ver_e122(ns):
    env = Griglia()
    Q = _una_volta(lambda: np.asarray(ns['q_learning'](Griglia())))
    def percorso():
        s, tot = env.reset(), 0
        for _ in range(30):
            s, r, fine = env.step(int(np.argmax(Q()[s]))); tot += r
            if fine:
                return tot
        return None
    return [('Q ha forma (25, 4)', lambda: Q().shape == (25, 4)),
            ("seguendo l'azione migliore di Q si arriva all'obiettivo", lambda: percorso() is not None),
            ('il percorso è il più breve possibile ed evita le trappole (ritorno −8)', lambda: percorso() == -8)]

# ---------------------------------------------------------------- sezioni
SEZIONI_AVANZATE = [
 dict(n=8, percorso='completo', manuale=['cap13', 'cap4'], titolo='Valutare, regolarizzare, preparare i dati', prove='',
  perche="Il programma internazionale chiede di saper misurare un modello in più modi e di scegliere la misura giusta: precision, recall, F1, curva ROC, metriche di regressione. Chiede anche di riconoscere e curare l'overfitting con la regolarizzazione, di conoscere i modelli classici e di preparare dati con valori mancanti o in forma di serie temporale.",
  obiettivi=['calcolare matrice di confusione, precision, recall e F1 e scegliere la soglia migliore',
             'riconoscere underfitting e overfitting e usare la regolarizzazione <b>L1</b> (Lasso) e <b>L2</b> (Ridge)',
             'conoscere k-NN, alberi, ensemble e SVM: quando usarli e quali iperparametri contano',
             'trattare valori mancanti e costruire feature con <b>finestre scorrevoli</b> sulle serie temporali'],
  fonti=[('Corso', 'Google – Machine Learning Crash Course', 'https://developers.google.com/machine-learning/crash-course', 'Metriche, regolarizzazione, preparazione dei dati, con esercizi interattivi.'),
         ('Doc', 'scikit-learn – Model evaluation', 'https://scikit-learn.org/stable/modules/model_evaluation.html', 'Tutte le metriche e quando usarle.'),
         ('Doc', 'scikit-learn – Modelli lineari', 'https://scikit-learn.org/stable/modules/linear_model.html', 'Regressione lineare, Ridge, Lasso, ElasticNet.'),
         ('Libro', 'An Introduction to Statistical Learning', 'https://www.statlearning.com/', 'Capitoli 3, 5, 6 e 8: regressione, validazione, regolarizzazione, alberi.'),
         ('Libro', 'Müller e Guido – Introduction to Machine Learning with Python', 'https://www.oreilly.com/library/view/introduction-to-machine/9781449369880/', 'scikit-learn spiegato modello per modello.'),
         ('Programma', 'IOAI – Syllabus 2027 (PDF)', 'https://ioai-official.org/wp-content/uploads/2026/11/IOAI_Syllabus.pdf', 'Il programma ufficiale delle Olimpiadi Internazionali.')]),
 dict(n=9, percorso='completo', manuale=['cap14'], titolo='Reti neurali dalle basi', prove='',
  perche="Nelle gare internazionali le reti neurali sono ovunque, e il programma chiede di capire cosa succede dentro: discesa del gradiente, backpropagation, funzioni di attivazione e di perdita. Qui le costruisci prima a mano con NumPy, poi con PyTorch, insieme agli strumenti per addestrarle bene: ottimizzatori, learning rate, dropout, early stopping.",
  obiettivi=['implementare la <b>discesa del gradiente</b> e la <b>backpropagation</b> di una piccola rete in NumPy',
             'scegliere attivazioni e perdite: ReLU, sigmoide, softmax, MSE, entropia incrociata',
             'addestrare un MLP in PyTorch con <code>AdamW</code>, mini-batch, dropout ed <b>early stopping</b>',
             'usare la GPU, gli embedding e un autoencoder'],
  fonti=[('Libro', 'Dive into Deep Learning', 'https://d2l.ai/', 'Libro interattivo gratuito con codice PyTorch: capitoli 3–5 e 12.'),
         ('Libro', 'Michael Nielsen – Neural Networks and Deep Learning', 'http://neuralnetworksanddeeplearning.com/', 'Backpropagation spiegata passo per passo.'),
         ('Video', '3Blue1Brown – Neural networks', 'https://www.3blue1brown.com/topics/neural-networks', "L'intuizione visiva di gradiente e backpropagation."),
         ('Corso', 'fast.ai – Practical Deep Learning', 'https://course.fast.ai/', 'Corso pratico con PyTorch, dall\'uso alle basi.'),
         ('Corso', 'MIT 6.S191 – Introduction to Deep Learning', 'https://introtodeeplearning.com/', 'Lezioni e laboratori universitari introduttivi.'),
         ('Libro', 'Goodfellow, Bengio, Courville – Deep Learning', 'https://www.deeplearningbook.org/', 'Le basi teoriche, per approfondire.')]),
 dict(n=10, percorso='completo', manuale=['cap15'], titolo='Attenzione, Transformer e modelli pre-addestrati', prove='',
  perche="Testo, immagini e audio oggi si trattano quasi sempre con Transformer pre-addestrati. Il programma chiede la teoria dell'attenzione e del Transformer per testo e immagini, e la pratica con encoder pre-addestrati, fine-tuning (anche efficiente, con LoRA), generazione di testo e modelli per l'audio.",
  obiettivi=['costruire un vocabolario, codificare e fare <b>padding</b> di sequenze',
             'implementare la <b>scaled dot-product attention</b> con maschera',
             'addestrare un piccolo Transformer e capire encoder, decoder ed encoder–decoder',
             'usare Hugging Face per embedding, fine-tuning, <b>LoRA</b>, generazione e trascrizione audio (capitolo 15 del manuale)'],
  fonti=[('Corso', 'Hugging Face – LLM Course', 'https://huggingface.co/learn/llm-course', 'Transformer e libreria transformers, gratis e con notebook.'),
         ('Blog', 'Jay Alammar – The Illustrated Transformer', 'https://jalammar.github.io/illustrated-transformer/', 'Il Transformer spiegato con disegni.'),
         ('Corso', 'Stanford CS224n – NLP with Deep Learning', 'https://web.stanford.edu/class/cs224n/', 'Slide e lezioni su NLP e Transformer.'),
         ('Video', "Andrej Karpathy – Let's build GPT", 'https://www.youtube.com/watch?v=kCc8FmEb1nY', 'Un piccolo GPT scritto da zero.'),
         ('Libro', 'Alammar e Grootendorst – Hands-On Large Language Models', 'https://www.llm-book.com/', 'Gli LLM spiegati in modo intuitivo.'),
         ('Doc', 'Hugging Face – PEFT', 'https://huggingface.co/docs/peft/index', 'LoRA e le altre tecniche di fine-tuning efficiente.')]),
 dict(n=11, percorso='completo', manuale=['cap16'], titolo='Visione avanzata e modelli generativi', prove='',
  perche="Oltre a classificare immagini, il programma internazionale chiede di saper usare detector di oggetti (YOLO, DETR), reti di segmentazione (U-Net), encoder visione–testo come CLIP, autoencoder, GAN e modelli di diffusione. Gli esercizi allenano le parti che si scrivono a mano: IoU, non-maximum suppression, un autoencoder.",
  obiettivi=["calcolare l'<b>IoU</b> tra riquadri e tra maschere, e implementare la <b>non-maximum suppression</b>",
             'sapere cosa entra ed esce da YOLO, Faster R-CNN, DETR e U-Net',
             'addestrare un <b>autoencoder</b> e capire come funzionano GAN e modelli di diffusione',
             'usare CLIP per classificare immagini senza addestramento'],
  fonti=[('Corso', 'Stanford CS231n', 'https://cs231n.stanford.edu/', 'Visione artificiale e CNN: detection, segmentazione, modelli generativi.'),
         ('Libro', 'Dive into Deep Learning – Computer vision', 'https://d2l.ai/chapter_computer-vision/index.html', 'Detection, segmentazione e transfer learning con codice.'),
         ('Doc', 'Ultralytics YOLO', 'https://docs.ultralytics.com/', 'Detector pronto da usare e da addestrare.'),
         ('Doc', 'torchvision – Modelli', 'https://pytorch.org/vision/stable/models.html', 'Detection e segmentazione pre-addestrate.'),
         ('Doc', 'Hugging Face – Diffusers', 'https://huggingface.co/docs/diffusers/index', 'Modelli di diffusione.'),
         ('Libro', 'Szeliski – Computer Vision: Algorithms and Applications', 'https://szeliski.org/Book/', 'Il riferimento classico della visione artificiale.')]),
 dict(n=12, percorso='completo', manuale=['cap17'], titolo='Reinforcement learning', prove='',
  perche="Il programma internazionale include un'introduzione al reinforcement learning: il ciclo agente–ambiente, ritorno e fattore di sconto, funzioni valore V e Q, programmazione dinamica, Q-learning, DQN e REINFORCE. Il riferimento indicato è il libro di Sutton e Barto.",
  obiettivi=['descrivere un problema come stati, azioni, ricompense ed episodi',
             'calcolare la funzione valore con la <b>value iteration</b> (equazione di Bellman)',
             "implementare il <b>Q-learning</b> con esplorazione ε-greedy",
             'sapere come funzionano DQN (replay, target network) e REINFORCE'],
  fonti=[('Libro', 'Sutton e Barto – Reinforcement Learning: An Introduction', 'http://incompleteideas.net/book/the-book-2nd.html', 'Il riferimento del programma IOAI, gratuito online.'),
         ('Corso', 'Hugging Face – Deep RL Course', 'https://huggingface.co/learn/deep-rl-course', 'Corso pratico gratuito, da Q-learning a PPO.'),
         ('Guida', 'OpenAI – Spinning Up in Deep RL', 'https://spinningup.openai.com/', 'Introduzione ai metodi moderni.'),
         ('Doc', 'Gymnasium', 'https://gymnasium.farama.org/', 'Gli ambienti standard (CartPole, FrozenLake, …).'),
         ('Doc', 'PyTorch – tutorial DQN', 'https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html', 'Un DQN completo su CartPole.')]),
 dict(n=13, percorso='completo', manuale=['cap18'], titolo='Strumenti: terminale Linux, Git, SSH', prove='',
  perche="Alle gare internazionali si lavora spesso su macchine Linux o su server remoti con GPU. Il programma elenca i comandi del terminale da saper usare (ls, cd, rm, mkdir, chmod, sudo, nvidia-smi, htop, ps, grep), le basi di Git e il lavoro via SSH. Qui li ripassi con un quiz e una checklist da fare sul tuo computer.",
  obiettivi=['muoversi tra le cartelle e gestire i file dal terminale, cercare con <code>grep</code>',
             'controllare processi e GPU con <code>ps</code>, <code>htop</code>, <code>nvidia-smi</code>',
             'salvare versioni del codice con Git: <code>add</code>, <code>commit</code>, <code>diff</code>, <code>restore</code>, <code>reset</code>, <code>push</code>',
             'collegarsi a un server con SSH, copiare file e lasciare girare un addestramento'],
  fonti=[('Corso', 'The Missing Semester of Your CS Education (MIT)', 'https://missing.csail.mit.edu/', 'Terminale, Git, SSH e strumenti spiegati per studenti.'),
         ('Guida', 'LinuxCommand.org', 'https://linuxcommand.org/lc3_learning_the_shell.php', 'Il terminale da zero.'),
         ('Libro', 'Pro Git (in italiano)', 'https://git-scm.com/book/it/v2', 'Il libro ufficiale di Git, gratuito.'),
         ('Strumento', 'Learn Git Branching', 'https://learngitbranching.js.org/?locale=it_IT', 'Esercizi interattivi su Git nel browser.')]),
]

VOCI_AVANZATE = [
 # ---- 8
 dict(id='E8.1', manuale=['c13-matrice-di-confusione-precision-recall-f1'], sez=8, tipo='esercizio', titolo='Metriche a mano', verifica=_ver_e81,
      testo="Scrivi la funzione <code>metriche(y_vero, y_pred)</code>, che conta veri e falsi positivi e negativi e calcola precision, recall e F1, senza usare <code>sklearn.metrics</code>.",
      starter=_nie('metriche', 'y_vero, y_pred')),
 dict(id='E8.2', manuale=['c13-regolarizzazione-l1-e-l2', 'c13-underfitting-e-overfitting'], sez=8, tipo='esercizio', titolo='Troppe feature: regolarizzare', prepara=_prep_e82, verifica=_ver_e82,
      testo="Hai solo 150 esempi ma 100 feature, e poche sono davvero utili. Scrivi la funzione <code>addestra_regressione(X, y)</code>, che restituisce un modello addestrato capace di prevedere bene su dati nuovi.",
      starter="print(X_tr.shape, y_tr.shape)\n\ndef addestra_regressione(X, y):\n    # TODO: restituisci un modello scikit-learn addestrato su X, y\n    raise NotImplementedError\n"),
 dict(id='E8.3', manuale=['c13-valori-mancanti-imputazione', 'c13-finestre-scorrevoli'], sez=8, tipo='esercizio', titolo='Serie temporali: buchi e finestre', verifica=_ver_e83,
      testo="Scrivi la funzione <code>prepara_serie(serie, k)</code>, che riempie i valori mancanti di una serie temporale e la trasforma in un problema supervisionato, con gli ultimi <code>k</code> valori come feature e il valore successivo come etichetta.",
      starter=_nie('prepara_serie', 'serie, k')),
 dict(id='E8.4', manuale=['c13-curva-roc-e-auc', 'c4-probabilita-e-soglie'], sez=8, tipo='esercizio', titolo='La soglia migliore', verifica=_ver_e84,
      testo="Un classificatore restituisce probabilità. Scrivi la funzione <code>soglia_migliore(y_vero, prob)</code>, che trova la soglia che rende massima la F1 e restituisce la soglia e la F1 ottenuta.",
      starter=_nie('soglia_migliore', 'y_vero, prob')),
 dict(id='Q8', manuale=['c13-metriche-di-classificazione', 'c13-regolarizzazione-l1-e-l2', 'c13-i-modelli-classici-in-breve'], sez=8, tipo='quiz', titolo='Quiz: valutare e regolarizzare', domande=[
      Q("Su 1000 casi solo 10 sono positivi. Un modello dice sempre «negativo». Quanto valgono accuratezza e recall?", ['99% e 0%', '1% e 100%', '99% e 99%', '50% e 50%'], 0, "L'accuratezza è alta perché quasi tutti i casi sono negativi, ma il modello non trova nessun positivo: recall 0. Con classi sbilanciate l'accuratezza inganna."),
      Q("Il punteggio di addestramento è 0.99, quello di validazione 0.70. Cosa sta succedendo?", ['underfitting', 'overfitting', 'leakage', 'va tutto bene'], 1, "Il modello ha imparato a memoria i dati di addestramento: servono regolarizzazione, un modello più semplice o più dati."),
      Q("Quale regolarizzazione porta molti pesi esattamente a zero, selezionando le feature?", ['L2 (Ridge)', 'L1 (Lasso)', 'dropout', 'nessuna'], 1, "La penalità sui valori assoluti (L1) rende conveniente azzerare i pesi meno utili; L2 li rimpicciolisce senza azzerarli."),
      Q("In <code>LogisticRegression</code>, per regolarizzare di più…", ['aumenti C', 'diminuisci C', 'aumenti max_iter', 'aumenti alpha'], 1, "C è l'inverso della forza della regolarizzazione."),
      Q("Cosa misura l'AUC della curva ROC?", ["l'accuratezza con soglia 0.5", 'quanto bene il modello ordina i positivi sopra i negativi, a qualunque soglia', 'la F1 migliore', "l'errore medio"], 1, "1 = ordine perfetto, 0.5 = a caso. Non dipende dalla soglia."),
      Q("Quale modello ha bisogno di feature standardizzate?", ['random forest', 'gradient boosting', 'k-nearest neighbors', 'albero di decisione'], 2, "k-NN usa le distanze: una feature con valori grandi dominerebbe le altre. I modelli ad alberi guardano solo l'ordine dei valori."),
      Q("Con una serie temporale, come si valida un modello?", ['con train_test_split a caso', 'addestrando sul passato e validando sul futuro', 'con StratifiedKFold', 'non serve validare'], 1, "Mescolando i tempi il modello vedrebbe il futuro: la validazione sarebbe troppo ottimista. Usa un taglio temporale o TimeSeriesSplit.")]),
 # ---- 9
 dict(id='E9.1', manuale=['c14-la-discesa-del-gradiente'], sez=9, tipo='esercizio', titolo='Discesa del gradiente in NumPy', verifica=_ver_e91,
      testo="Scrivi la funzione <code>discesa_gradiente(X, y, lr=0.1, passi=2000)</code>, che trova i pesi di una regressione lineare con la discesa del gradiente sulla MSE, solo con NumPy.",
      starter=_nie('discesa_gradiente', 'X, y, lr=0.1, passi=2000')),
 dict(id='E9.2', manuale=['c14-la-backpropagation', 'c14-funzioni-di-attivazione'], sez=9, tipo='esercizio', titolo='Backpropagation a mano', verifica=_ver_e92,
      testo="Scrivi la funzione <code>addestra_mlp(X, y)</code>, che addestra con NumPy una rete con uno strato nascosto ReLU e un'uscita sigmoide, calcolando i gradienti a mano, e restituisce i pesi.",
      starter="from sklearn.datasets import make_moons\nX, y = make_moons(n_samples=500, noise=0.15, random_state=0)\n\n" + _nie('addestra_mlp', 'X, y, nascosti=16, passi=3000, lr=0.5')),
 dict(id='E9.3', manuale=['c14-weight-decay-ed-early-stopping', 'c14-una-rete-multistrato-mlp-in-pytorch', 'c14-dropout'], sez=9, tipo='esercizio', titolo='MLP con early stopping', prepara=_prep_e93, verifica=_ver_e93,
      testo="Su questi dati la regressione logistica arriva al 77%. Scrivi la funzione <code>addestra_rete(X_tr, y_tr, X_va, y_va)</code>, che addestra un MLP in PyTorch con mini-batch, dropout ed early stopping sulla validazione, e restituisce la rete.",
      starter="print(X_tr.shape, X_va.shape, np.bincount(y_tr))\n\nimport torch, torch.nn as nn\n\ndef addestra_rete(X_tr, y_tr, X_va, y_va):\n    # TODO: restituisci una nn.Module che dato un tensore float (n, 20) dia i logit (n, 2)\n    raise NotImplementedError\n"),
 dict(id='Q9', manuale=['c14-funzioni-di-perdita', 'c14-ottimizzatori-e-learning-rate', 'c14-regolarizzare-una-rete'], sez=9, tipo='quiz', titolo='Quiz: reti neurali', domande=[
      Q("Perché tra uno strato lineare e l'altro serve una funzione come ReLU?", ['per velocizzare il calcolo', 'senza, più strati lineari equivalgono a un solo strato lineare', 'per normalizzare i dati', 'per evitare i nan'], 1, "La composizione di funzioni lineari è lineare: la non linearità dà alla rete la capacità di rappresentare confini complessi."),
      Q("L'ultimo strato di una rete addestrata con <code>CrossEntropyLoss</code> deve avere…", ['una softmax', 'una sigmoide', 'nessuna attivazione: restituisce i logit', 'una ReLU'], 2, "CrossEntropyLoss applica già la softmax al suo interno."),
      Q("La perdita oscilla e poi diventa <code>nan</code>. Cosa provi per primo?", ['aumentare il learning rate', 'diminuire il learning rate', 'togliere il dropout', 'aumentare le epoche'], 1, "Passi troppo grandi fanno saltare i pesi oltre il minimo fino a esplodere."),
      Q("Cosa succede al dropout con <code>model.eval()</code>?", ['azzera metà dei neuroni', 'si spegne: tutti i neuroni sono attivi', 'raddoppia i pesi', 'niente: è sempre uguale'], 1, "Il dropout serve solo in addestramento; per questo prima di valutare si chiama eval()."),
      Q("Cosa fa l'early stopping?", ['ferma l\'addestramento quando la perdita di addestramento è 0', 'ferma quando la perdita di validazione smette di migliorare e tiene i pesi migliori', 'riduce il learning rate', 'toglie gli esempi difficili'], 1, "Evita di continuare ad addestrare quando la rete inizia a fare overfitting."),
      Q("Errore <code>Expected all tensors to be on the same device</code>: cosa vuol dire?", ['la GPU è rotta', 'un tensore è sulla CPU e un altro sulla GPU', 'il batch è troppo grande', 'manca torch.no_grad()'], 1, "Modello e dati vanno spostati sullo stesso dispositivo con .to(device).")]),
 # ---- 10
 dict(id='E10.1', manuale=['c15-tokenizzazione-e-vocabolario', 'c13-sequenze-di-lunghezza-diversa-padding'], sez=10, tipo='esercizio', titolo='Vocabolario e padding', verifica=_ver_e101,
      testo="Scrivi due funzioni: <code>costruisci_vocab(testi, min_freq=1)</code>, che assegna un numero a ogni parola, e <code>codifica(testo, vocab, L)</code>, che trasforma una frase in una lista di esattamente <code>L</code> numeri.",
      starter=_nie('costruisci_vocab', 'testi, min_freq=1') + '\n\n' + _nie('codifica', 'testo, vocab, L')),
 dict(id='E10.2', manuale=['c15-il-meccanismo-di-attenzione'], sez=10, tipo='esercizio', titolo="L'attenzione in NumPy", verifica=_ver_e102,
      testo="Scrivi la funzione <code>attenzione(Q, K, V, maschera=None)</code>, che calcola la scaled dot-product attention e restituisce l'uscita e la matrice dei pesi.",
      starter=_nie('attenzione', 'Q, K, V, maschera=None')),
 dict(id='E10.3', manuale=['c15-il-transformer', 'c15-il-meccanismo-di-attenzione'], sez=10, tipo='esercizio', titolo='Un piccolo Transformer', prepara=_prep_e103, verifica=_ver_e103,
      testo="Ogni sequenza ha 10 token da 1 a 9. L'etichetta è 1 se il <b>primo</b> token compare di nuovo più avanti nella sequenza. Scrivi la funzione <code>addestra_transformer(X, y)</code>, che addestra un piccolo Transformer e lo restituisce.",
      starter="print(X_tr[:3], y_tr[:3])\n\nimport torch, torch.nn as nn\n\ndef addestra_transformer(X, y):\n    # TODO: restituisci una nn.Module che dato un tensore di interi (n, 10) dia i logit (n, 2)\n    raise NotImplementedError\n"),
 dict(id='Q10', manuale=['c15-hugging-face-usare-modelli-pre-addestrati', 'c15-fine-tuning-efficiente-con-lora', 'c15-modelli-linguistici-e-generazione'], sez=10, tipo='quiz', titolo='Quiz: Transformer e modelli pre-addestrati', domande=[
      Q("Perché nell'attenzione si divide per √d?", ['per normalizzare V', 'perché i prodotti scalari non diventino troppo grandi e la softmax troppo «secca»', 'per ridurre la memoria', 'per la maschera'], 1, "Con d grande i prodotti scalari crescono e la softmax darebbe quasi tutto il peso a una sola posizione."),
      Q("A cosa serve la maschera causale?", ['a ignorare il padding', 'a impedire che un token veda quelli successivi, nei modelli che generano testo', 'a scegliere le teste', 'a ridurre il vocabolario'], 1, "Un decoder deve prevedere il token successivo senza conoscerlo."),
      Q("Perché un Transformer ha bisogno degli embedding di posizione?", ['per il padding', "perché l'attenzione da sola non sa in che ordine sono i token", 'per la softmax', 'per il fine-tuning'], 1, "Senza posizione, «il cane morde l'uomo» e «l'uomo morde il cane» sarebbero uguali."),
      Q("Con LoRA cosa si addestra?", ['tutti i pesi del modello', 'solo due piccole matrici aggiunte a certi strati, con i pesi originali congelati', 'solo il tokenizzatore', 'solo gli embedding di posizione'], 1, "Così si addestra una piccola frazione dei parametri, con molta meno memoria."),
      Q("Quale modello si usa per ottenere embedding di frasi da dare a un classificatore?", ['un encoder (tipo BERT) con mean pooling', 'un decoder con generate()', 'un modello di diffusione', 'una GAN'], 0, "Gli encoder vedono tutta la frase e producono una rappresentazione per ogni token: la media mascherata dà un vettore per frase."),
      Q("Aumentare la temperatura nella generazione rende il testo…", ['più prevedibile', 'più vario (e più a rischio di errori)', 'più corto', 'uguale'], 1, "La temperatura alta «appiattisce» le probabilità: vengono scelti più spesso token meno probabili."),
      Q("Whisper serve a…", ['generare immagini', 'trascrivere il parlato in testo', 'classificare tabelle', 'tradurre codice'], 1, "Whisper è un modello encoder–decoder per il riconoscimento vocale.")]),
 # ---- 11
 dict(id='E11.1', manuale=['c16-iou-quanto-due-riquadri-si-sovrappongono', 'c16-non-maximum-suppression'], sez=11, tipo='esercizio', titolo='IoU e non-maximum suppression', verifica=_ver_e111,
      testo="Scrivi due funzioni: <code>iou(a, b)</code>, che misura quanto si sovrappongono due riquadri <code>[x1, y1, x2, y2]</code>, e <code>nms(riquadri, punteggi, soglia)</code>, che elimina i riquadri doppioni come fa un detector.",
      starter=_nie('iou', 'a, b') + '\n\n' + _nie('nms', 'riquadri, punteggi, soglia')),
 dict(id='E11.2', manuale=['c14-autoencoder', 'c16-modelli-generativi'], sez=11, tipo='esercizio', titolo='Un autoencoder per le cifre', prepara=_prep_e112, verifica=_ver_e112,
      testo="<code>X_cifre</code> contiene 1400 immagini di cifre 8 × 8 (64 valori tra 0 e 1). Scrivi la funzione <code>addestra_autoencoder(X)</code>, che comprime ogni immagine in 8 numeri e la ricostruisce, meglio di quanto faccia la PCA.",
      starter="print(X_cifre.shape, X_cifre.min(), X_cifre.max())\n\nimport torch, torch.nn as nn\n\ndef addestra_autoencoder(X):\n    # TODO: restituisci (encoder, decoder): encoder (n, 64) → (n, 8), decoder (n, 8) → (n, 64)\n    raise NotImplementedError\n"),
 dict(id='Q11', manuale=['c16-segmentazione', 'c16-clip-immagini-e-testo-nello-stesso-spazio', 'c16-gan', 'c16-modelli-di-diffusione'], sez=11, tipo='quiz', titolo='Quiz: visione avanzata', domande=[
      Q("Cosa restituisce un detector di oggetti per ogni oggetto trovato?", ['solo la classe', 'un riquadro, una classe e un punteggio', 'una maschera per pixel', 'un embedding'], 1, "I riquadri sono di solito (x1, y1, x2, y2) in pixel."),
      Q("A cosa servono le connessioni a salto della U-Net?", ['a ridurre i parametri', 'a passare al decoder i dettagli dell\'encoder, per bordi precisi', 'a fare data augmentation', 'a normalizzare'], 1, "Il decoder recupera così le informazioni spaziali perse riducendo l'immagine."),
      Q("Come classifica CLIP un'immagine senza addestramento?", ['con k-means', "confrontando l'embedding dell'immagine con quelli di frasi che descrivono le classi", 'con una GAN', 'non può'], 1, "Immagini e testi stanno nello stesso spazio: vince la frase più simile."),
      Q("In una GAN, il discriminatore…", ['genera immagini', 'cerca di distinguere esempi veri da esempi generati', 'toglie rumore', 'comprime le immagini'], 1, "Il generatore migliora cercando di ingannarlo."),
      Q("Durante l'addestramento, un modello di diffusione impara a…", ['classificare immagini', 'stimare il rumore aggiunto a un\'immagine', 'ritagliare oggetti', 'tradurre testo'], 1, "Per generare, si parte da rumore puro e lo si toglie un passo alla volta."),
      Q("Nella non-maximum suppression si eliminano i riquadri che…", ['hanno punteggio basso', 'si sovrappongono troppo a un riquadro con punteggio più alto', 'sono piccoli', 'sono vicini al bordo'], 1, "Così resta un solo riquadro per oggetto.")]),
 # ---- 12
 dict(id='E12.1', manuale=['c17-programmazione-dinamica-quando-lambiente-e-noto', 'c17-funzioni-valore-ed-equazioni-di-bellman'], sez=12, tipo='esercizio', titolo='Value iteration', prepara=_prep_rl, verifica=_ver_e121,
      testo="<code>env</code> è una griglia 5 × 5 con quattro trappole. Scrivi la funzione <code>value_iteration(env, gamma)</code>, che calcola il valore ottimo di ogni stato applicando ripetutamente l'equazione di Bellman.",
      starter="print(env.n_stati, env.n_azioni, env.obiettivo, sorted(env.trappole))\nprint(env.transizione(0, 3))   # (stato successivo, ricompensa, finito?)\n\n" + _nie('value_iteration', 'env, gamma=0.95')),
 dict(id='E12.2', manuale=['c17-imparare-dallesperienza-td-e-q-learning'], sez=12, tipo='esercizio', titolo='Q-learning', prepara=_prep_rl, verifica=_ver_e122,
      testo="Ora l'agente non conosce le transizioni: può solo provare con <code>env.reset()</code> ed <code>env.step(a)</code>. Scrivi la funzione <code>q_learning(env)</code>, che impara la tabella Q con esplorazione ε-greedy e la restituisce.",
      starter=_nie('q_learning', 'env, episodi=500, alfa=0.5, gamma=0.95, seme=0')),
 dict(id='Q12', manuale=['c17-ritorno-fattore-di-sconto-e-policy', 'c17-dqn-q-learning-con-una-rete-neurale', 'c17-policy-gradient-reinforce'], sez=12, tipo='quiz', titolo='Quiz: reinforcement learning', domande=[
      Q("Con fattore di sconto γ = 0 l'agente…", ['pianifica a lungo termine', 'considera solo la prossima ricompensa', 'non impara', 'esplora di più'], 1, "Le ricompense future vengono moltiplicate per γ, γ², …: con γ = 0 spariscono."),
      Q("Che differenza c'è tra V(s) e Q(s, a)?", ['nessuna', "V è il valore dello stato; Q il valore di fare l'azione a nello stato s", 'Q è solo per DQN', 'V è la policy'], 1, "Conoscendo Q la policy migliore è scegliere in ogni stato l'azione con Q più alto."),
      Q("Perché serve l'esplorazione ε-greedy?", ['per velocizzare', "per provare anche azioni che oggi sembrano peggiori e scoprire quelle migliori", 'per ridurre la memoria', 'per la target network'], 1, "Un agente che sceglie sempre l'azione migliore conosciuta può non trovare mai quella davvero migliore."),
      Q("A cosa serve l'experience replay nel DQN?", ['a salvare il modello', 'ad addestrare su transizioni estratte a caso dal passato, meno correlate tra loro', 'a ridurre il fattore di sconto', 'a giocare più veloce'], 1, "Passi consecutivi sono molto simili: mescolarli rende l'addestramento più stabile."),
      Q("REINFORCE impara…", ['la tabella Q', 'direttamente la policy, aumentando la probabilità delle azioni seguite da ritorni alti', 'il modello dell\'ambiente', 'la funzione V con la programmazione dinamica'], 1, "È un metodo policy gradient; usa il ritorno di tutto l'episodio.")]),
 # ---- 13
 dict(id='Q13', manuale=['c18-il-terminale-muoversi-e-gestire-i-file', 'c18-git-versioni-del-codice', 'c18-ssh-lavorare-su-un-server-remoto'], sez=13, tipo='quiz', titolo='Quiz: terminale, Git, SSH', domande=[
      Q("Quale comando rende eseguibile il programma <code>blackbox</code>?", ['<code>sudo blackbox</code>', '<code>chmod +x blackbox</code>', '<code>run blackbox</code>', '<code>mkdir blackbox</code>'], 1, "Poi si lancia con ./blackbox."),
      Q("Come trovi in quali file della cartella compare <code>def risolvi</code>?", ['<code>ls def risolvi</code>', '<code>grep -rn "def risolvi" .</code>', '<code>cat def risolvi</code>', '<code>find def risolvi</code>'], 1, "-r cerca in tutte le sottocartelle, -n mostra il numero di riga."),
      Q("Quale comando mostra quanta memoria della GPU è usata?", ['<code>htop</code>', '<code>nvidia-smi</code>', '<code>df -h</code>', '<code>ps aux</code>'], 1, "htop mostra CPU e RAM, nvidia-smi la GPU."),
      Q("Hai modificato <code>risolvi.py</code> e vuoi tornare alla versione dell'ultimo commit. Quale comando?", ['<code>git restore risolvi.py</code>', '<code>git add risolvi.py</code>', '<code>git push</code>', '<code>git status</code>'], 0, "restore scarta le modifiche non salvate in un commit: attenzione, si perdono."),
      Q("Vuoi che un addestramento continui anche se la connessione SSH cade. Cosa usi?", ['<code>Ctrl+C</code>', '<code>nohup python3 addestra.py &</code> oppure tmux', '<code>scp</code>', '<code>git commit</code>'], 1, "Senza, i programmi lanciati dalla sessione si fermano quando si chiude."),
      Q("Quale comando copia <code>output.txt</code> dal server alla cartella corrente del tuo computer?", ['<code>cp server:output.txt .</code>', '<code>scp studente@server:~/output.txt .</code>', '<code>ssh output.txt</code>', '<code>git pull output.txt</code>'], 1, "scp funziona come cp, ma tra computer diversi.")]),
 dict(id='C13', manuale=['cap18'], sez=13, tipo='checklist', titolo='Checklist: prove sul tuo computer', checklist=[
      'Apro un terminale, mi muovo tra le cartelle con cd e ls, creo e cancello una cartella di prova',
      'Conto le righe di un file con wc -l e cerco una parola con grep',
      'Lancio uno script Python in background con nohup e ne seguo il log con tail -f',
      'Creo un repository Git, faccio due commit e torno al primo con git restore o git reset',
      'Mi collego a un computer remoto (o a un servizio come Colab via terminale) e copio un file con scp',
      'In un runtime con GPU controllo la GPU con nvidia-smi e da PyTorch con torch.cuda.is_available()']),
]

DETTAGLI_AVANZATI = {
 'E8.1': dict(
   ragionamento="<p>Con due classi ogni coppia (vero, previsto) cade in una di quattro caselle: vero positivo (1, 1), falso positivo (0, 1), falso negativo (1, 0), vero negativo (0, 0). Con NumPy ogni casella si conta in una riga: <code>np.sum((y_vero == 1) &amp; (y_pred == 1))</code>. Da questi quattro numeri vengono tutte le metriche.</p><p>Il caso delicato è la divisione per zero: se il modello non prevede mai «positivo», TP + FP = 0 e la precision non è definita. La convenzione di scikit-learn (<code>zero_division=0</code>) è restituire 0, e lo stesso vale per la F1.</p>",
   dati="Due array NumPy della stessa lunghezza, con valori 0 e 1: le etichette vere e quelle previste.",
   output="Un <b>dizionario</b> con le chiavi <code>'tp'</code>, <code>'fp'</code>, <code>'fn'</code>, <code>'tn'</code> (interi) e <code>'precision'</code>, <code>'recall'</code>, <code>'f1'</code> (numeri tra 0 e 1)." + _pre("vero    = [1,1,1,1,0,0,0,0,0,0]\nprevisto= [1,1,1,0,1,1,0,0,0,0]\n→ tp=3 fp=2 fn=1 tn=4  precision=0.6  recall=0.75  f1≈0.667"),
   passi=["Conta le quattro caselle con condizioni combinate da <code>&amp;</code> e <code>np.sum</code>.",
          "Precision = TP / (TP + FP), recall = TP / (TP + FN): se il denominatore è 0, usa 0.",
          "F1 = 2 · P · R / (P + R), anche qui 0 se P + R = 0.",
          "Confronta il risultato con <code>sklearn.metrics.f1_score</code> nella cella del laboratorio (non dentro la funzione)."],
   librerie=[('numpy', 'confronti tra array e conteggi')],
   controlli=['tp, fp, fn, tn giusti', 'precision, recall e F1 uguali a scikit-learn su 300 casi', 'nessun positivo previsto: precision e F1 valgono 0 (senza errori)', 'non usa le funzioni di sklearn.metrics']),
 'E8.2': dict(
   ragionamento="<p>Con 100 feature e solo 150 esempi una regressione lineare normale ha quasi un peso per ogni esempio: si adatta anche al rumore e su dati nuovi va male (R² circa 0,43). Serve <b>regolarizzare</b>.</p><p>Il testo dice che poche feature sono utili: è la situazione in cui la penalità <b>L1</b> (Lasso) è la scelta giusta, perché porta a zero i pesi delle feature inutili. Ridge (L2) rimpicciolisce tutti i pesi ma li tiene tutti, e qui rende meno. La forza della penalità (<code>alpha</code>) non va indovinata: <code>LassoCV</code> e <code>RidgeCV</code> la scelgono con la validazione incrociata sui soli dati di addestramento.</p>",
   dati="<code>X_tr</code>: matrice (150, 100) di feature; <code>y_tr</code>: 150 valori numerici da prevedere. Il test con altri 500 esempi è nascosto.",
   output="Un modello scikit-learn <b>già addestrato</b> (con il metodo <code>predict</code>). La verifica calcola il suo R² sui 500 esempi nascosti.",
   passi=["Prova come base <code>LinearRegression().fit(X, y)</code> e misura con <code>cross_val_score(…, scoring='r2')</code>.",
          "Prova <code>RidgeCV(alphas=np.logspace(-3, 3, 20))</code> e <code>LassoCV(cv=5)</code> e confronta i punteggi di validazione incrociata.",
          "Restituisci il modello migliore addestrato su tutti i dati. Con Lasso guarda <code>np.sum(modello.coef_ != 0)</code>: quante feature ha tenuto?"],
   librerie=[('scikit-learn', '<code>LinearRegression</code>, <code>RidgeCV</code>, <code>LassoCV</code>, <code>cross_val_score</code>')],
   controlli=['restituisce un modello con predict()', 'R² sui dati nascosti ≥ 0,75']),
 'E8.3': dict(
   ragionamento="<p>In una serie temporale un valore mancante si riempie con l'<b>ultimo valore noto</b> (<i>forward-fill</i>): usa solo il passato, quindi non porta nel modello informazioni dal futuro. All'inizio della serie non c'è un valore precedente: si usa il primo valore noto.</p><p>Per prevedere il prossimo valore si usano come feature gli ultimi <code>k</code>: la finestra che parte dalla posizione <i>i</i> contiene <code>serie[i : i+k]</code> e la sua etichetta è <code>serie[i+k]</code>. Le finestre complete con un'etichetta dopo sono <code>n − k</code>. <code>sliding_window_view</code> le crea tutte senza cicli.</p>",
   dati="Un array NumPy di numeri, con alcuni <code>np.nan</code> (valori mancanti), e un intero <code>k</code>.",
   output="Una coppia <code>(X, y)</code>: <code>X</code> di forma <code>(n − k, k)</code> con le finestre, <code>y</code> di forma <code>(n − k,)</code> con il valore successivo a ogni finestra. La serie originale non va modificata." + _pre("serie = [nan, 2, nan, 4, 5, nan, 7],  k = 3\nriempita = [2, 2, 2, 4, 5, 5, 7]\nX = [[2,2,2], [2,2,4], [2,4,5], [4,5,5]]     y = [4, 5, 5, 7]"),
   passi=["Fai una copia e riempila: con pandas <code>pd.Series(serie).ffill().bfill().to_numpy()</code> (<code>bfill</code> sistema i valori mancanti iniziali), oppure con un ciclo che ricorda l'ultimo valore noto.",
          "Crea le finestre: <code>sliding_window_view(riempita, k)[:-1]</code> (l'ultima finestra non ha un valore dopo).",
          "Le etichette sono <code>riempita[k:]</code>."],
   librerie=[('numpy', '<code>np.isnan</code>, <code>sliding_window_view</code>'), ('pandas', '<code>ffill</code>, <code>bfill</code>')],
   controlli=["valori mancanti riempiti con l'ultimo valore noto (all'inizio: il primo valore noto)", "finestre ed etichette giuste sull'esempio", 'forme (n − k, k) e (n − k,) su una serie di 100 valori', 'non modifica la serie originale']),
 'E8.4': dict(
   ragionamento="<p>La F1 dipende dalla soglia con cui le probabilità diventano 0 o 1: con una soglia bassa si trovano più positivi (recall alta, precision bassa), con una alta il contrario. La soglia 0,5 non è per forza la migliore.</p><p>La F1 cambia solo quando la soglia «scavalca» una delle probabilità, quindi basta provare come soglie i valori distinti di <code>prob</code> (<code>np.unique</code>) e tenere quella con F1 più alta. In gara si fa sulla <b>validazione</b>, poi si applica la soglia trovata ai dati di test.</p>",
   dati="<code>y_vero</code>: array di 0 e 1; <code>prob</code>: array della stessa lunghezza con le probabilità di classe 1 date da un modello.",
   output="Una tupla <code>(soglia, f1)</code>: la soglia <code>t</code> per cui la previsione <code>prob &gt;= t</code> ha la F1 più alta, e quella F1.",
   passi=["Per ogni <code>t</code> in <code>np.unique(prob)</code> calcola la F1 di <code>(prob &gt;= t).astype(int)</code> (con <code>f1_score</code> o con la tua funzione di E8.1).",
          "Tieni la soglia con la F1 più alta.",
          "Restituisci <code>(soglia, f1)</code>."],
   librerie=[('numpy', '<code>np.unique</code>'), ('scikit-learn', '<code>f1_score</code>')],
   controlli=['restituisce (soglia, F1)', 'la F1 restituita è quella della soglia restituita', 'è la F1 più alta possibile']),
 'E9.1': dict(
   ragionamento="<p>La regressione lineare cerca <code>w</code> e <code>b</code> che rendono minima la MSE, la media di <code>(X·w + b − y)²</code>. La derivata della MSE rispetto a <code>w</code> è <code>2 · Xᵀ · errore / n</code> e rispetto a <code>b</code> è <code>2 · media(errore)</code>, dove <code>errore = X·w + b − y</code>. La discesa del gradiente parte da pesi a zero e ripete: calcola l'errore, calcola i gradienti, sposta i pesi di <code>−lr · gradiente</code>.</p><p>Il calcolo è vettoriale: una sola moltiplicazione matrice–vettore per tutti gli esempi, senza cicli sugli esempi. Con feature tra 0 e 1, <code>lr = 0.1</code> e 2000 passi bastano per arrivare vicino alla soluzione esatta.</p>",
   dati="<code>X</code>: matrice (n, d); <code>y</code>: vettore di n valori.",
   output="Una tupla <code>(w, b)</code>: <code>w</code> array di d pesi, <code>b</code> un numero.",
   passi=["Inizializza <code>w = np.zeros(X.shape[1])</code> e <code>b = 0.0</code>.",
          "Ripeti <code>passi</code> volte: <code>errore = X @ w + b - y</code>; <code>grad_w = 2 * X.T @ errore / len(y)</code>; <code>grad_b = 2 * errore.mean()</code>.",
          "Aggiorna <code>w -= lr * grad_w</code> e <code>b -= lr * grad_b</code>.",
          "Stampa la MSE ogni 200 passi: deve scendere sempre."],
   librerie=[('numpy', 'prodotti matrice–vettore')],
   controlli=['restituisce (w, b) con w di 3 valori', 'pesi entro 0,05 dalla soluzione esatta', 'non usa soluzioni già pronte (lstsq, inv, solve, LinearRegression)']),
 'E9.2': dict(
   ragionamento="<p>Le due mezzelune non si separano con una retta: serve uno strato nascosto con una non linearità. In avanti: <code>z1 = X·W1 + b1</code>, <code>h = ReLU(z1)</code>, <code>p = sigmoide(h·W2 + b2)</code>.</p><p>All'indietro si applica la regola della catena. Con sigmoide ed entropia incrociata la derivata della perdita rispetto a <code>z2</code> è semplicemente <code>(p − y) / n</code>. Da qui: <code>dW2 = hᵀ · d2</code>; il gradiente torna allo strato nascosto come <code>d2 · W2ᵀ</code>, moltiplicato per la derivata della ReLU (1 dove <code>z1 &gt; 0</code>, altrimenti 0); infine <code>dW1 = Xᵀ · d1</code>. I bias prendono la somma dei gradienti sulle righe. I pesi iniziali devono essere casuali, non tutti uguali.</p>",
   dati="<code>X</code>: (500, 2) coordinate dei punti; <code>y</code>: 500 etichette 0/1 (le due mezzelune).",
   output="La tupla <code>(W1, b1, W2, b2)</code> con forme <code>(2, h)</code>, <code>(h,)</code>, <code>(h, 1)</code>, <code>(1,)</code>. La verifica fa il passo in avanti con ReLU e sigmoide su punti nuovi e conta le risposte giuste (p &gt; 0,5 → classe 1).",
   passi=["Inizializza <code>W1</code> e <code>W2</code> con <code>rng.normal(0, 1, …)</code>, i bias a zero; trasforma <code>y</code> in colonna: <code>y.reshape(-1, 1)</code>.",
          "Nel ciclo: passo in avanti, poi <code>d2 = (p - y) / n</code>, <code>gW2 = h.T @ d2</code>, <code>gb2 = d2.sum(0)</code>, <code>d1 = (d2 @ W2.T) * (z1 &gt; 0)</code>, <code>gW1 = X.T @ d1</code>, <code>gb1 = d1.sum(0)</code>.",
          "Aggiorna ogni parametro: <code>W1 -= lr * gW1</code> e così via.",
          "Stampa l'accuratezza sui dati di addestramento ogni 500 passi."],
   librerie=[('numpy', 'prodotti tra matrici, <code>np.maximum</code>, <code>np.exp</code>')],
   controlli=['restituisce W1, b1, W2, b2 con forme (2, h), (h,), (h, 1), (1,)', 'accuratezza ≥ 95% su punti nuovi', 'solo NumPy: niente PyTorch né scikit-learn']),
 'E9.3': dict(
   ragionamento="<p>La regressione logistica si ferma al 77% perché i dati hanno più gruppi per classe e i confini non sono lineari: serve un modello più flessibile, come un MLP con due strati nascosti. Una rete flessibile però tende all'overfitting, quindi servono tre accorgimenti: <b>dropout</b> tra gli strati, <b>weight decay</b> (AdamW) e <b>early stopping</b> sulla validazione, tenendo i pesi dell'epoca migliore.</p><p>I mini-batch (per esempio 64 esempi) rendono ogni epoca più efficace di un solo passo su tutti i dati. Prima di misurare la validazione si passa a <code>model.eval()</code>, che spegne il dropout, e poi si torna a <code>model.train()</code>.</p>",
   dati="<code>X_tr</code> (2400, 20) e <code>y_tr</code> per addestrare; <code>X_va</code> (600, 20) e <code>y_va</code> per la validazione. Le etichette sono 0 o 1. Il test con altri 1000 esempi è nascosto.",
   output="Una rete PyTorch (<code>nn.Module</code>) che, dato un tensore float di forma <code>(n, 20)</code>, restituisce i logit <code>(n, 2)</code>. La verifica la mette in <code>eval()</code> e misura l'accuratezza sui dati nascosti.",
   passi=["Converti i dati: <code>torch.tensor(X_tr)</code> per le feature, <code>torch.tensor(y_tr)</code> per le etichette (interi).",
          "Rete: <code>Linear(20, 128) → ReLU → Dropout(0.2) → Linear(128, 128) → ReLU → Dropout(0.2) → Linear(128, 2)</code>; ottimizzatore <code>AdamW(lr=1e-3, weight_decay=1e-2)</code>.",
          "Ogni epoca: mescola gli indici con <code>torch.randperm</code> e fai un passo per ogni mini-batch da 64.",
          "Dopo ogni epoca calcola la perdita di validazione con <code>torch.no_grad()</code>; salva una copia dei pesi migliori (<code>copy.deepcopy(rete.state_dict())</code>) e fermati dopo 15 epoche senza miglioramenti.",
          "Ricarica i pesi migliori e restituisci la rete."],
   librerie=[('torch', '<code>nn.Sequential</code>, <code>nn.Dropout</code>, <code>optim.AdamW</code>')],
   controlli=['restituisce una rete PyTorch (nn.Module)', 'accuratezza ≥ 88% sui dati nascosti']),
 'E10.1': dict(
   ragionamento="<p>Il vocabolario associa a ogni parola un intero. Due numeri sono riservati: 0 per il <b>padding</b> e 1 per le parole <b>sconosciute</b>, quelle che non erano nei testi di addestramento o erano troppo rare. Ordinare le parole dalla più frequente rende il vocabolario stabile e permette di tagliarlo facilmente.</p><p>Un modello vuole sequenze tutte della stessa lunghezza <code>L</code>: le frasi lunghe si <b>troncano</b>, quelle corte si completano con 0.</p>",
   dati="Una lista di frasi (stringhe). Le parole sono separate da spazi; maiuscole e minuscole vanno considerate uguali.",
   output="<code>costruisci_vocab</code>: un dizionario parola → numero con <code>'&lt;pad&gt;': 0</code>, <code>'&lt;unk&gt;': 1</code>, poi le parole con almeno <code>min_freq</code> occorrenze, numerate da 2 in ordine di frequenza decrescente (a parità, in ordine alfabetico). <code>codifica</code>: una lista di esattamente <code>L</code> interi." + _pre("testi = ['Il gatto dorme', 'il cane corre', 'il gatto corre veloce', 'un gatto']\nvocab → {'<pad>':0, '<unk>':1, 'gatto':2, 'il':3, 'corre':4, 'cane':5, 'dorme':6, 'un':7, 'veloce':8}\ncodifica('Il gatto vola', vocab, 5) → [3, 2, 1, 0, 0]"),
   passi=["Conta le parole con <code>Counter(p for t in testi for p in t.lower().split())</code>.",
          "Ordina le coppie con <code>sorted(conteggi.items(), key=lambda x: (-x[1], x[0]))</code>: frequenza decrescente, poi alfabetico.",
          "Crea il dizionario partendo da <code>{'&lt;pad&gt;': 0, '&lt;unk&gt;': 1}</code> e aggiungi le parole con almeno <code>min_freq</code> occorrenze.",
          "In <code>codifica</code>: <code>vocab.get(parola, 1)</code> per ogni parola, poi tronca a <code>L</code> e aggiungi zeri fino a <code>L</code>."],
   librerie=[],
   controlli=["'<pad>' vale 0 e '<unk>' vale 1", 'parole in minuscolo, dalla più frequente; a parità in ordine alfabetico', 'min_freq=2 tiene solo le parole che compaiono almeno 2 volte', 'codifica tronca, riempie con 0 e usa 1 per le parole sconosciute']),
 'E10.2': dict(
   ragionamento="<p>La formula è <code>softmax(Q·Kᵀ / √d) · V</code>. <code>Q·Kᵀ</code> dà una matrice con un punteggio per ogni coppia (query, key); la softmax si applica <b>riga per riga</b>, così ogni query distribuisce un peso totale 1 tra le key; i pesi mescolano i vettori di <code>V</code>.</p><p>Due dettagli numerici. La <b>maschera</b> (True = posizione permessa) si applica prima della softmax, mettendo −∞ (o un numero molto negativo) dove è False: dopo la softmax quel peso è 0. Per la <b>stabilità</b> si sottrae a ogni riga il suo massimo prima di <code>np.exp</code>: il risultato non cambia, ma si evita l'overflow con valori grandi.</p>",
   dati="<code>Q</code> (n_q, d), <code>K</code> (n_k, d), <code>V</code> (n_k, d_v): array NumPy. <code>maschera</code>: facoltativa, array booleano (n_q, n_k), True dove l'attenzione è permessa.",
   output="La tupla <code>(uscita, pesi)</code>: uscita di forma <code>(n_q, d_v)</code>, pesi <code>(n_q, n_k)</code> con righe che sommano a 1.",
   passi=["<code>punteggi = Q @ K.T / np.sqrt(Q.shape[-1])</code>.",
          "Se c'è la maschera: <code>punteggi = np.where(maschera, punteggi, -np.inf)</code>.",
          "Softmax per righe: sottrai <code>punteggi.max(axis=-1, keepdims=True)</code>, fai <code>np.exp</code>, dividi per la somma della riga.",
          "Restituisci <code>pesi @ V, pesi</code>."],
   librerie=[('numpy', 'prodotti tra matrici, <code>np.where</code>, <code>keepdims</code>')],
   controlli=['forme: uscita (5, 4) e pesi (5, 6)', 'ogni riga dei pesi somma a 1', 'risultato uguale al riferimento', 'con la maschera le posizioni vietate hanno peso 0', 'stabile con valori grandi (niente nan)']),
 'E10.3': dict(
   ragionamento="<p>Il compito dipende dall'<b>ordine</b> e dal confronto tra token: bisogna sapere qual è il primo token e cercarlo nel resto. Un modello che guarda solo quali token ci sono (o un MLP sulle singole posizioni) fatica: il gradient boosting arriva circa al 79%. L'attenzione invece confronta direttamente ogni token con tutti gli altri, e con gli <b>embedding di posizione</b> sa chi è il primo.</p><p>Basta un Transformer minuscolo: embedding dei token più embedding di posizione, due strati <code>nn.TransformerEncoderLayer</code> e la media degli embedding finali verso uno strato lineare con 2 uscite. Con dati sintetici abbondanti e senza rumore, il dropout si può togliere.</p>",
   dati="<code>X_tr</code>: matrice di interi (8000, 10), token da 1 a 9; <code>y_tr</code>: 1 se il primo token ricompare più avanti, altrimenti 0. Il test con altre 2000 sequenze è nascosto.",
   output="Una rete PyTorch (<code>nn.Module</code>) che, dato un tensore di interi <code>(n, 10)</code>, restituisce i logit <code>(n, 2)</code>." + _pre("[3 7 1 3 9 2 2 5 8 6] → 1   (il 3 ricompare)\n[4 1 6 2 9 8 7 5 3 1] → 0"),
   passi=["Embedding: <code>nn.Embedding(10, 32)</code> per i token e <code>nn.Embedding(10, 32)</code> per le posizioni (<code>torch.arange(10)</code>).",
          "Encoder: <code>nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True), 2)</code>.",
          "Testa: media sulla dimensione dei token e <code>nn.Linear(32, 2)</code>.",
          "Addestra con <code>AdamW(lr=2e-3)</code>, mini-batch da 128, per 5–10 epoche, misurando l'accuratezza su una parte dei dati tenuta da parte."],
   librerie=[('torch', '<code>nn.Embedding</code>, <code>nn.TransformerEncoderLayer</code>')],
   controlli=['restituisce una rete PyTorch (nn.Module)', 'accuratezza ≥ 95% sui dati nascosti']),
 'E11.1': dict(
   ragionamento="<p>L'intersezione di due rettangoli allineati agli assi è ancora un rettangolo: il suo angolo in alto a sinistra è il <b>massimo</b> dei due angoli in alto a sinistra, quello in basso a destra il <b>minimo</b> dei due in basso a destra. Se larghezza o altezza vengono negative non si toccano: l'intersezione è 0. L'unione è la somma delle aree meno l'intersezione, contata due volte.</p><p>La NMS è un algoritmo goloso: ordina i riquadri per punteggio decrescente, prende il primo, scarta tutti quelli che hanno IoU <b>maggiore</b> della soglia con lui, e ripete sui rimanenti finché non ne restano.</p>",
   dati="Riquadri <code>[x1, y1, x2, y2]</code> con <code>x1 &lt; x2</code> e <code>y1 &lt; y2</code>. Per <code>nms</code>: un array (n, 4) di riquadri, un array di n punteggi, una soglia di IoU.",
   output="<code>iou</code>: un numero tra 0 e 1. <code>nms</code>: la lista degli <b>indici</b> dei riquadri tenuti, in ordine di punteggio decrescente." + _pre("iou([0,0,10,10], [5,5,15,15]) = 25 / 175 ≈ 0.1429"),
   passi=["In <code>iou</code>: calcola gli estremi dell'intersezione con <code>max</code> e <code>min</code>, l'area con <code>max(0, larghezza) * max(0, altezza)</code>, poi intersezione / unione.",
          "In <code>nms</code>: <code>ordine = list(np.argsort(-punteggi))</code>; finché la lista non è vuota togli il primo, aggiungilo ai tenuti e filtra gli altri con <code>iou(...) &lt;= soglia</code>.",
          "Confronta il risultato con <code>torchvision.ops.nms</code> nel laboratorio."],
   librerie=[('numpy', '<code>np.argsort</code>')],
   controlli=['iou([0,0,10,10], [5,5,15,15]) ≈ 0.1429', 'riquadri disgiunti: iou = 0', 'nms dà gli stessi riquadri di torchvision, in ordine di punteggio', 'non usa torchvision']),
 'E11.2': dict(
   ragionamento="<p>La PCA con 8 componenti è il miglior «compressore lineare» possibile: proietta ogni immagine su 8 direzioni. Un autoencoder con strati nascosti e ReLU può imparare una compressione <b>non lineare</b>, e quindi ricostruire meglio con lo stesso numero di valori.</p><p>Si addestra senza etichette: l'input è anche l'obiettivo, e la perdita è la MSE tra immagine ricostruita e originale. L'uscita del decoder con una sigmoide resta tra 0 e 1, come i pixel. Mini-batch e qualche centinaio di epoche (pochi secondi su CPU) bastano.</p>",
   dati="<code>X_cifre</code>: array (1400, 64) di float tra 0 e 1, cifre scritte a mano 8 × 8. Altre 397 cifre sono tenute da parte per la verifica.",
   output="La tupla <code>(encoder, decoder)</code>: due <code>nn.Module</code>. L'encoder trasforma un tensore <code>(n, 64)</code> in <code>(n, 8)</code>, il decoder fa il contrario. La verifica misura la MSE di ricostruzione sulle cifre nuove.",
   passi=["Encoder: <code>Linear(64, 64) → ReLU → Linear(64, 8)</code>; decoder: <code>Linear(8, 64) → ReLU → Linear(64, 64) → Sigmoid</code>.",
          "Un solo ottimizzatore per i due: <code>Adam(list(enc.parameters()) + list(dec.parameters()), lr=3e-3)</code>.",
          "Addestra per 150 epoche a mini-batch da 64 con <code>mse_loss(dec(enc(b)), b)</code>.",
          "Confronta con la PCA: <code>PCA(8)</code>, <code>inverse_transform</code> e la stessa MSE."],
   librerie=[('torch', '<code>nn.Sequential</code>, <code>mse_loss</code>'), ('scikit-learn', '<code>PCA</code> per il confronto')],
   controlli=['il codice ha 8 numeri per immagine', 'il decoder restituisce 64 valori per immagine', 'ricostruisce meglio della PCA: errore < 0,022 sulle cifre nuove']),
 'E12.1': dict(
   ragionamento="<p>Qui l'ambiente è <b>noto</b>: <code>env.transizione(s, a)</code> dice dove porta ogni azione e con che ricompensa. Il valore ottimo soddisfa l'equazione di Bellman: <code>V(s) = max_a [ r + γ · V(s') ]</code>, con <code>V = 0</code> nell'obiettivo (episodio finito, niente futuro).</p><p>La <b>value iteration</b> parte da V = 0 e applica l'equazione a tutti gli stati, ripetutamente: ogni giro propaga l'informazione di un passo più lontano dall'obiettivo. Ci si ferma quando nessun valore cambia più di una tolleranza piccola.</p>",
   dati="<code>env</code>: una <code>Griglia</code> 5 × 5 con <code>n_stati = 25</code>, l'obiettivo nello stato 24 e trappole che costano −10. <code>env.transizione(s, a)</code> restituisce <code>(s2, r, finito)</code>.",
   output="Un array NumPy di 25 valori, uno per stato.",
   passi=["<code>V = np.zeros(env.n_stati)</code>.",
          "Ripeti: per ogni stato diverso dall'obiettivo calcola <code>max(r + gamma * V[s2] * (not finito) for a in range(4))</code> usando <code>env.transizione(s, a)</code>.",
          "Fermati quando <code>np.max(np.abs(V_nuovo - V)) &lt; 1e-8</code>.",
          "Ricava la policy (l'azione che dà il massimo) e stampala come frecce: deve evitare le trappole."],
   librerie=[('numpy', 'array e <code>np.max</code>')],
   controlli=['restituisce un valore per stato (25)', 'valori uguali al riferimento (γ = 0.95)', 'funziona con un altro γ e altre trappole']),
 'E12.2': dict(
   ragionamento="<p>Senza conoscere le transizioni non si può applicare Bellman a tutti gli stati: si impara dall'esperienza. Dopo ogni passo <code>(s, a, r, s')</code> il Q-learning avvicina <code>Q[s, a]</code> all'obiettivo <code>r + γ · max Q[s']</code> (solo <code>r</code> se l'episodio è finito), di una frazione <code>α</code>.</p><p>Per trovare il percorso migliore l'agente deve <b>esplorare</b>: con probabilità ε sceglie un'azione a caso, altrimenti la migliore secondo Q. ε parte da 1 (tutto a caso) e scende fino a 0,05, così all'inizio si esplora e alla fine si sfrutta quello che si è imparato. Un limite di passi per episodio evita episodi infiniti.</p>",
   dati="<code>env</code>: la stessa griglia, usata solo con <code>env.reset()</code> (restituisce lo stato iniziale) ed <code>env.step(a)</code> (restituisce <code>(s2, r, finito)</code>).",
   output="La tabella <code>Q</code>: array (25, 4). La verifica parte dallo stato 0, segue sempre l'azione con Q più alto e controlla di arrivare all'obiettivo con ritorno −8 (8 passi, nessuna trappola).",
   passi=["<code>rng = np.random.default_rng(seme)</code> e <code>Q = np.zeros((env.n_stati, env.n_azioni))</code>.",
          "Per ogni episodio: <code>eps = max(0.05, 1 - episodio / 300)</code>, poi <code>s = env.reset()</code>.",
          "Finché non è finito (e al massimo 100 passi): scegli <code>a</code> con ε-greedy, fai <code>env.step(a)</code>, aggiorna <code>Q[s, a] += alfa * (r + gamma * Q[s2].max() * (not finito) - Q[s, a])</code>.",
          "Restituisci Q e stampa la policy come frecce."],
   librerie=[('numpy', 'generatore casuale, <code>argmax</code>')],
   controlli=['Q ha forma (25, 4)', "seguendo l'azione migliore di Q si arriva all'obiettivo", 'il percorso è il più breve possibile ed evita le trappole (ritorno −8)']),
}

SOL.update({
 'E8.1': '''def metriche(y_vero, y_pred):
    y_vero, y_pred = np.asarray(y_vero), np.asarray(y_pred)
    tp = int(np.sum((y_vero == 1) & (y_pred == 1)))
    fp = int(np.sum((y_vero == 0) & (y_pred == 1)))
    fn = int(np.sum((y_vero == 1) & (y_pred == 0)))
    tn = int(np.sum((y_vero == 0) & (y_pred == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0      # convenzione: 0 se il denominatore è 0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'precision': precision, 'recall': recall, 'f1': f1}

print(metriche(np.array([1,1,1,1,0,0,0,0,0,0]), np.array([1,1,1,0,1,1,0,0,0,0])))
''',
 'E8.2': '''from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.model_selection import cross_val_score

for nome, m in [('lineare', LinearRegression()), ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 20))), ('lasso', LassoCV(cv=5, max_iter=20000))]:
    print(nome, cross_val_score(m, X_tr, y_tr, cv=5, scoring='r2').mean().round(3))

def addestra_regressione(X, y):
    # poche feature utili su 100: la penalità L1 azzera le altre; alpha scelto con la validazione incrociata
    return LassoCV(cv=5, max_iter=20000).fit(X, y)

m = addestra_regressione(X_tr, y_tr)
print('feature tenute:', np.sum(m.coef_ != 0))
''',
 'E8.3': '''from numpy.lib.stride_tricks import sliding_window_view

def prepara_serie(serie, k):
    riempita = pd.Series(serie).ffill().bfill().to_numpy()   # ultimo valore noto; all'inizio il primo noto
    X = sliding_window_view(riempita, k)[:-1]                # l'ultima finestra non ha un valore dopo
    y = riempita[k:]
    return X, y

X, y = prepara_serie(np.array([np.nan, 2, np.nan, 4, 5, np.nan, 7]), 3)
print(X); print(y)
''',
 'E8.4': '''from sklearn.metrics import f1_score

def soglia_migliore(y_vero, prob):
    migliore = (None, -1.0)
    for t in np.unique(prob):                 # la F1 cambia solo quando la soglia supera una probabilità
        f1 = f1_score(y_vero, (prob >= t).astype(int))
        if f1 > migliore[1]:
            migliore = (t, f1)
    return migliore

r = np.random.default_rng(0); y = r.integers(0, 2, 200); p = np.clip(0.3 * y + 0.7 * r.random(200), 0, 1)
print(soglia_migliore(y, p))
''',
 'E9.1': '''def discesa_gradiente(X, y, lr=0.1, passi=2000):
    w, b = np.zeros(X.shape[1]), 0.0
    for passo in range(passi):
        errore = X @ w + b - y
        grad_w = 2 * X.T @ errore / len(y)    # derivata della MSE rispetto a w
        grad_b = 2 * errore.mean()            # e rispetto a b
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b

r = np.random.default_rng(0); X = r.random((300, 3)); y = X @ np.array([2.0, -3.0, 1.5]) + 0.7
print(discesa_gradiente(X, y))
''',
 'E9.2': '''from sklearn.datasets import make_moons
X, y = make_moons(n_samples=500, noise=0.15, random_state=0)

def addestra_mlp(X, y, nascosti=16, passi=3000, lr=0.5):
    rng = np.random.default_rng(0)
    y = y.reshape(-1, 1)
    W1, b1 = rng.normal(0, 1, (X.shape[1], nascosti)), np.zeros(nascosti)
    W2, b2 = rng.normal(0, 1, (nascosti, 1)), np.zeros(1)
    for passo in range(passi):
        z1 = X @ W1 + b1; h = np.maximum(z1, 0)            # avanti
        p = 1 / (1 + np.exp(-(h @ W2 + b2)))
        d2 = (p - y) / len(X)                              # indietro: sigmoide + entropia incrociata
        gW2, gb2 = h.T @ d2, d2.sum(0)
        d1 = (d2 @ W2.T) * (z1 > 0)                        # derivata della ReLU
        gW1, gb1 = X.T @ d1, d1.sum(0)
        W1 -= lr * gW1; b1 -= lr * gb1; W2 -= lr * gW2; b2 -= lr * gb2
    return W1, b1, W2, b2

W1, b1, W2, b2 = addestra_mlp(X, y)
p = 1 / (1 + np.exp(-(np.maximum(X @ W1 + b1, 0) @ W2 + b2)))
print('accuratezza in addestramento:', np.mean((p.ravel() > 0.5) == y))
''',
 'E9.3': '''import copy, torch, torch.nn as nn

def addestra_rete(X_tr, y_tr, X_va, y_va):
    torch.manual_seed(0)
    Xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
    Xv, yv = torch.tensor(X_va), torch.tensor(y_va)
    rete = nn.Sequential(nn.Linear(20, 128), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2))
    opt = torch.optim.AdamW(rete.parameters(), lr=1e-3, weight_decay=1e-2)
    migliore, pesi, attesa = float('inf'), None, 0
    for epoca in range(300):
        rete.train()
        ordine = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 64):                      # mini-batch da 64
            idx = ordine[i:i + 64]
            opt.zero_grad()
            nn.functional.cross_entropy(rete(Xt[idx]), yt[idx]).backward()
            opt.step()
        rete.eval()
        with torch.no_grad():
            val = nn.functional.cross_entropy(rete(Xv), yv).item()
        if val < migliore:
            migliore, pesi, attesa = val, copy.deepcopy(rete.state_dict()), 0
        else:
            attesa += 1
            if attesa >= 15:                                   # early stopping
                break
    rete.load_state_dict(pesi)
    print('epoche:', epoca + 1, '| migliore perdita di validazione:', round(migliore, 3))
    return rete

rete = addestra_rete(X_tr, y_tr, X_va, y_va)
rete.eval()
with torch.no_grad():
    print('accuratezza in validazione:', (rete(torch.tensor(X_va)).argmax(1).numpy() == y_va).mean())
''',
 'E10.1': '''from collections import Counter

def costruisci_vocab(testi, min_freq=1):
    conteggi = Counter(p for t in testi for p in t.lower().split())
    vocab = {'<pad>': 0, '<unk>': 1}
    for parola, n in sorted(conteggi.items(), key=lambda x: (-x[1], x[0])):   # più frequenti prima, poi alfabetico
        if n >= min_freq:
            vocab[parola] = len(vocab)
    return vocab

def codifica(testo, vocab, L):
    ids = [vocab.get(p, vocab['<unk>']) for p in testo.lower().split()][:L]   # tronca
    return ids + [vocab['<pad>']] * (L - len(ids))                           # completa con il padding

v = costruisci_vocab(['Il gatto dorme', 'il cane corre', 'il gatto corre veloce', 'un gatto'])
print(v); print(codifica('Il gatto vola', v, 5))
''',
 'E10.2': '''def attenzione(Q, K, V, maschera=None):
    punteggi = Q @ K.T / np.sqrt(Q.shape[-1])
    if maschera is not None:
        punteggi = np.where(maschera, punteggi, -np.inf)       # posizioni vietate: peso 0 dopo la softmax
    punteggi = punteggi - punteggi.max(axis=-1, keepdims=True) # stabilità numerica
    pesi = np.exp(punteggi)
    pesi /= pesi.sum(axis=-1, keepdims=True)
    return pesi @ V, pesi

r = np.random.default_rng(0)
out, pesi = attenzione(r.normal(size=(3, 4)), r.normal(size=(3, 4)), r.normal(size=(3, 2)), np.tril(np.ones((3, 3), bool)))
print(pesi.round(2))
''',
 'E10.3': '''import torch, torch.nn as nn

class PiccoloTransformer(nn.Module):
    def __init__(self, vocab=10, L=10, d=32):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(L, d)
        strato = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(strato, num_layers=2)
        self.testa = nn.Linear(d, 2)
    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        return self.testa(self.encoder(h).mean(dim=1))

def addestra_transformer(X, y):
    torch.manual_seed(0)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    rete = PiccoloTransformer()
    opt = torch.optim.AdamW(rete.parameters(), lr=2e-3)
    for epoca in range(8):
        rete.train()
        ordine = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            idx = ordine[i:i + 128]
            opt.zero_grad()
            nn.functional.cross_entropy(rete(Xt[idx]), yt[idx]).backward()
            opt.step()
        rete.eval()
        with torch.no_grad():
            print('epoca', epoca, 'accuratezza su 1000 esempi:', (rete(Xt[:1000]).argmax(1) == yt[:1000]).float().mean().item())
    return rete

rete = addestra_transformer(X_tr, y_tr)
''',
 'E11.1': '''def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)

def nms(riquadri, punteggi, soglia):
    ordine = list(np.argsort(-np.asarray(punteggi)))     # dal punteggio più alto
    tenuti = []
    while ordine:
        i = ordine.pop(0)
        tenuti.append(int(i))
        ordine = [j for j in ordine if iou(riquadri[i], riquadri[j]) <= soglia]   # scarta i doppioni
    return tenuti

print(iou([0, 0, 10, 10], [5, 5, 15, 15]))
print(nms(np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]]), np.array([0.9, 0.8, 0.7]), 0.5))
''',
 'E11.2': '''import torch, torch.nn as nn

def addestra_autoencoder(X):
    torch.manual_seed(0)
    Xt = torch.tensor(X)
    enc = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 8))
    dec = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 64), nn.Sigmoid())
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=3e-3)
    for epoca in range(150):
        ordine = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 64):
            b = Xt[ordine[i:i + 64]]
            opt.zero_grad()
            nn.functional.mse_loss(dec(enc(b)), b).backward()
            opt.step()
    return enc, dec

enc, dec = addestra_autoencoder(X_cifre)
with torch.no_grad():
    print('errore di ricostruzione in addestramento:', nn.functional.mse_loss(dec(enc(torch.tensor(X_cifre))), torch.tensor(X_cifre)).item())
''',
 'E12.1': '''def value_iteration(env, gamma=0.95):
    V = np.zeros(env.n_stati)
    while True:
        V_nuovo = np.zeros(env.n_stati)
        for s in range(env.n_stati):
            if s == env.obiettivo:
                continue                                   # stato finale: valore 0
            V_nuovo[s] = max(r + gamma * V[s2] * (not fine)
                             for s2, r, fine in (env.transizione(s, a) for a in range(env.n_azioni)))
        if np.max(np.abs(V_nuovo - V)) < 1e-8:
            return V_nuovo
        V = V_nuovo

V = value_iteration(env)
print(V.reshape(5, 5).round(1))
policy = [max(range(4), key=lambda a: env.transizione(s, a)[1] + 0.95 * V[env.transizione(s, a)[0]]) for s in range(25)]
print(np.array(['↑↓←→'[a] for a in policy]).reshape(5, 5))
''',
 'E12.2': '''def q_learning(env, episodi=500, alfa=0.5, gamma=0.95, seme=0):
    rng = np.random.default_rng(seme)
    Q = np.zeros((env.n_stati, env.n_azioni))
    for episodio in range(episodi):
        eps = max(0.05, 1 - episodio / 300)                # esplorazione che diminuisce
        s, fine, passi = env.reset(), False, 0
        while not fine and passi < 100:
            a = int(rng.integers(env.n_azioni)) if rng.random() < eps else int(np.argmax(Q[s]))
            s2, r, fine = env.step(a)
            Q[s, a] += alfa * (r + gamma * Q[s2].max() * (not fine) - Q[s, a])
            s, passi = s2, passi + 1
    return Q

Q = q_learning(env)
print(np.array(['↑↓←→'[a] for a in Q.argmax(axis=1)]).reshape(5, 5))
''',
})

for _v in VOCI_AVANZATE:
    _v.update(DETTAGLI_AVANZATI.get(_v['id'], {}))
_i7 = next(i for i, s in enumerate(SEZIONI_CORSO) if s['n'] == 7)
SEZIONI_CORSO[_i7 + 1:_i7 + 1] = SEZIONI_AVANZATE          # dopo la strategia: la Parte 2
CORSO_VOCI.extend(VOCI_AVANZATE)
VOCI.update({_v['id']: _v for _v in VOCI_AVANZATE})

PAGINA = r'''<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Palestra OIA</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/codemirror.min.css">
<style>
:root{--side:#0f172a;--side2:#1e293b;--sideink:#cbd5e1;--bg:#f4f6fa;--card:#fff;--ink:#0f172a;--mute:#64748b;--line:#e2e8f0;
--acc:#2563eb;--acc2:#1d4ed8;--ok:#059669;--okbg:#ecfdf5;--ko:#dc2626;--kobg:#fef2f2;--gara:#d97706;--garabg:#fffbeb;
--mono:'JetBrains Mono',ui-monospace,Menlo,Consolas,monospace;--sans:'IBM Plex Sans',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}
*{box-sizing:border-box;min-width:0}
html,body{height:100%;margin:0}
body{font:15px/1.55 var(--sans);color:var(--ink);background:var(--bg);display:grid;grid-template-columns:300px 1fr;grid-template-rows:56px 1fr;overflow:hidden}
a{color:var(--acc);text-decoration:none;font-weight:600}a:hover{text-decoration:underline}
code{font-family:var(--mono);font-size:.88em;background:#eef2f7;padding:1px 5px;border-radius:5px}
button{font:inherit;cursor:pointer;border:0;border-radius:8px;padding:8px 14px;font-weight:600;min-height:38px}
button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #93c5fd;outline-offset:2px}
button:disabled{opacity:.45;cursor:not-allowed}
.b-pri{background:var(--acc);color:#fff}.b-pri:hover:not(:disabled){background:var(--acc2)}
.b-ok{background:var(--ok);color:#fff}.b-gara{background:var(--gara);color:#fff}
.b-sec{background:#e8edf5;color:var(--ink)}.b-sec:hover:not(:disabled){background:#dbe3ee}
.b-stop{background:var(--ko);color:#fff}
.b-ghost{background:transparent;color:var(--mute)}.b-ghost:hover{color:var(--ink);background:#eef2f7}
/* barra in alto */
#top{grid-column:1/-1;display:flex;align-items:center;gap:18px;padding:0 18px;background:var(--side);color:#fff;border-bottom:1px solid #0b1222}
#top .brand{font-weight:700;font-size:17px;letter-spacing:.01em;display:flex;align-items:center;gap:10px;cursor:pointer}
#top .brand i{display:inline-block;width:26px;height:26px;border-radius:7px;background:linear-gradient(135deg,#60a5fa,#2563eb 55%,#f59e0b);box-shadow:inset 0 -3px 0 rgba(0,0,0,.18)}
#top .prog{flex:1;display:flex;align-items:center;gap:10px;max-width:420px;color:var(--sideink);font-size:13px}
.bar{flex:1;height:8px;border-radius:99px;background:rgba(148,163,184,.25);overflow:hidden}.bar>div{height:100%;background:#60a5fa;border-radius:99px;transition:width .4s}
#timer{display:none;font:600 15px var(--mono);padding:6px 12px;border-radius:8px;background:#1e293b}
#top .sp{flex:1}
#top .run{font-size:13px;color:var(--sideink);display:flex;align-items:center;gap:8px}
.dot{width:9px;height:9px;border-radius:50%;background:#22c55e;display:inline-block}
.dot.busy{background:#f59e0b;animation:pulse 1s infinite}
@keyframes pulse{50%{opacity:.35}}
@media (prefers-reduced-motion:reduce){.dot.busy{animation:none}}
/* barra laterale */
#side{background:var(--side2);color:var(--sideink);overflow-y:auto;padding:10px 8px 30px}
.sez{margin:6px 0 2px}
.sez-h{display:flex;align-items:center;gap:8px;padding:8px 10px;border-radius:8px;cursor:pointer;color:#e2e8f0;font-weight:600;font-size:13.5px}
.sez-h:hover,.voce:hover{background:rgba(148,163,184,.12)}
.sez-h .n{flex:none;width:22px;height:22px;border-radius:6px;background:#334155;display:grid;place-items:center;font-size:12px}
.sez-h .mini{margin-left:auto;font-size:11px;color:#94a3b8;font-weight:500}
.voce{display:flex;align-items:center;gap:8px;padding:6px 10px 6px 40px;border-radius:8px;cursor:pointer;font-size:13.5px}
.voce .st{flex:none;width:14px;height:14px;border-radius:50%;border:2px solid #475569}
.voce.fatto .st{background:#22c55e;border-color:#22c55e}
.voce .tp{margin-left:auto;font-size:10.5px;font-weight:700;letter-spacing:.02em;color:#94a3b8}
.voce .tp.g{color:#fbbf24}
.attiva{background:rgba(96,165,250,.18)!important;color:#fff}
/* area principale */
#main{overflow-y:auto;padding:26px clamp(16px,3vw,40px) 60px}
.wrap{max-width:1100px;margin:0 auto}
.kick{display:flex;gap:8px;align-items:center;margin-bottom:6px;font-size:12.5px;color:var(--mute);font-weight:600}
.pill{display:inline-block;padding:2px 10px;border-radius:99px;font-size:12px;font-weight:700}
.p-ese{background:#e0e7ff;color:#3730a3}.p-gara{background:#fef3c7;color:#92400e}.p-quiz{background:#fce7f3;color:#9d174d}.p-sez{background:#e2e8f0;color:#334155}
h1{font-size:30px;line-height:1.15;margin:0 0 10px;text-wrap:balance}
h2{font-size:18px;margin:26px 0 10px}
.desc{max-width:80ch;color:#1e293b}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(250px,100%),1fr));gap:12px}
.fonte{display:flex;gap:12px;align-items:flex-start;padding:12px 14px;border:1px solid var(--line);border-radius:12px;background:#fff}
.fonte .t{flex:none;font-size:10.5px;font-weight:700;color:#475569;background:#eef2f7;border-radius:6px;padding:3px 7px;margin-top:2px}
.fonte .nota{color:var(--mute);font-size:13.5px}
ul.ob{margin:0;padding-left:20px}ul.ob li{margin:4px 0}
.lista-voci .voce2{display:flex;gap:12px;align-items:center;padding:12px 14px;border:1px solid var(--line);border-radius:12px;background:#fff;cursor:pointer;margin:8px 0}
.lista-voci .voce2:hover{border-color:#93c5fd}
.lista-voci .voce2 .sc{margin-left:auto;font:600 13px var(--mono);color:var(--mute)}
/* editor */
.ws{display:grid;grid-template-rows:auto auto auto;gap:12px;margin-top:16px}
.ed{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff}
.ed .bar2{display:flex;align-items:center;gap:8px;padding:8px 10px;border-bottom:1px solid var(--line);background:#f8fafc;flex-wrap:wrap}
.ed .bar2 .hint{font-size:12px;color:var(--mute);margin-left:4px}
.ed .bar2 .sp{flex:1}
.CodeMirror{height:auto;min-height:260px;font:14px/1.6 var(--mono)}
.CodeMirror-scroll{min-height:260px;max-height:62vh}
.CodeMirror-gutters{background:#f8fafc;border-right:1px solid var(--line)}
.cm-s-default .cm-keyword{color:#7c3aed;font-weight:600}.cm-s-default .cm-def{color:#2563eb}.cm-s-default .cm-string{color:#047857}
.cm-s-default .cm-comment{color:#94a3b8;font-style:italic}.cm-s-default .cm-number{color:#c2410c}.cm-s-default .cm-builtin{color:#0e7490}
textarea.fallback{width:100%;min-height:320px;border:0;padding:12px;font:14px/1.6 var(--mono);resize:vertical;outline:none;tab-size:4}
.out{border:1px solid var(--line);border-radius:12px;background:#0b1020;color:#e2e8f0;min-height:90px}
.out .h{display:flex;align-items:center;gap:8px;padding:8px 12px;border-bottom:1px solid #1e293b;font-size:12.5px;color:#94a3b8}
.out pre{margin:0;padding:12px 14px;font:13px/1.55 var(--mono);white-space:pre-wrap;word-break:break-word;max-height:340px;overflow:auto}
.out pre.err{color:#fca5a5}
.res{border-radius:12px;padding:14px 18px;border:1px solid var(--line);background:#fff}
.res.ok{background:var(--okbg);border-color:#a7f3d0}.res.ko{background:var(--kobg);border-color:#fecaca}
.res ul{list-style:none;margin:6px 0 0;padding:0}.res li{padding:3px 0}.res li .why{color:var(--mute);font-size:13px}
.score{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap}
.score .big{font:700 44px/1 var(--sans);font-variant-numeric:tabular-nums}
.imgs img{max-width:100%;border-radius:8px;background:#fff;margin-top:8px}
/* quiz */
.q{background:#fff;border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin:10px 0}
.q label{display:flex;gap:10px;align-items:flex-start;padding:6px 8px;border-radius:8px;cursor:pointer}
.q label:hover{background:#f1f5f9}
.q input{margin-top:5px;width:16px;height:16px}
.q .sp{display:none;margin-top:8px;font-size:14px}
.q.giusta{border-color:#6ee7b7}.q.sbagliata{border-color:#fca5a5}
.ck label{display:flex;gap:12px;align-items:center;padding:10px 12px;border:1px solid var(--line);border-radius:10px;background:#fff;margin:8px 0;cursor:pointer}
.ck input{width:18px;height:18px}
select,input[type=number]{font:inherit;padding:8px 10px;border-radius:8px;border:1px solid var(--line);min-height:40px;background:#fff}
/* manuale */
body.man{grid-template-columns:300px minmax(0,1fr) var(--mw,540px)}
#manpanel{display:none;grid-row:2;grid-column:3;position:relative;background:#fff;border-left:1px solid var(--line);flex-direction:column;min-height:0}
body.man #manpanel{display:flex}
#manpanel .mh{display:flex;align-items:center;gap:8px;padding:6px 10px 6px 14px;border-bottom:1px solid var(--line);background:#f8fafc;font-size:14px}
#manpanel .mh .sp{flex:1}
#manpanel .mh a{font-size:13px}
#manpanel iframe{flex:1;width:100%;border:0;min-height:0}
.grip{position:absolute;left:-4px;top:0;bottom:0;width:8px;cursor:col-resize;z-index:5}
.grip:hover,.grip.on{background:rgba(37,99,235,.25)}
body.trascino iframe{pointer-events:none}
body.trascino{user-select:none}
.nelman{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:4px 0 6px;font-size:13.5px;color:var(--mute)}
.nelman a{display:inline-flex;align-items:center;gap:6px;background:#eef2ff;color:#3730a3;border-radius:99px;padding:4px 12px;font-weight:600;cursor:pointer;text-decoration:none}
.nelman a:hover{background:#e0e7ff;text-decoration:none}
#bMan{background:#1e293b;color:#e2e8f0;border:1px solid #334155;min-height:34px;padding:5px 12px}
#bMan.on{background:#2563eb;border-color:#2563eb;color:#fff}
/* consegna sempre visibile e hint */
.consegna{background:#fff;border:1px solid var(--line);border-radius:14px;padding:4px 18px 12px;margin:12px 0 4px}
.hintbox{background:#fffbeb;border-bottom:1px solid #fde68a;padding:6px 16px 12px;max-height:55vh;overflow:auto}
.hintbox .hh{display:flex;align-items:center;gap:8px;padding:4px 0;position:sticky;top:-6px;background:#fffbeb;z-index:2}
.hintbox .hh .sp{flex:1}
.hintbox table.lib td{border-bottom-color:#fde68a}
#bhint.on{background:#fef3c7;color:#92400e}
/* istruzioni */
details.istr{background:#fff;border:1px solid var(--line);border-radius:14px;padding:4px 18px 10px;margin:12px 0 4px}
details.istr summary{cursor:pointer;font-weight:700;padding:10px 0;color:#1e293b}
details.istr .blk h3,.card .blk h3{font-size:13px;text-transform:none;letter-spacing:0;color:#475569;margin:12px 0 6px;font-weight:700}
.consegna .blk h3,.hintbox .blk h3{font-size:13.5px;color:#334155;margin:12px 0 6px;font-weight:700}
.ig{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:4px 26px}
.blk ul,.blk ol{margin:4px 0;padding-left:22px}.blk li{margin:4px 0}
ol.passi li::marker{font-weight:700;color:var(--acc)}
ul.ctr{list-style:none;padding-left:0}ul.ctr li::before{content:'☐ ';color:#94a3b8}
pre.es{background:#0b1020;color:#e2e8f0;border-radius:8px;padding:10px 12px;font:12.5px/1.5 var(--mono);overflow:auto;margin:8px 0;white-space:pre}
.tw2{overflow-x:auto}
table.lib{border-collapse:collapse;width:100%;font-size:13.5px}
table.lib th{text-align:left;font-size:12px;color:#64748b;font-weight:600;padding:6px 8px;border-bottom:1px solid var(--line)}
table.lib td{padding:8px;border-bottom:1px solid #f1f5f9;vertical-align:top}
.mini2{font-size:12.5px;color:var(--mute);margin-top:3px}
.cmd{display:flex;align-items:center;gap:6px;margin:3px 0;flex-wrap:nowrap}.cmd code{white-space:nowrap}
.cmd .lab{font-size:11px;font-weight:700;color:#64748b;min-width:70px}
.cmd code{font-size:12.5px}
.cmd.big{flex-wrap:wrap}.cmd.big code{font-size:14px;padding:6px 10px;white-space:normal}
button.cp{min-height:26px;padding:2px 8px;font-size:12px;background:#eef2f7;color:#334155;border-radius:6px}
button.cp:hover{background:#e2e8f0}
.ok-l{color:var(--ok);font-weight:600;white-space:nowrap}.ko-l{color:var(--ko);font-weight:600;white-space:nowrap}
#bTab{color:#cbd5e1;border:1px solid #334155;border-radius:8px;padding:6px 10px;font-weight:600;font-size:13px;white-space:nowrap;text-decoration:none}#bTab:hover{background:#1e293b;text-decoration:none}
#bFull{background:transparent;color:#cbd5e1;border:1px solid #334155;min-height:34px;padding:4px 10px}
/* modale */
#modal{position:fixed;inset:0;background:rgba(15,23,42,.55);display:none;place-items:center;z-index:50;padding:20px}
#modal .box{background:#fff;border-radius:14px;max-width:820px;width:100%;max-height:86vh;display:flex;flex-direction:column;overflow:hidden}
#modal .box .c{padding:18px 20px;overflow:auto}
#modal pre{background:#0b1020;color:#e2e8f0;border-radius:10px;padding:14px;font:13px/1.55 var(--mono);white-space:pre;overflow:auto;margin:0}
#modal .f{display:flex;gap:8px;justify-content:flex-end;padding:12px 16px;border-top:1px solid var(--line)}
.regole{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(220px,100%),1fr));gap:12px;margin-top:14px}
.regole .card b{display:block;margin-bottom:4px}
.home-hero{background:linear-gradient(120deg,#0f172a,#1e3a8a 70%,#b45309);color:#fff;border-radius:18px;padding:28px 30px;position:relative;overflow:hidden}
.home-hero h1{color:#fff;font-size:34px}.home-hero p{color:#cbd5e1;max-width:62ch;margin:6px 0 0}
.home-hero svg{position:absolute;right:-20px;bottom:-30px;opacity:.9}
.sezcard{cursor:pointer}.sezcard:hover{border-color:#93c5fd}
.sezcard .n{font:700 13px var(--mono);color:var(--mute)}
/* --- home, percorsi, risorse --- */
body.solo{grid-template-columns:minmax(0,1fr)}
body.solo #side,body.solo #bNav,body.solo .prog,body.solo #modo{display:none!important}
body.solo #main{grid-column:1}
body.solo.man{grid-template-columns:minmax(0,1fr) var(--mw,540px)}
body.solo.man #manpanel{grid-column:2}
body.manfull{grid-template-columns:minmax(0,1fr)!important}
body.manfull #main{display:none}
body.manfull #manpanel{grid-column:1!important;border-left:0}
body.manfull .grip{display:none}
#modo{font:600 12.5px var(--sans);color:#cbd5e1;background:transparent;border:1px solid #334155;border-radius:999px;padding:3px 10px;min-height:0;cursor:pointer;white-space:nowrap}
#modoMenu{display:none;position:fixed;z-index:60;min-width:280px;background:#fff;color:var(--ink);border:1px solid var(--line);border-radius:12px;box-shadow:0 12px 32px rgba(15,23,42,.18);padding:6px}
#modoMenu.on{display:block}
#modoMenu button{display:flex;gap:10px;align-items:flex-start;width:100%;text-align:left;background:transparent;border:0;border-radius:8px;padding:9px 10px;font:inherit;color:inherit;cursor:pointer;min-height:0}
#modoMenu button:hover,#modoMenu button:focus-visible{background:#f1f5f9}
#modoMenu .ck{flex:none;width:16px;color:var(--acc);font-weight:700}
#modoMenu b{display:block;font-size:14px}
#modoMenu small{display:block;color:var(--mute);font-size:12.5px;font-weight:400}
#modoMenu hr{border:0;border-top:1px solid var(--line);margin:4px 2px}
.sez-h .chev{flex:none;order:-1;width:20px;height:22px;margin:0 -2px 0 -4px;padding:0;min-height:0;border:0;border-radius:5px;background:transparent;color:#94a3b8;font-size:11px;cursor:pointer;transition:transform .15s}
.sez-h .chev:hover{background:rgba(148,163,184,.2);color:#fff}
.sez.chiusa .chev{transform:rotate(-90deg)}
.sez.chiusa .voce{display:none}
.side-tools{display:flex;justify-content:flex-end;gap:12px;margin:-4px 6px 4px;font-size:12px}
.side-tools a{color:#94a3b8;cursor:pointer}.side-tools a:hover{color:#e2e8f0}
#modo:hover{color:#fff;border-color:#64748b}
#modo.c{color:#fde68a;border-color:#a16207}
#bRis{background:transparent;color:#e2e8f0;border:1px solid #334155}
#bRis.on,#bRis:hover{background:#1e293b}
.parte{margin:18px 10px 6px;padding-top:12px;border-top:1px solid #334155;font-size:11px;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:#fbbf24}
.modo-side{margin:2px 4px 10px;padding:8px 10px;border-radius:10px;background:rgba(148,163,184,.1);font-size:12.5px;color:#cbd5e1}
.modo-side a{color:#93c5fd;cursor:pointer}
.landing{max-width:1040px;margin:0 auto}
.landing .intro{margin:6px 0 26px}
.landing h1{font-size:34px;margin:0 0 8px}
.landing .intro p{color:var(--mute);font-size:16px;margin:0;max-width:760px}
.scelte{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:16px}
.scelta{display:flex;gap:16px;align-items:flex-start;text-align:left;background:#fff;border:1px solid var(--line);border-radius:16px;padding:20px 22px;cursor:pointer;font:inherit;color:var(--ink);box-shadow:0 1px 2px rgba(15,23,42,.04);transition:border-color .15s,box-shadow .15s,transform .15s}
.scelta:hover{border-color:#93c5fd;box-shadow:0 8px 24px rgba(37,99,235,.1);transform:translateY(-1px)}
.scelta .ic{flex:none;width:52px;height:52px;border-radius:14px;display:grid;place-items:center;font-size:26px;background:#eff6ff}
.scelta.base .ic{background:#ecfdf5}.scelta.comp .ic{background:#fef3c7}.scelta.ris .ic{background:#f5f3ff}
.scelta h3{margin:0 0 4px;font-size:18px}
.scelta p{margin:0;color:var(--mute);font-size:14px}
.scelta .meta{margin-top:10px;font-size:12.5px;color:var(--mute);display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.scelta .meta .bar{width:120px;height:6px;background:#e2e8f0}
.scelta .meta .bar div{background:var(--acc)}
.cerca-ris{width:100%;font:inherit;font-size:16px;padding:10px 14px;border:1px solid var(--line);border-radius:10px;margin:6px 0 6px}
.gr-ris{margin-top:26px}
.gr-ris h2{display:flex;align-items:center;gap:8px;margin:0 0 10px}
.ris{display:flex;gap:12px;align-items:flex-start;padding:12px 14px;background:#fff;border:1px solid var(--line);border-radius:12px;margin-bottom:8px}
.ris .t{flex:none;font-size:11px;font-weight:700;color:var(--mute);background:#f1f5f9;border-radius:6px;padding:2px 7px;margin-top:2px;min-width:64px;text-align:center}
.ris a.l{font-weight:650}
.ris .nota{color:var(--mute);font-size:13.5px;margin-top:2px}
.ris .dove{margin-top:6px;display:flex;gap:6px;flex-wrap:wrap}
.ris .dove a{font-size:12px;background:#eef2ff;color:#3730a3;border-radius:999px;padding:2px 9px;cursor:pointer;text-decoration:none}
.ris .dove a.m{background:#f5f3ff;color:#6d28d9}
.pill.ioai{background:#fef3c7;color:#92400e}
/* --- schermi piccoli e touch --- */
#bNav{display:none;background:transparent;color:#e2e8f0;border:1px solid #334155;min-height:34px;padding:4px 10px;font-size:17px;line-height:1}
#navbg,.sideprog,#avvisoMob{display:none}
.navfondo{display:flex;gap:10px;margin-top:34px;padding-top:16px;border-top:1px solid var(--line)}
.navfondo a{display:flex;flex-direction:column;gap:2px;max-width:48%;padding:10px 14px;border:1px solid var(--line);border-radius:12px;background:#fff;cursor:pointer;color:var(--ink);font-weight:600;text-decoration:none}
.navfondo a small{color:var(--mute);font-size:12px}
.navfondo a.suc{margin-left:auto;text-align:right}
.navfondo a:hover{border-color:#93c5fd;text-decoration:none}
.tasti{display:none;gap:6px;padding:6px 8px;border-bottom:1px solid var(--line);background:#f1f5f9;overflow-x:auto;scrollbar-width:none}
.tasti::-webkit-scrollbar{display:none}
.tasti button{flex:none;min-height:38px;min-width:40px;padding:4px 10px;background:#fff;border:1px solid #cbd5e1;color:var(--ink);font:600 16px var(--mono);border-radius:7px;touch-action:manipulation}
.tasti button:active{background:#dbeafe}
.tasti button.tx{font:600 14px var(--sans)}
@supports (height:100dvh){html,body{height:100dvh}}
@media (pointer:coarse){
 .tasti{display:flex}
 .ed .bar2 .hint{display:none}
 .CodeMirror,textarea.fallback,select,input[type=number],input[type=search]{font-size:16px}
}
@media (max-width:860px){
 body,body.man{grid-template-columns:minmax(0,1fr);grid-template-rows:52px minmax(0,1fr)}
 #top{grid-column:1;gap:8px;padding:0 10px}
 #bNav{display:inline-flex;align-items:center}
 #top .brand{font-size:15px;white-space:nowrap;gap:8px}#top .brand i{width:22px;height:22px}
 #top .prog,#runtxt{display:none}
 #bTab{font-size:0;padding:6px 10px}#bTab::before{content:'↗';font-size:15px}
 #bMan{padding:4px 10px;white-space:nowrap}
 #side{position:fixed;top:52px;left:0;bottom:0;width:min(330px,88vw);z-index:45;transform:translateX(-105%);transition:transform .2s ease;box-shadow:6px 0 24px rgba(0,0,0,.3);padding-bottom:60px}
 body.nav #side{transform:none}
 body.nav #navbg{display:block;position:fixed;inset:52px 0 0 0;background:rgba(15,23,42,.45);z-index:44}
 .sideprog{display:block;padding:8px 12px 14px;font-size:13px;color:#cbd5e1}.sideprog .bar{margin-top:6px}
 .voce{padding-top:10px;padding-bottom:10px}.sez-h{padding:10px}
 #main{grid-column:1;grid-row:2;padding:16px 12px 70px}
 #manpanel{position:fixed;inset:52px 0 0 0;z-index:40}.grip,#manNew{display:none}
 h1{font-size:24px}h2{font-size:17px;margin-top:22px}
 .home-hero{padding:20px 18px}.home-hero h1{font-size:25px}.home-hero svg{display:none}
 .card{padding:14px}.consegna{padding:2px 14px 10px}.hintbox{padding:6px 12px 12px;max-height:none}
 .CodeMirror-scroll{max-height:none}.out pre{max-height:50vh}
 .ed .bar2{gap:6px;padding:8px}.ed .bar2 button{padding:7px 11px}
 .score .big{font-size:36px}
 #modal{padding:10px}#modal .box{max-height:92dvh}#modal .c{padding:14px}#modal .f{flex-wrap:wrap}#modal .f button{flex:1 1 auto}
 .navfondo a{max-width:none;flex:1 1 0}

}
@media (max-width:860px),(pointer:coarse){
 body.incorp #avvisoMob{display:flex;align-items:center;gap:10px;flex-wrap:wrap;background:#eff6ff;border:1px solid #bfdbfe;border-radius:12px;padding:10px 12px;margin:0 auto 14px;max-width:1100px;font-size:14px}
 #avvisoMob a{background:var(--acc);color:#fff;border-radius:8px;padding:7px 12px;text-decoration:none}
 #avvisoMob .sp{flex:1}
}
@media (max-width:640px){
 table.lib thead{display:none}
 table.lib,table.lib tbody,table.lib tr,table.lib td{display:block;width:100%}
 table.lib tr{border-bottom:1px solid var(--line);padding:8px 0}
 table.lib td{border:0;padding:3px 0;min-width:0!important}
 .hintbox table.lib tr{border-bottom-color:#fde68a}
 .cmd{flex-wrap:wrap}.cmd .lab{min-width:62px}
 .lista-voci .voce2{flex-wrap:wrap;gap:6px 10px}
}
@media (max-width:860px){#modo{display:none}#bRis{font-size:0;padding:6px 10px}#bRis::before{content:'🔗';font-size:15px}.landing h1{font-size:26px}.scelta{padding:16px}.scelta .ic{width:44px;height:44px;font-size:22px}}
@media (max-width:480px){#bMan{font-size:0;padding:4px 10px}#bMan::before{content:'📖';font-size:16px}#top .brand{font-size:0;gap:0}}
</style>
</head>
<body>
<header id="top">
  <button id="bNav" aria-label="Percorso" aria-expanded="false" title="Percorso">☰</button>
  <div class="brand" onclick="vai('home')" title="Home"><i></i>Palestra OIA</div>
  <button id="modo" title="Cambia percorso" aria-haspopup="menu" aria-expanded="false" style="display:none"></button>
  <div class="prog"><span id="progtxt">—</span><div class="bar"><div id="progbar" style="width:0"></div></div></div>
  <div class="sp"></div>
  <div id="timer" title="Simulazione a tempo in corso"></div>
  <button id="bRis" title="Risorse e fonti" onclick="vai('risorse')">🔗 Risorse</button>
  <button id="bMan" title="Apri o chiudi il manuale (Ctrl+M)">📖 Manuale</button>
  <button id="bFull" title="Schermo intero" style="display:none">⛶</button>
  <a id="bTab" href="#" target="_blank" rel="noopener" title="Apri la Palestra in una nuova scheda" style="display:none">↗ Nuova scheda</a>
  <div class="run"><span class="dot" id="dot"></span><span id="runtxt">Runtime pronto</span></div>
</header>
<div id="modoMenu" role="menu" aria-label="Scegli il percorso"></div>
<nav id="side" aria-label="Percorso"></nav><div id="navbg"></div>
<main id="main"><div id="avvisoMob"><span>📱 Su telefono e tablet la Palestra è più comoda in una scheda tutta sua.</span><span class="sp"></span><a id="avvisoLink" href="#" target="_blank" rel="noopener">↗ Apri a tutto schermo</a><button class="b-ghost" id="avvisoX" style="min-height:30px;padding:2px 8px" aria-label="Chiudi">✕</button></div><div class="wrap" id="view"><p style="color:#64748b">Carico la palestra…</p></div></main>
<aside id="manpanel" aria-label="Manuale di gara"><div class="grip" id="grip" title="Trascina per allargare"></div>
 <div class="mh"><b>📖 Manuale di gara</b><span class="sp"></span><a id="manNew" href="manuale" target="_blank" rel="noopener">↗ Nuova scheda</a><button class="b-ghost" id="manX" style="min-height:30px;padding:2px 10px" title="Chiudi">✕</button></div>
 <iframe id="manfr" title="Manuale di gara OIA"></iframe></aside>
<div id="modal" role="dialog" aria-modal="true"><div class="box"><div class="c" id="mbody"></div><div class="f" id="mfoot"></div></div></div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/codemirror.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/mode/python/python.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/addon/edit/matchbrackets.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/addon/edit/closebrackets.min.js"></script>
<script>
{
// le sezioni sono numerate 0–7; i prerequisiti hanno n = 'P'
const nomeSez = n => n === 'P' ? 'Prerequisiti' : `Sezione ${n}`;
const TIPI = {esercizio:['ESERCIZIO','p-ese'], gara:['GARA','p-gara'], quiz:['QUIZ','p-quiz'], lab:['LAB','p-sez'], checklist:['CHECKLIST','p-sez'], simulazione:['SIMULAZIONE','p-gara']};
let S = null, cur = 'home', ed = null, job = null, salvaT = null, simT = null;
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function get(p){ const r = await fetch(p, {cache:'no-store'}); return r.json(); }
async function post(p, b){ const r = await fetch(p, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(b)}); return r.json(); }
const voce = id => S.voci.find(v => v.id === id);
const fatto = id => !!(S.progressi[id] && S.progressi[id].ok);
const punti = id => S.progressi[id] && S.progressi[id].punteggio != null ? S.progressi[id].punteggio : null;
let percorso = 'base';
try { if (localStorage.getItem('oia_percorso') === 'completo') percorso = 'completo'; } catch(e){}
function impostaPercorso(p){ percorso = p; try { localStorage.setItem('oia_percorso', p); } catch(e){} }
const sezioniVisibili = () => S.sezioni.filter(s => percorso === 'completo' || s.percorso !== 'completo');
const sezDi = v => S.sezioni.find(x => x.n === v.sez);
const inPercorso = v => { const s = sezDi(v); return !s || percorso === 'completo' || s.percorso !== 'completo'; };
const contate = () => S.voci.filter(v => v.tipo !== 'lab' && inPercorso(v));
const NOMI_PERCORSO = {base: 'Percorso base', completo: 'Percorso completo'};

function topbar(){
  const tot = contate().length, f = contate().filter(v => fatto(v.id)).length;
  $('#progtxt').textContent = `${f}/${tot} completate`;
  $('#progbar').style.width = (100 * f / tot) + '%';
}
function side(){
  const tot = contate().length, nf = contate().filter(v => fatto(v.id)).length;
  let h = `<div class="sideprog">${nf}/${tot} attività completate<div class="bar"><div style="width:${100*nf/tot}%"></div></div></div>`
        + `<div class="voce ${cur==='LAB'?'attiva':''}" style="padding-left:12px" onclick="vai('LAB')"><span class="st" style="border-color:#60a5fa"></span>Laboratorio libero<span class="tp">LAB</span></div>`
        + `<div class="voce" style="padding-left:12px" onclick="manuale('')"><span class="st" style="border-color:#a78bfa"></span>Manuale di gara<span class="tp">📖</span></div>`
        + `<div class="voce" style="padding-left:12px" onclick="vai('risorse')"><span class="st" style="border-color:#c4b5fd"></span>Risorse e fonti<span class="tp">🔗</span></div>`;
  h = `<div class="modo-side"><b>${NOMI_PERCORSO[percorso]}</b> · <a onclick="cambiaPercorso()">${percorso === 'base' ? 'passa al completo' : 'torna al base'}</a></div>` + h;
  h += `<div class="side-tools"><a onclick="tutteSez(true)">Espandi tutte</a><a onclick="tutteSez(false)">Comprimi tutte</a></div>`;
  let parte2 = false;
  for (const s of sezioniVisibili()){
    if (s.percorso === 'completo' && !parte2){ parte2 = true; h += '<div class="parte">Parte 2 · Programma internazionale (IOAI)</div>'; }
    const vs = S.voci.filter(v => v.sez === s.n), f = vs.filter(v => fatto(v.id)).length;
    const aperta = sezAperta(s, vs);
    h += `<div class="sez${aperta ? '' : ' chiusa'}" data-n="${s.n}"><div class="sez-h ${cur==='sez'+s.n?'attiva':''}" onclick="vai('sez${s.n}')"><button class="chev" onclick="event.stopPropagation(); giraSez('${s.n}')" aria-expanded="${aperta}" title="${aperta ? 'Comprimi' : 'Espandi'}">▾</button><span class="n">${s.n}</span><span>${esc(s.titolo)}</span><span class="mini">${f}/${vs.length}</span></div>`;
    for (const v of vs){
      const p = punti(v.id), t = TIPI[v.tipo];
      h += `<div class="voce ${fatto(v.id)?'fatto':''} ${cur===v.id?'attiva':''}" onclick="vai('${v.id}')"><span class="st"></span><span>${esc(v.titolo)}</span><span class="tp ${v.tipo==='gara'?'g':''}">${p!=null?p:t[0]}</span></div>`;
    }
    h += '</div>';
  }
  $('#side').innerHTML = h;
}
// sezioni del menu laterale: aperte o chiuse (la scelta resta salvata); quella in cui ti trovi si apre da sola
let statoSez = {};
try { statoSez = JSON.parse(localStorage.getItem('oia_sez') || '{}'); } catch(e){}
const salvaSez = () => { try { localStorage.setItem('oia_sez', JSON.stringify(statoSez)); } catch(e){} };
function sezAperta(s, vs){ const k = String(s.n); if (k in statoSez) return statoSez[k]; return cur === 'sez' + s.n || vs.some(v => v.id === cur); }
window.giraSez = function(n){
  const el = document.querySelector(`#side .sez[data-n="${n}"]`); if (!el) return;
  const aperta = el.classList.toggle('chiusa') === false;
  statoSez[n] = aperta; salvaSez();
  const b = el.querySelector('.chev'); b.setAttribute('aria-expanded', aperta); b.title = aperta ? 'Comprimi' : 'Espandi';
};
window.tutteSez = function(aperte){ for (const s of S.sezioni) statoSez[String(s.n)] = aperte; salvaSez(); side(); };
// cambio di percorso: resta sulla pagina se esiste anche nel nuovo percorso
window.scegliPercorso = function(p){
  menuModo(false);
  impostaPercorso(p);
  const pag = cur === 'base' || cur === 'completa';
  const s = /^sez/.test(cur) ? S.sezioni.find(x => 'sez' + x.n === cur) : (voce(cur) ? sezDi(voce(cur)) : null);
  if (pag || (p === 'base' && s && s.percorso === 'completo')) vai(p === 'base' ? 'base' : 'completa');
  else mostra();
};
window.cambiaPercorso = function(){ scegliPercorso(percorso === 'base' ? 'completo' : 'base'); };
function menuModo(on){
  const m = $('#modoMenu'), b = $('#modo');
  if (on){
    const voci = [['base', 'Percorso base', 'Prerequisiti e Parte 1: le prove OIA'], ['completo', 'Percorso completo', 'Anche la Parte 2: il programma internazionale (IOAI)']];
    m.innerHTML = voci.map(([k, t, d]) => `<button role="menuitemradio" aria-checked="${percorso === k}" onclick="scegliPercorso('${k}')"><span class="ck">${percorso === k ? '✓' : ''}</span><span><b>${t}</b><small>${d}</small></span></button>`).join('')
      + `<hr><button role="menuitem" onclick="menuModo(false); vai('home')"><span class="ck">⌂</span><span><b>Torna alla home</b><small>Manuale, risorse, scelta del percorso</small></span></button>`;
    const r = b.getBoundingClientRect();
    m.style.top = (r.bottom + 6) + 'px'; m.style.left = Math.max(8, Math.min(r.left, innerWidth - 300)) + 'px';
  }
  m.classList.toggle('on', on); b.setAttribute('aria-expanded', on);
  if (on) m.querySelector('button').focus();
}
window.menuModo = menuModo;
$('#modo').onclick = e => { e.stopPropagation(); menuModo(!$('#modoMenu').classList.contains('on')); };
document.addEventListener('click', e => { if (!e.target.closest('#modoMenu')) menuModo(false); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') menuModo(false); });
addEventListener('resize', () => menuModo(false));
window.vai = function(id){ if (location.hash !== '#'+id) location.hash = id; else mostra(); };
const mqMob = matchMedia('(max-width:860px)');
function menu(on){ document.body.classList.toggle('nav', on); $('#bNav').setAttribute('aria-expanded', on);
  if (on){ const a = $('#side .attiva'); if (a) a.scrollIntoView({block:'center'}); } }
$('#bNav').onclick = () => menu(!document.body.classList.contains('nav'));
$('#navbg').onclick = () => menu(false);
let prima = null;
const PAGINE = ['home', 'base', 'completa', 'risorse', 'manuale'];
function mostra(){
  cur = (location.hash || '#home').slice(1) || 'home';
  const isSez = /^sez(\d+|P)$/.test(cur) && S.sezioni.find(s => 'sez'+s.n === cur);
  if (!PAGINE.includes(cur) && !isSez && !voce(cur)) cur = 'home';
  if (cur === 'base') impostaPercorso('base');
  if (cur === 'completa') impostaPercorso('completo');
  // una sezione o un'attività del percorso completo porta nel percorso completo
  const sDest = isSez ? isSez : (voce(cur) ? sezDi(voce(cur)) : null);
  if (sDest && sDest.percorso === 'completo') impostaPercorso('completo');
  if (sDest && prima !== null && cur !== prima && statoSez[String(sDest.n)] === false){ statoSez[String(sDest.n)] = true; salvaSez(); }   // aprendo un'attività la sua sezione si apre
  const solo = ['home', 'risorse', 'manuale'].includes(cur);
  document.body.classList.toggle('solo', solo);
  if (cur !== 'manuale' && document.body.classList.contains('manfull')){ document.body.classList.remove('manfull'); chiudiManuale(); }
  menu(false); if (mqMob.matches && document.body.classList.contains('man') && cur !== 'manuale') chiudiManuale();
  if (cur !== prima){ $('#main').scrollTop = 0; prima = cur; }
  $('#modo').style.display = solo ? 'none' : ''; $('#modo').textContent = NOMI_PERCORSO[percorso] + ' ▾'; $('#modo').classList.toggle('c', percorso === 'completo');
  $('#bRis').classList.toggle('on', cur === 'risorse');
  side(); topbar(); ed = null;
  if (cur === 'home') return landing();
  if (cur === 'risorse') return risorse();
  if (cur === 'manuale'){ landing(); document.body.classList.add('manfull'); return manuale(''); }
  if (cur === 'base' || cur === 'completa') return home();
  if (/^sez(\d+|P)$/.test(cur)) sezione(cur === 'sezP' ? 'P' : +cur.slice(3));
  else { const v = voce(cur);
    if (v.tipo === 'quiz') quiz(v); else if (v.tipo === 'checklist') checklist(v); else if (v.tipo === 'simulazione') simulazione(v); else lavoro(v); }
  $('#view').insertAdjacentHTML('beforeend', navFondo());
}
// percorso lineare per i pulsanti « precedente / successivo » in fondo alla pagina
function navFondo(){
  const L = [];
  for (const s of sezioniVisibili()){ L.push(['sez'+s.n, s.n === 'P' ? s.titolo : `Sezione ${s.n} · ${s.titolo}`]); for (const v of S.voci.filter(v => v.sez === s.n)) L.push([v.id, v.titolo]); }
  const i = L.findIndex(x => x[0] === cur); if (i < 0) return '';
  const p = L[i-1], n = L[i+1];
  return `<nav class="navfondo" aria-label="Attività vicine">${p?`<a onclick="vai('${p[0]}')"><small>◀ Precedente</small>${esc(p[1])}</a>`:''}${n?`<a class="suc" onclick="vai('${n[0]}')"><small>Successivo ▶</small>${esc(n[1])}</a>`:''}</nav>`;
}
function home(){
  const comp = percorso === 'completo';
  let parte2 = false;
  const cards = sezioniVisibili().map(s => {
    const sep = s.percorso === 'completo' && !parte2 ? (parte2 = true, '<div class="parte" style="grid-column:1/-1;color:var(--amber);border-color:var(--line);margin:10px 0 0">Parte 2 · Programma internazionale (IOAI)</div>') : ''; const vs = S.voci.filter(v => v.sez === s.n), f = vs.filter(v => fatto(v.id)).length;
    return sep + `<div class="card sezcard" onclick="vai('sez${s.n}')"><div class="n">${nomeSez(s.n).toUpperCase()}${s.prove?' · '+esc(s.prove):''}</div><div style="font-weight:700;margin:4px 0 10px">${esc(s.titolo)}</div><div class="bar" style="background:#e2e8f0"><div style="width:${100*f/vs.length}%;background:var(--acc)"></div></div><div style="font-size:12.5px;color:var(--mute);margin-top:6px">${f}/${vs.length} attività</div></div>`; }).join('');
  const nComp = S.sezioni.filter(s => s.percorso === 'completo').length;
  $('#view').innerHTML = `<div class="home-hero"><h1>${comp ? 'Percorso completo: verso le Olimpiadi Internazionali' : 'Percorso base: allenati per le OIA'}</h1>
  <p>${comp ? `Tutto il percorso base più ${nComp} sezioni sugli argomenti del programma internazionale (IOAI): valutazione e regolarizzazione, reti neurali dalle basi, Transformer, visione avanzata, reinforcement learning, strumenti.` : "I prerequisiti e 8 sezioni costruite sui problemi dell'edizione 2025–26, dalla selezione territoriale alla finale."} Studi sul manuale e sulle fonti, scrivi il codice qui, lo esegui ${S.colab?'su Colab':'sul tuo computer'} e ricevi subito verifiche e punteggi.</p>
  <div style="margin-top:18px;display:flex;gap:10px;flex-wrap:wrap">${comp ? `<button class="b-pri" onclick="vai('sez8')">Vai alla Parte 2 (sezione 8)</button><button class="b-sec" onclick="vai('sez0')">Ripassa dalla sezione 0</button>` : `<button class="b-pri" onclick="vai('sez0')">Inizia dalla sezione 0</button><button class="b-sec" onclick="vai('sezP')">Parti dalle basi: Python 101</button>`}<button class="b-sec" onclick="vai('LAB')">Apri il laboratorio</button></div>
  <svg width="260" height="200" viewBox="0 0 260 200" aria-hidden="true"><g fill="none" stroke="#93c5fd" stroke-width="2" opacity=".55">${[0,1,2,3].map(i=>`<circle cx="${60+i*55}" cy="${60+(i%2)*60}" r="14" fill="#1e3a8a"/>`).join('')}<path d="M74 60 L101 120 M129 120 L156 60 M184 60 L211 120"/></g><circle cx="211" cy="120" r="14" fill="#f59e0b"/></svg></div>
  <div class="regole">
   <div class="card"><b>Prova prima da solo</b>Le soluzioni ci sono, ma in gara no. Aprile solo dopo averci provato davvero.</div>
   <div class="card"><b>Niente IA generativa</b>Il regolamento 2025–26 la vietava e la gara era sorvegliata: allenati a farcela con il manuale e la documentazione.</div>
   <div class="card"><b>Codice condiviso</b>Le funzioni scritte negli esercizi si possono usare nelle gare, come in un notebook. Codice e progressi si salvano da soli.</div>
   <div class="card"><b>Scorciatoie</b><code>Ctrl/⌘+Invio</code> esegue, <code>Maiusc+Invio</code> verifica o consegna, <code>Ctrl/⌘+M</code> apre il manuale.</div>
  </div>
  <h2>Il percorso</h2><div class="grid">${cards}</div>
  <h2>Lavorare anche sul tuo computer</h2>
  <div class="card"><p style="margin-top:0">Tutto quello che usi qui funziona anche sul tuo PC (come nelle macchine della finale). Installi Python da python.org, poi dal terminale, una volta sola:</p>
  <div class="cmd big"><code>python3 -m pip install numpy pandas scikit-learn scipy pillow matplotlib</code><button class="cp" data-c="python3 -m pip install numpy pandas scikit-learn scipy pillow matplotlib">Copia</button></div>
  <p class="mini2">PyTorch (sezione 4) è più pesante: <code>python3 -m pip install torch torchvision</code>, oppure il comando che pytorch.org propone per il tuo sistema.</p>
  ${comp ? `<p class="mini2">Per gli esempi del manuale sul percorso completo (Hugging Face, LoRA, reinforcement learning): <code>python3 -m pip install transformers peft gymnasium umap-learn</code>. Gli esercizi della Palestra usano solo NumPy, scikit-learn e PyTorch.</p>` : ''}
  ${tabLibrerie(Object.keys(S.librerie || {}).map(k => [k, ({numpy:'array e calcoli: tutte le prove', pandas:'tabelle e file CSV', 'scikit-learn':'modelli di machine learning', scipy:'statistica, grafi, ottimizzazione', pillow:'leggere e salvare immagini', matplotlib:'grafici', torch:'reti neurali (sezione 4)'})[k] || '']), 'Le librerie una per una')}</div>
  <p style="color:var(--mute);font-size:13px;margin-top:22px">Le gare sono simulazioni con dati sintetici che riproducono la struttura dei problemi ufficiali. Progressi e codice: <code>${esc(S.cartella)}</code></p>`;
}
function landing(){
  const conta = p => { const vs = S.voci.filter(v => v.tipo !== 'lab' && (p === 'completo' || (sezDi(v) || {}).percorso !== 'completo')); return [vs.filter(v => fatto(v.id)).length, vs.length]; };
  const [fb, tb] = conta('base'), [fc, tc] = conta('completo');
  const nRis = (S.risorse || []).reduce((a, g) => a + g.voci.length, 0);
  const meta = (f, t) => `<div class="meta"><div class="bar"><div style="width:${100 * f / t}%"></div></div>${f}/${t} attività completate</div>`;
  $('#view').innerHTML = `<div class="landing"><div class="intro"><h1>Olimpiadi di Intelligenza Artificiale</h1>
   <p>Manuale, fonti e allenamento in un solo posto. Scegli cosa ti serve adesso: puoi cambiare in qualsiasi momento dalla barra in alto.</p></div>
   <div class="scelte">
    <button class="scelta man" onclick="vai('manuale')"><span class="ic">📖</span><span><h3>Manuale di gara</h3><p>Un unico manuale completo: Python, le librerie e tutti gli argomenti dei due percorsi, con esempi provati. Si consulta anche offline, come in gara.</p></span></button>
    <button class="scelta ris" onclick="vai('risorse')"><span class="ic">🔗</span><span><h3>Risorse e fonti</h3><p>Corsi, documentazione, testi di gara e archivi di prove nazionali e internazionali: tutte le fonti citate nel manuale e nella Palestra (${nRis}).</p></span></button>
    <button class="scelta base" onclick="vai('base')"><span class="ic">🏋️</span><span><h3>Palestra · Percorso base</h3><p>Verso le OIA: prerequisiti (Python 101 e Colab) e 8 sezioni costruite sui problemi dell'edizione 2025–26, dalla selezione territoriale alla finale.</p>${meta(fb, tb)}</span></button>
    <button class="scelta comp" onclick="vai('completa')"><span class="ic">🌍</span><span><h3>Palestra · Percorso completo</h3><p>Verso le Olimpiadi Internazionali (IOAI): il percorso base più valutazione dei modelli, reti neurali dalle basi, Transformer, visione avanzata, reinforcement learning e strumenti.</p>${meta(fc, tc)}</span></button>
   </div>
   <p style="color:var(--mute);font-size:13px;margin-top:22px">Il codice gira ${S.colab ? 'sul runtime di Colab' : 'sul tuo computer'}. Codice e progressi si salvano da soli in <code>${esc(S.cartella)}</code>; i due percorsi condividono gli stessi esercizi.</p></div>`;
}
function risorse(){
  const gruppi = S.risorse || [];
  const dove = d => d.tipo === 'sez' ? `<a onclick="vai('${d.id}')">${esc(d.etichetta)}</a>` : `<a class="m" onclick="manuale('${d.id}')">${esc(d.etichetta)}</a>`;
  const voce = r => `<div class="ris" data-q="${esc((r.titolo + ' ' + r.nota + ' ' + r.tipo + ' ' + r.url).toLowerCase())}"><span class="t">${esc(r.tipo)}</span><div style="min-width:0"><a class="l" href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.titolo)} ↗</a>${r.nota ? `<div class="nota">${r.nota}</div>` : ''}${r.dove.length ? `<div class="dove">${r.dove.map(dove).join('')}</div>` : ''}</div></div>`;
  $('#view').innerHTML = `<div class="landing"><div class="kick"><span class="pill p-sez">RISORSE</span></div><h1>Risorse e fonti</h1>
   <p class="desc">Tutte le fonti citate nel manuale e nella Palestra, divise per argomento, più i testi di gara, gli archivi di prove e i corsi consigliati dalle Olimpiadi Internazionali (IOAI). Le etichette sotto ogni voce dicono dove è citata: toccale per andarci.</p>
   <input class="cerca-ris" id="qris" type="search" placeholder="Cerca tra ${gruppi.reduce((a, g) => a + g.voci.length, 0)} risorse…" title="Cerca per titolo, argomento o sito" autocomplete="off">
   <div id="lris">${gruppi.map(g => `<section class="gr-ris"><h2>${esc(g.gruppo)}${g.voci.some(r => r.percorso === 'completo') ? '<span class="pill ioai">percorso completo</span>' : ''}</h2>${g.voci.map(voce).join('')}</section>`).join('')}</div>
   <p id="nris" style="display:none;color:var(--mute)">Nessuna risorsa trovata.</p></div>`;
  $('#qris').addEventListener('input', e => {
    const q = e.target.value.trim().toLowerCase(); let n = 0;
    document.querySelectorAll('#lris .gr-ris').forEach(sez => {
      let vis = 0;
      sez.querySelectorAll('.ris').forEach(x => { const ok = !q || x.dataset.q.includes(q); x.style.display = ok ? '' : 'none'; vis += ok; });
      sez.style.display = vis ? '' : 'none'; n += vis;
    });
    $('#nris').style.display = n ? 'none' : '';
  });
}
function sezione(n){
  const s = S.sezioni.find(x => x.n === n), vs = S.voci.filter(v => v.sez === n);
  $('#view').innerHTML = `<div class="kick"><span class="pill p-sez">${nomeSez(n).toUpperCase()}</span>${s.prove?`<span class="pill p-gara">${esc(s.prove)}</span>`:''}</div>
  <h1>${esc(s.titolo)}</h1>${nelManuale(s.manuale)}<p class="desc">${s.perche}</p>
  <h2>Alla fine della sezione sai…</h2><div class="card"><ul class="ob">${s.obiettivi.map(o => `<li>${o}</li>`).join('')}</ul></div>
  <h2>Studia qui</h2><div class="grid">${s.fonti.map(f => `<div class="fonte"><span class="t">${esc(f[0])}</span><div><a href="${esc(f[2])}" target="_blank" rel="noopener">${esc(f[1])} ↗</a><div class="nota">${f[3]}</div></div></div>`).join('')}</div>
  <h2>Mettiti alla prova</h2><div class="lista-voci">${vs.map(v => `<div class="voce2" onclick="vai('${v.id}')"><span class="pill ${TIPI[v.tipo][1]}">${TIPI[v.tipo][0]}</span><b>${esc(v.titolo)}</b><span class="sc">${fatto(v.id)?'✔ ':''}${punti(v.id)!=null?punti(v.id)+' pt':''}</span></div>`).join('')}</div>`;
}
function nelManuale(ancore){
  if (!ancore || !ancore.length) return '';
  return `<div class="nelman"><span>Nel manuale:</span>${ancore.map(a => `<a onclick="manuale('${a}')">📖 ${esc((S.titoli_manuale||{})[a] || a)}</a>`).join('')}</div>`;
}
window.manuale = function(ancora){
  const fr = $('#manfr'); menu(false);
  document.body.classList.add('man'); $('#bMan').classList.add('on');
  const dest = 'manuale' + (ancora ? '#' + ancora : '');
  try {
    if (fr.getAttribute('src') && fr.contentWindow && fr.contentWindow.location.pathname.endsWith('manuale')){
      if (ancora){ const el = fr.contentDocument.getElementById(ancora); if (el) el.scrollIntoView(); fr.contentWindow.history.replaceState(null, '', '#' + ancora); }
    } else fr.setAttribute('src', dest);
  } catch(e){ fr.setAttribute('src', dest); }
  $('#manNew').setAttribute('href', dest);
  setTimeout(() => ed && ed.refresh && ed.refresh(), 50);
};
function chiudiManuale(){ if (document.body.classList.contains('manfull') && cur === 'manuale'){ document.body.classList.remove('manfull'); document.body.classList.remove('man'); $('#bMan').classList.remove('on'); return vai('home'); }
  document.body.classList.remove('man'); $('#bMan').classList.remove('on'); setTimeout(() => ed && ed.refresh && ed.refresh(), 50); }
$('#bMan').onclick = () => document.body.classList.contains('man') ? chiudiManuale() : manuale('');
$('#manX').onclick = chiudiManuale;
const tastoManuale = e => { if ((e.ctrlKey || e.metaKey) && (e.key === 'm' || e.key === 'M')){ e.preventDefault(); $('#bMan').click(); } };
document.addEventListener('keydown', tastoManuale);
$('#manfr').addEventListener('load', () => { try { $('#manfr').contentDocument.addEventListener('keydown', tastoManuale); } catch(e){} });
try { const w = localStorage.getItem('oia_mw'); if (w) document.body.style.setProperty('--mw', w); } catch(e){}
$('#grip').addEventListener('pointerdown', e => {
  e.preventDefault(); const g = $('#grip'); g.classList.add('on'); document.body.classList.add('trascino');
  const muovi = ev => { const w = Math.min(Math.max(window.innerWidth - ev.clientX, 320), window.innerWidth * 0.7); document.body.style.setProperty('--mw', w + 'px'); };
  const fine = () => { g.classList.remove('on'); document.body.classList.remove('trascino'); removeEventListener('pointermove', muovi); removeEventListener('pointerup', fine);
    try { localStorage.setItem('oia_mw', getComputedStyle(document.body).getPropertyValue('--mw')); } catch(e){} ed && ed.refresh && ed.refresh(); };
  addEventListener('pointermove', muovi); addEventListener('pointerup', fine);
});
function testata(v){
  const s = S.sezioni.find(x => x.n === v.sez);
  return nelManualeDopo(`<div class="kick"><span class="pill ${TIPI[v.tipo][1]}">${TIPI[v.tipo][0]} ${v.id!=='LAB'?esc(v.id):''}</span>${s?`<a onclick="vai('sez${s.n}')" style="cursor:pointer;font-weight:600">${s.n === 'P' ? esc(s.titolo) : `Sezione ${s.n} · ${esc(s.titolo)}`}</a>`:''}${fatto(v.id)?'<span class="pill" style="background:#d1fae5;color:#065f46">✔ completato</span>':''}</div><h1>${esc(v.titolo)}</h1>`, v);
}
function nelManualeDopo(h, v){ return h + nelManuale(v.manuale); }
function tabLibrerie(lista, titolo){
  if (!lista || !lista.length) return '';
  const L = S.librerie || {};
  const righe = lista.map(([pip, uso]) => { const l = L[pip] || {nome: pip, importa: pip, nota: '', versione: null};
    const stato = l.versione ? `<span class="ok-l">✔ installata (${esc(l.versione)})</span>` : `<span class="ko-l">✘ non installata</span>`;
    return `<tr><td><b>${esc(l.nome)}</b><div class="mini2"><code>import ${esc(l.importa)}</code></div>${l.nota?`<div class="mini2">${l.nota}</div>`:''}</td><td>${uso}</td>
      <td style="min-width:360px"><div class="cmd"><span class="lab">Terminale</span><code>python3 -m pip install ${esc(pip)}</code><button class="cp" data-c="python3 -m pip install ${esc(pip)}">Copia</button></div>
          <div class="cmd"><span class="lab">Notebook</span><code>%pip install ${esc(pip)}</code><button class="cp" data-c="%pip install ${esc(pip)}">Copia</button></div></td>
      <td>${stato}</td></tr>`; }).join('');
  return `<div class="blk"><h3>${titolo || 'Librerie che servono'}</h3><div class="tw2"><table class="lib"><thead><tr><th>Libreria</th><th>Per cosa</th><th>Come installarla</th><th>Qui</th></tr></thead><tbody>${righe}</tbody></table></div>
    <p class="mini2">In Colab sono già installate. Sul tuo PC si installano una volta sola dal terminale; su Windows scrivi <code>py</code> al posto di <code>python3</code>. Nel notebook usa <code>%pip</code>: installa nell'ambiente giusto. Per controllare: <code>import nome; print(nome.__version__)</code>.</p></div>`;
}
function consegnaBox(v){
  if (!v.dati && !v.output) return '';
  return `<div class="consegna"><div class="ig">${v.dati?`<div class="blk"><h3>📂 I dati</h3>${v.dati}</div>`:''}${v.output?`<div class="blk"><h3>🎯 Cosa devi produrre</h3>${v.output}</div>`:''}</div></div>`;
}
function hintBox(v){
  return `<div class="hintbox" id="hintbox" hidden><div class="hh"><b>💡 Hint</b><span class="sp"></span><button class="b-ghost" id="hintX" style="min-height:28px;padding:2px 10px">✕ Chiudi</button></div>
   ${v.ragionamento?`<div class="blk"><h3>🧠 Ragionamento</h3>${v.ragionamento}</div>`:''}
   ${v.passi?`<div class="blk"><h3>🪜 Come procedere</h3><ol class="passi">${v.passi.map(x => `<li>${x}</li>`).join('')}</ol></div>`:''}
   ${v.librerie && !v.librerie.length ? '<div class="blk"><h3>📦 Librerie che servono</h3><p>Nessuna: basta Python.</p></div>' : tabLibrerie(v.librerie, '📦 Librerie che servono')}
  </div>`;
}
const hintAperti = new Set();
document.addEventListener('click', e => { const b = e.target.closest('button.cp'); if (!b) return;
  const t = b.dataset.c, ok = () => { b.textContent = 'Copiato ✓'; setTimeout(() => b.textContent = 'Copia', 1200); };
  const fb = () => { const ta = document.createElement('textarea'); ta.value = t; document.body.appendChild(ta); ta.select(); try { document.execCommand('copy'); ok(); } catch(_){} ta.remove(); };
  if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(t).then(ok, fb); else fb(); });
function lavoro(v){
  const codice = S.codice[v.id] != null ? S.codice[v.id] : v.starter;
  const az = v.tipo === 'gara' ? `<button class="b-gara" id="bver">🏁 Consegna</button>` : v.tipo === 'esercizio' ? `<button class="b-ok" id="bver">✅ Verifica</button>` : '';
  const haHint = !!(v.passi || v.ragionamento || v.librerie);
  const p = punti(v.id);
  $('#view').innerHTML = testata(v) + `<p class="desc">${v.testo}</p>${v.tipo==='gara'&&p!=null?`<p style="color:var(--mute)">Migliore finora: <b>${p}</b> / 100</p>`:''}${consegnaBox(v)}
  <div class="ws"><div class="ed"><div class="bar2"><button class="b-pri" id="brun">▶️ Esegui</button>${az}<button class="b-stop" id="bstop" style="display:none">⏹️ Ferma</button>
  <span class="hint" id="hint">Ctrl/⌘+Invio esegue${az?' · Maiusc+Invio '+(v.tipo==='gara'?'consegna':'verifica'):''}</span><span class="sp"></span>
  ${haHint?`<button class="b-ghost" id="bhint" aria-expanded="false">💡 Hint</button>`:''}${v.tipo!=='lab'?`<button class="b-ghost" id="bsol">🔑 Soluzione</button>`:''}<button class="b-ghost" id="breset">↩️ Ripristina</button></div>${haHint?hintBox(v):''}${TASTI}<div id="edbox"></div></div>
  <div class="out"><div class="h"><span>Output</span><span class="sp" style="flex:1"></span><span id="tempo"></span><button class="b-ghost" style="min-height:28px;padding:2px 8px" onclick="document.getElementById('console').textContent=''">pulisci</button></div><pre id="console"></pre></div>
  <div id="esito"></div></div>`;
  const box = $('#edbox');
  if (window.CodeMirror){
    ed = CodeMirror(box, {value: codice, mode:'python', lineNumbers:true, lineWrapping: mqMob.matches, indentUnit:4, tabSize:4, matchBrackets:true, autoCloseBrackets:true, viewportMargin:Infinity,
      extraKeys:{'Tab': cm => cm.somethingSelected() ? cm.indentSelection('add') : cm.replaceSelection('    '), 'Shift-Tab': cm => cm.indentSelection('subtract'),
        'Ctrl-Enter': () => esegui('esegui'), 'Cmd-Enter': () => esegui('esegui'), 'Shift-Enter': () => az && esegui(v.tipo==='gara'?'gara':'verifica')}});
    ed.on('change', () => salva(v.id));
  } else {
    box.innerHTML = '<textarea class="fallback" spellcheck="false"></textarea>';
    const ta = box.firstChild; ta.value = codice;
    ta.addEventListener('keydown', e => {
      if (e.key === 'Tab'){ e.preventDefault(); const a = ta.selectionStart; ta.setRangeText('    ', a, ta.selectionEnd, 'end'); salva(v.id); }
      else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)){ e.preventDefault(); esegui('esegui'); }
      else if (e.key === 'Enter' && e.shiftKey && az){ e.preventDefault(); esegui(v.tipo==='gara'?'gara':'verifica'); }
    });
    ta.addEventListener('input', () => salva(v.id));
    ed = {getValue: () => ta.value, setValue: x => { ta.value = x; }};
  }
  tastiera(v.id);
  $('#brun').onclick = () => esegui('esegui');
  if ($('#bver')) $('#bver').onclick = () => esegui(v.tipo === 'gara' ? 'gara' : 'verifica');
  $('#bstop').onclick = () => job && post('ferma', {job});
  $('#breset').onclick = () => conferma('Ripristinare il codice iniziale?', 'Il tuo codice di questa attività verrà sostituito dallo scheletro di partenza.', 'Ripristina', () => { ed.setValue(v.starter); salva(v.id); });
  if ($('#bsol')) $('#bsol').onclick = () => conferma('Vuoi vedere la soluzione?', 'In gara non avrai aiuti: aprila solo dopo averci provato davvero. Il tuo codice non viene toccato finché non scegli di copiarla.', 'Mostra la soluzione', apriSoluzione);
  if (haHint){
    const mostraHint = (on, scorri) => { $('#hintbox').hidden = !on; $('#bhint').classList.toggle('on', on); $('#bhint').setAttribute('aria-expanded', on);
      on ? hintAperti.add(v.id) : hintAperti.delete(v.id); if (on && scorri) $('#hintbox').scrollIntoView({block:'nearest', behavior:'smooth'}); };
    $('#bhint').onclick = () => mostraHint($('#hintbox').hidden, true);
    $('#hintX').onclick = () => mostraHint(false);
    if (hintAperti.has(v.id)) mostraHint(true, false);
  }
  if (job) occupato(true);
}
// riga di tasti per telefoni e tablet: Tab e simboli che sulle tastiere touch sono scomodi
const TASTI = '<div class="tasti" id="tasti" aria-label="Tasti per il codice">' + [['tab','Tab','Rientra (Tab)'],['untab','⇧Tab','Togli rientro (Maiusc+Tab)'],
  ['(','('],[')',')'],['[','['],[']',']'],[':',':'],['=','='],["'","'"],['"','"'],['#','#'],['.','.'],[',',','],['_','_'],
  ['+','+'],['-','-'],['*','*'],['/','/'],['<','<'],['>','>'],['{','{'],['}','}'],['undo','↶','Annulla'],['redo','↷','Ripeti']]
  .map(([k, t, tit]) => `<button type="button"${tit?' class="tx"':''} data-k="${esc(k)}"${tit?` title="${tit}" aria-label="${tit}"`:''}>${esc(t)}</button>`).join('') + '</div>';
function tastiera(id){
  const t = $('#tasti'); if (!t) return;
  t.addEventListener('mousedown', e => { if (e.target.closest('button')) e.preventDefault(); });  // l'editor tiene il focus e la tastiera resta aperta
  t.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b || !ed) return; const k = b.dataset.k;
    if (ed.replaceSelection){
      if (k === 'tab') ed.somethingSelected() ? ed.indentSelection('add') : ed.replaceSelection('    ');
      else if (k === 'untab') ed.indentSelection('subtract');
      else if (k === 'undo') ed.undo(); else if (k === 'redo') ed.redo();
      else ed.replaceSelection(k);
      ed.focus();
    } else {
      const ta = $('#edbox textarea'); ta.focus();
      if (k === 'undo' || k === 'redo') document.execCommand(k);
      else if (k === 'untab'){ const a = ta.value.lastIndexOf('\n', ta.selectionStart - 1) + 1, m = ta.value.slice(a).match(/^ {1,4}/);
        if (m) ta.setRangeText('', a, a + m[0].length, 'preserve'); }
      else ta.setRangeText(k === 'tab' ? '    ' : k, ta.selectionStart, ta.selectionEnd, 'end');
      salva(id);
    }
  });
}
mqMob.addEventListener && mqMob.addEventListener('change', () => ed && ed.setOption && ed.setOption('lineWrapping', mqMob.matches));
function salva(id){ S.codice[id] = ed.getValue(); clearTimeout(salvaT); salvaT = setTimeout(() => post('salva', {id, codice:S.codice[id]}), 700); }
function occupato(b){
  $('#dot').classList.toggle('busy', b); $('#runtxt').textContent = b ? 'In esecuzione…' : 'Runtime pronto';
  for (const id of ['#brun', '#bver']) if ($(id)) $(id).disabled = b;
  if ($('#bstop')) $('#bstop').style.display = b ? '' : 'none';
}
async function esegui(modo){
  if (job || !ed) return;
  const id = cur, codice = ed.getValue(); S.codice[id] = codice;
  $('#console').textContent = ''; $('#console').classList.remove('err'); $('#esito').innerHTML = '';
  const r = await post('esegui', {id, codice, modo});
  if (r.errore){ $('#console').textContent = r.errore; return; }
  job = r.job; occupato(true);
  const t0 = Date.now(); let da = 0;
  const tick = setInterval(() => { if ($('#tempo')) $('#tempo').textContent = ((Date.now() - t0) / 1000).toFixed(0) + ' s'; }, 500);
  while (true){
    await new Promise(res => setTimeout(res, 350));
    let p; try { p = await get(`leggi?job=${job}&da=${da}`); } catch(e){ continue; }
    if (p.testo && cur === id && $('#console')){ const c = $('#console'); c.textContent += p.testo; c.scrollTop = c.scrollHeight; }
    da = p.da || da;
    if (p.finito){ clearInterval(tick); job = null; occupato(false); if (cur === id) risultato(p.risultato, modo); break; }
  }
  S = Object.assign(S, await get('stato')); side(); topbar();
}
function risultato(r, modo){
  let h = '';
  if (r.errore){ const c = $('#console'); c.textContent += (c.textContent ? '\n' : '') + r.errore; c.classList.add('err'); }
  if (r.prove){
    h += `<div class="res ${r.ok?'ok':'ko'}"><b>${r.ok?'Verifica superata 🎉':'Non ancora: guarda cosa non torna'}</b><ul>${r.prove.map(p => `<li>${p[0]?'<span style="color:var(--ok)">✔</span>':'<span style="color:var(--ko)">✘</span>'} ${esc(p[1])} ${p[2]?`<span class="why">— ${esc(p[2])}</span>`:''}</li>`).join('')}</ul></div>`;
  }
  if (modo === 'gara' && !r.errore){
    if (r.ok) h += `<div class="res ok"><div class="score"><span class="big">${r.punteggio}</span><span>/ 100 · migliore finora <b>${r.migliore}</b></span></div>${r.commento?`<div style="color:var(--mute);margin-top:6px">${esc(r.commento)}</div>`:''}</div>`;
    else h += `<div class="res ko"><b>Consegna non valida: punteggio 0</b><ul>${(r.errori||[]).map(e => `<li>✘ ${esc(e)}</li>`).join('')}</ul></div>`;
    if (r.ok) controllaSimulazione(cur, r.punteggio);
  }
  if (r.immagini && r.immagini.length) h += `<div class="res imgs">${r.immagini.map(b => `<img alt="grafico" src="data:image/png;base64,${b}">`).join('')}</div>`;
  if (r.secondi != null && $('#tempo')) $('#tempo').textContent = r.secondi + ' s';
  $('#esito').innerHTML = h;
}
async function apriSoluzione(){
  const r = await post('soluzione', {id:cur});
  apri(`<h2 style="margin-top:0">Soluzione ${esc(cur)}</h2><pre>${esc(r.codice)}</pre>`,
    [['Chiudi','b-sec',chiudi],['Copia nell’editor (sostituisce il tuo codice)','b-pri',() => { ed.setValue(r.codice); salva(cur); chiudi(); }]]);
}
function apri(html, bottoni){
  $('#mbody').innerHTML = html; const f = $('#mfoot'); f.innerHTML = '';
  for (const [t, c, fn] of bottoni){ const b = document.createElement('button'); b.className = c; b.textContent = t; b.onclick = fn; f.appendChild(b); }
  $('#modal').style.display = 'grid'; f.lastChild.focus();
}
function chiudi(){ $('#modal').style.display = 'none'; }
function conferma(tit, txt, ok, fn){ apri(`<h2 style="margin-top:0">${esc(tit)}</h2><p>${esc(txt)}</p>`, [['Annulla','b-sec',chiudi],[ok,'b-pri',() => { chiudi(); fn(); }]]); }
document.addEventListener('keydown', e => { if (e.key === 'Escape'){ chiudi(); menu(false); } });
function quiz(v){
  $('#view').innerHTML = testata(v) + v.domande.map((d, i) => `<div class="q" id="q${i}"><b>${i+1}. ${d.t}</b>${d.o.map((o, j) => `<label><input type="radio" name="d${i}" value="${j}"><span>${o}</span></label>`).join('')}<div class="sp"></div></div>`).join('') +
    `<div style="display:flex;gap:12px;align-items:center;margin-top:12px"><button class="b-pri" id="bq">Verifica le risposte</button><b id="qr"></b></div>`;
  $('#bq').onclick = async () => {
    let ok = 0;
    v.domande.forEach((d, i) => { const s = document.querySelector(`input[name=d${i}]:checked`), g = s && +s.value === d.c; if (g) ok++;
      const q = $('#q'+i); q.className = 'q ' + (g ? 'giusta' : 'sbagliata'); const sp = q.querySelector('.sp'); sp.style.display = 'block';
      sp.innerHTML = (g ? '<b style="color:var(--ok)">✔ Esatto.</b> ' : `<b style="color:var(--ko)">✘ Risposta giusta: ${d.o[d.c]}.</b> `) + d.s; });
    $('#qr').textContent = `${ok} / ${v.domande.length}` + (ok === v.domande.length ? ' 🎉' : '');
    const r = await post('segna', {id:v.id, ok: ok === v.domande.length, punteggio: Math.round(100 * ok / v.domande.length)});
    S.progressi = r.progressi; side(); topbar();
  };
}
function checklist(v){
  let st = []; try { st = JSON.parse(S.codice[v.id] || '[]'); } catch(e){}
  $('#view').innerHTML = testata(v) + `<p class="desc">Spunta solo ciò che sai fare davvero, anche sotto pressione.</p><div class="ck">${v.checklist.map((c, i) => `<label><input type="checkbox" data-i="${i}" ${st[i]?'checked':''}><span>${esc(c)}</span></label>`).join('')}</div><p id="ckr" style="font-weight:600"></p>`;
  const agg = async () => {
    const vals = [...document.querySelectorAll('.ck input')].map(x => x.checked); S.codice[v.id] = JSON.stringify(vals);
    post('salva', {id:v.id, codice:S.codice[v.id]});
    const n = vals.filter(Boolean).length; $('#ckr').textContent = `${n} / ${vals.length}` + (n === vals.length ? ' — checklist completa ✔' : '');
    if (n === vals.length && !fatto(v.id)){ const r = await post('segna', {id:v.id}); S.progressi = r.progressi; side(); topbar(); }
  };
  document.querySelectorAll('.ck input').forEach(x => x.onchange = agg); agg();
}
function simState(){ try { return JSON.parse(S.codice['S7'] || 'null'); } catch(e){ return null; } }
function simulazione(v){
  const gare = S.voci.filter(x => x.tipo === 'gara'), st = simState();
  $('#view').innerHTML = testata(v) + `<p class="desc">${v.testo}</p><div class="card" style="display:flex;gap:12px;flex-wrap:wrap;align-items:end">
   <label>Gara<br><select id="sg">${gare.map(g => `<option value="${g.id}">${esc(g.titolo.replace('Gara simulata: ',''))}</option>`).join('')}</select></label>
   <label>Durata (minuti)<br><input type="number" id="sm" value="60" min="5" max="300" step="5" style="width:120px"></label>
   <button class="b-gara" id="bs">⏱ Avvia la simulazione</button>${st?'<button class="b-sec" id="bx">Interrompi</button>':''}</div>
   ${st?`<p>Simulazione in corso su <b>${esc(voce(st.gara).titolo)}</b>. <a style="cursor:pointer" onclick="vai('${st.gara}')">Vai alla gara →</a></p>`:''}`;
  $('#bs').onclick = () => { const s = {gara: $('#sg').value, fine: Date.now() + 60000 * (+$('#sm').value || 60)}; S.codice['S7'] = JSON.stringify(s); post('salva', {id:'S7', codice:S.codice['S7']}); orologio(); vai(s.gara); };
  if ($('#bx')) $('#bx').onclick = () => { S.codice['S7'] = 'null'; post('salva', {id:'S7', codice:'null'}); orologio(); mostra(); };
}
function orologio(){
  clearInterval(simT); const st = simState(), el = $('#timer');
  if (!st){ el.style.display = 'none'; return; }
  el.style.display = 'block';
  const t = () => { const s = Math.max(0, Math.round((st.fine - Date.now()) / 1000)); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s % 60;
    el.textContent = '⏱ ' + (h ? h + ':' : '') + String(m).padStart(2, '0') + ':' + String(x).padStart(2, '0');
    el.style.background = s === 0 ? '#7f1d1d' : s < 600 ? '#b45309' : '#1e293b'; };
  t(); simT = setInterval(t, 1000);
}
async function controllaSimulazione(id, p){
  const st = simState(); if (!st || st.gara !== id || Date.now() > st.fine) return;
  const r = await post('segna', {id:'S7', ok:true, punteggio:p}); S.progressi = r.progressi;
  S.codice['S7'] = 'null'; post('salva', {id:'S7', codice:'null'}); orologio(); side(); topbar();
  apri(`<h2 style="margin-top:0">Simulazione completata ✔</h2><p>Consegna valida entro il tempo: <b>${p}</b> punti.</p>`, [['Ok','b-pri',chiudi]]);
}
if (document.fullscreenEnabled){ const bf = $('#bFull'); bf.style.display = '';
  bf.onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen().catch(() => { bf.style.display = 'none'; }); }
window.addEventListener('hashchange', mostra);
(async () => {
  try { S = await get('stato'); } catch(e){ $('#view').innerHTML = '<p>Non riesco a contattare il runtime. Riesegui la cella di avvio nel notebook.</p>'; return; }
  // dentro un riquadro (cella di Colab o Jupyter) offro l'apertura in una scheda separata
  let incorporata = true; try { incorporata = window.top !== window.self; } catch(e){}
  if (incorporata){ const bt = $('#bTab'); bt.style.display = '';
    bt.addEventListener('click', () => { bt.href = location.href; }); bt.href = location.href;
    let visto = false; try { visto = sessionStorage.getItem('oia_avviso') === '1'; } catch(e){}
    if (!visto) document.body.classList.add('incorp');
    $('#avvisoLink').addEventListener('click', () => { $('#avvisoLink').href = location.href; }); $('#avvisoLink').href = location.href;
    $('#avvisoX').onclick = () => { document.body.classList.remove('incorp'); try { sessionStorage.setItem('oia_avviso', '1'); } catch(e){} }; }
  orologio(); mostra();
})();
}
</script>
</body>
</html>
'''

MANUALE_TITOLI = {
"cap2": "Cap. 2 · NumPy: array, assi, broadcasting",
"cap4": "Cap. 4 · scikit-learn: la ricetta del machine learning",
"c13-matrice-di-confusione-precision-recall-f1": "Matrice di confusione, precision, recall, F1",
"c10-ricerca-casuale-la-base-da-battere": "Ricerca casuale",
"cap17": "Cap. 17 · Reinforcement learning: le basi",
"c8-immagini-da-n-h-w-c-a-n-c-h-w": "Immagini: da (N, H, W, C) a (N, C, H, W)",
"c2-nploadtxt-matrice-di-numeri-da-file-di-testo": "np.loadtxt",
"cP2-booleani-e-confronti": "Booleani e confronti",
"cap16": "Cap. 16 · Visione avanzata e modelli generativi",
"cap5": "Cap. 5 · Testo e codice sorgente",
"c10-ridurre-lo-spazio-di-ricerca": "Ridurre lo spazio di ricerca",
"c15-tokenizzazione-e-vocabolario": "Tokenizzazione e vocabolario",
"c14-la-backpropagation": "La backpropagation",
"cP2-while-ripetere-finche-una-condizione-e-vera": "while",
"c2-tagliare-unimmagine-in-una-griglia-di-tasselli": "Tagliare un'immagine in una griglia di tasselli",
"c18-il-terminale-muoversi-e-gestire-i-file": "Il terminale: muoversi e gestire i file",
"cP2-def-e-return": "def e return",
"cap6": "Cap. 6 · Probabilità e conteggi",
"c17-dqn-q-learning-con-una-rete-neurale": "DQN: Q-learning con una rete neurale",
"c2-npaddat-contare-coppie-matrici-di-transizione-confusione": "np.add.at",
"c13-valori-mancanti-imputazione": "Valori mancanti (imputazione)",
"cap11": "Cap. 11 · Grafici con Matplotlib",
"c9-pseudo-etichette-costruirsi-le-etichette-dalla-struttura": "Pseudo-etichette: costruirsi le etichette dalla struttura",
"c10-stimare-il-gradiente-con-poche-chiamate-spsa": "Stimare il gradiente con poche chiamate (SPSA)",
"c5-countvectorizer-e-tfidfvectorizer": "CountVectorizer e TfidfVectorizer",
"c13-i-modelli-classici-in-breve": "I modelli classici in breve",
"c7-descrittori-semplici-istogramma-di-colore": "Descrittori semplici: istogramma di colore",
"capP2": "Cap. P2 · Python 101: le basi",
"cP1-lo-stato-lordine-di-esecuzione-conta": "Lo stato: l'ordine di esecuzione conta",
"cap13": "Cap. 13 · Valutare, regolarizzare, preparare i dati",
"c8-il-ciclo-di-addestramento-da-sapere-a-memoria": "Il ciclo di addestramento (da sapere a memoria)",
"cP2-classi-e-oggetti": "Classi e oggetti",
"c2-npsavetxt-scrivere-loutput": "np.savetxt",
"c13-curva-roc-e-auc": "Curva ROC e AUC",
"cap9": "Cap. 9 · Apprendimento non supervisionato",
"c17-policy-gradient-reinforce": "Policy gradient: REINFORCE",
"cP2-indici-e-fette-slicing": "Indici e fette (slicing)",
"c14-autoencoder": "Autoencoder",
"c17-ritorno-fattore-di-sconto-e-policy": "Ritorno, fattore di sconto e policy",
"c12-tabella-devo-fare-x-uso-y": "Tabella «devo fare X → uso Y»",
"c5-metriche-multi-etichetta": "Metriche multi-etichetta",
"c6-dipendenza-tra-variabili-informazione-mutua": "Dipendenza tra variabili: informazione mutua",
"c4-dividere-e-validare": "Dividere e validare",
"c4-probabilita-e-soglie": "Probabilità e soglie",
"c14-dropout": "Dropout",
"c18-ssh-lavorare-su-un-server-remoto": "SSH: lavorare su un server remoto",
"cP2-parametri-con-valore-predefinito-e-per-nome": "Parametri con valore predefinito e per nome",
"cP2-for-ripetere-per-ogni-elemento": "for",
"c17-programmazione-dinamica-quando-lambiente-e-noto": "Programmazione dinamica: quando l'ambiente è noto",
"cap10": "Cap. 10 · Ottimizzazione black-box",
"c15-fine-tuning-efficiente-con-lora": "Fine-tuning efficiente con LoRA",
"cP2-condizioni-if-elif-else": "Condizioni: if, elif, else",
"c16-gan": "GAN",
"cP2-un-numero-variabile-di-argomenti-args": "Un numero variabile di argomenti: *args",
"c0-cercare-senza-internet-la-documentazione-e-gia-nel-computer": "Cercare senza internet: la documentazione è già nel computer",
"c6-probabilita-da-conteggi-con-smoothing": "Probabilità da conteggi, con smoothing",
"c14-weight-decay-ed-early-stopping": "Weight decay ed early stopping",
"c6-ricostruire-una-struttura-albero-di-copertura-di-peso-massimo": "Ricostruire una struttura: albero di copertura di peso massimo",
"cP2-operatori-aritmetici": "Operatori aritmetici",
"cap12": "Cap. 12 · Strategia e checklist di gara",
"c12-la-strategia-in-tre-tempi": "La strategia in tre tempi",
"c18-git-versioni-del-codice": "Git: versioni del codice",
"c1-collections-counter-e-defaultdict": "collections",
"c16-segmentazione": "Segmentazione",
"cP2-f-string-inserire-valori-nel-testo": "f-string: inserire valori nel testo",
"c15-il-meccanismo-di-attenzione": "Il meccanismo di attenzione",
"c17-funzioni-valore-ed-equazioni-di-bellman": "Funzioni valore ed equazioni di Bellman",
"c14-funzioni-di-perdita": "Funzioni di perdita",
"c7-il-formato-pnm-p6-scritto-a-mano": "Il formato PNM (P6) scritto a mano",
"c15-hugging-face-usare-modelli-pre-addestrati": "Hugging Face: usare modelli pre-addestrati",
"c5-piu-etichette-insieme-multi-etichetta": "Più etichette insieme (multi-etichetta)",
"c12-comandi-del-terminale-utili": "Comandi del terminale utili",
"c4-preprocessing": "Preprocessing",
"cP2-restituire-piu-valori": "Restituire più valori",
"c2-cambiare-forma-reshape-transpose-stack": "Cambiare forma: reshape, transpose, stack",
"c17-imparare-dallesperienza-td-e-q-learning": "Imparare dall'esperienza: TD e Q-learning",
"c6-log-verosimiglianza-classificare-con-un-modello-generativo": "Log-verosimiglianza: classificare con un modello generativo",
"c14-la-discesa-del-gradiente": "La discesa del gradiente",
"c12-scheletro-di-una-soluzione": "Scheletro di una soluzione",
"c16-iou-quanto-due-riquadri-si-sovrappongono": "IoU: quanto due riquadri si sovrappongono",
"c16-modelli-di-diffusione": "Modelli di diffusione",
"c13-regolarizzazione-l1-e-l2": "Regolarizzazione L1 e L2",
"c8-una-piccola-cnn": "Una piccola CNN",
"c6-catene-di-markov-matrice-di-transizione": "Catene di Markov: matrice di transizione",
"c12-prima-di-scrivere-codice-10-minuti": "Prima di scrivere codice (10 minuti)",
"c16-clip-immagini-e-testo-nello-stesso-spazio": "CLIP: immagini e testo nello stesso spazio",
"c13-metriche-di-classificazione": "Metriche di classificazione",
"c14-regolarizzare-una-rete": "Regolarizzare una rete",
"c15-modelli-linguistici-e-generazione": "Modelli linguistici e generazione",
"c1-subprocess-lanciare-un-altro-programma-e-leggerne-loutput": "subprocess",
"c5-testo-che-e-codice-sorgente": "Testo che è codice sorgente",
"c14-una-rete-multistrato-mlp-in-pytorch": "Una rete multistrato (MLP) in PyTorch",
"c5-leggere-molti-file-di-testo": "Leggere molti file di testo",
"c10-hill-climbing-con-passo-adattivo": "Hill climbing con passo adattivo",
"cap18": "Cap. 18 · Strumenti: terminale Linux, Git, SSH e GPU",
"c9-distanze-e-chi-e-il-piu-diverso": "Distanze e «chi è il più diverso»",
"cap7": "Cap. 7 · Immagini con Pillow e NumPy",
"c14-ottimizzatori-e-learning-rate": "Ottimizzatori e learning rate",
"cap1": "Cap. 1 · Python essenziale per la gara",
"c8-tensori": "Tensori",
"c2-npunique-e-npbincount-contare": "np.unique e np.bincount",
"cP1-file-caricare-scaricare-google-drive": "File: caricare, scaricare, Google Drive",
"c16-non-maximum-suppression": "Non-maximum suppression",
"cap8": "Cap. 8 · PyTorch: reti neurali e CNN",
"c12-checklist-prima-di-ogni-consegna": "Checklist prima di ogni consegna",
"c1-stringhe": "Stringhe",
"cap3": "Cap. 3 · pandas: tabelle e file CSV",
"c13-underfitting-e-overfitting": "Underfitting e overfitting",
"cap15": "Cap. 15 · Attenzione, Transformer e modelli pre-addestrati",
"cP1-il-runtime-cpu-gpu-e-limiti": "Il runtime: CPU, GPU e limiti",
"cap14": "Cap. 14 · Reti neurali dalle basi",
"c2-broadcasting-e-keepdims": "Broadcasting e keepdims",
"c4-la-ricetta-in-6-passi": "La ricetta in 6 passi",
"c15-il-transformer": "Il Transformer",
"cP2-dizionari": "Dizionari",
"c16-modelli-generativi": "Modelli generativi",
"c13-finestre-scorrevoli": "Finestre scorrevoli",
"c2-assi-e-riduzioni": "Assi e riduzioni",
"c4-misurare-metriche": "Misurare: metriche",
"c9-kmeans-dividere-in-gruppi": "KMeans",
"capP1": "Cap. P1 · Colab e Jupyter: l'essenziale",
"c13-sequenze-di-lunghezza-diversa-padding": "Sequenze di lunghezza diversa: padding",
"c4-quale-modello-scegliere": "Quale modello scegliere",
"c7-pillow-aprire-convertire-salvare": "Pillow: aprire, convertire, salvare",
"c14-funzioni-di-attivazione": "Funzioni di attivazione"
}

RISORSE_MANUALE = [
[
"P1",
"Colab – notebook di benvenuto",
"https://colab.research.google.com/notebooks/intro.ipynb"
],
[
"P1",
"Colab – domande frequenti (limiti del runtime)",
"https://research.google.com/colaboratory/faq.html"
],
[
"P1",
"Colab – file esterni: Drive, upload, download",
"https://colab.research.google.com/notebooks/io.ipynb"
],
[
"P1",
"Jupyter Notebook – documentazione",
"https://jupyter-notebook.readthedocs.io/"
],
[
"P1",
"IPython – comandi magic (%time, %pip, …)",
"https://ipython.readthedocs.io/en/stable/interactive/magics.html"
],
[
"P2",
"Python – Tutorial (in inglese)",
"https://docs.python.org/3/tutorial/index.html"
],
[
"P2",
"Python – Tipi predefiniti: numeri, stringhe, liste, dizionari, set",
"https://docs.python.org/3/library/stdtypes.html"
],
[
"P2",
"Python – Funzioni predefinite: print, len, range, input, …",
"https://docs.python.org/3/library/functions.html"
],
[
"P2",
"Python – Strutture di controllo e funzioni",
"https://docs.python.org/3/tutorial/controlflow.html"
],
[
"P2",
"Python – Classi",
"https://docs.python.org/3/tutorial/classes.html"
],
[
"P2",
"Python – Ambienti virtuali e pacchetti",
"https://docs.python.org/3/tutorial/venv.html"
],
[
"P2",
"Allen B. Downey – Think Python (libro gratuito)",
"https://allendowney.github.io/ThinkPython/"
],
[
"P2",
"Google – Python Class",
"https://developers.google.com/edu/python"
],
[
"P2",
"Python Tutor – esecuzione passo passo",
"https://pythontutor.com/"
],
[
"1",
"Python – Tutorial",
"https://docs.python.org/3/tutorial/index.html"
],
[
"1",
"Python – Funzioni built-in",
"https://docs.python.org/3/library/functions.html"
],
[
"1",
"Python – os",
"https://docs.python.org/3/library/os.html"
],
[
"1",
"Python – pathlib",
"https://docs.python.org/3/library/pathlib.html"
],
[
"1",
"Python – json",
"https://docs.python.org/3/library/json.html"
],
[
"1",
"Python – csv",
"https://docs.python.org/3/library/csv.html"
],
[
"1",
"Python – collections",
"https://docs.python.org/3/library/collections.html"
],
[
"1",
"Python – itertools",
"https://docs.python.org/3/library/itertools.html"
],
[
"1",
"Python – subprocess",
"https://docs.python.org/3/library/subprocess.html"
],
[
"2",
"NumPy – The absolute basics for beginners",
"https://numpy.org/doc/stable/user/absolute_beginners.html"
],
[
"2",
"NumPy – Broadcasting",
"https://numpy.org/doc/stable/user/basics.broadcasting.html"
],
[
"2",
"NumPy – Indexing",
"https://numpy.org/doc/stable/user/basics.indexing.html"
],
[
"2",
"NumPy – loadtxt",
"https://numpy.org/doc/stable/reference/generated/numpy.loadtxt.html"
],
[
"2",
"NumPy – savetxt",
"https://numpy.org/doc/stable/reference/generated/numpy.savetxt.html"
],
[
"2",
"NumPy – Random Generator",
"https://numpy.org/doc/stable/reference/random/generator.html"
],
[
"2",
"NumPy – ufunc.at",
"https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html"
],
[
"3",
"pandas – 10 minutes to pandas",
"https://pandas.pydata.org/docs/user_guide/10min.html"
],
[
"3",
"pandas – read_csv",
"https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html"
],
[
"3",
"pandas – Indexing and selecting data",
"https://pandas.pydata.org/docs/user_guide/indexing.html"
],
[
"3",
"pandas – Group by",
"https://pandas.pydata.org/docs/user_guide/groupby.html"
],
[
"3",
"pandas – Merge, join, concatenate",
"https://pandas.pydata.org/docs/user_guide/merging.html"
],
[
"4",
"scikit-learn – User Guide",
"https://scikit-learn.org/stable/user_guide.html"
],
[
"4",
"scikit-learn – Cross-validation",
"https://scikit-learn.org/stable/modules/cross_validation.html"
],
[
"4",
"scikit-learn – Pipeline",
"https://scikit-learn.org/stable/modules/compose.html"
],
[
"4",
"scikit-learn – Linear models",
"https://scikit-learn.org/stable/modules/linear_model.html"
],
[
"4",
"scikit-learn – LDA e QDA",
"https://scikit-learn.org/stable/modules/lda_qda.html"
],
[
"4",
"scikit-learn – Ensembles",
"https://scikit-learn.org/stable/modules/ensemble.html"
],
[
"4",
"scikit-learn – Metriche",
"https://scikit-learn.org/stable/modules/model_evaluation.html"
],
[
"4",
"scikit-learn – Choosing the right estimator",
"https://scikit-learn.org/stable/machine_learning_map.html"
],
[
"5",
"scikit-learn – Text feature extraction",
"https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction"
],
[
"5",
"scikit-learn – TfidfVectorizer",
"https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html"
],
[
"5",
"scikit-learn – Multiclass and multioutput",
"https://scikit-learn.org/stable/modules/multiclass.html"
],
[
"5",
"scikit-learn – Working with text data (tutorial)",
"https://scikit-learn.org/stable/tutorial/text_analytics/working_with_text_data.html"
],
[
"5",
"Python – re: espressioni regolari",
"https://docs.python.org/3/library/re.html"
],
[
"6",
"scikit-learn – mutual_info_score",
"https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mutual_info_score.html"
],
[
"6",
"scikit-learn – Naive Bayes",
"https://scikit-learn.org/stable/modules/naive_bayes.html"
],
[
"6",
"SciPy – logsumexp",
"https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html"
],
[
"6",
"SciPy – minimum_spanning_tree",
"https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.minimum_spanning_tree.html"
],
[
"6",
"SciPy – linear_sum_assignment",
"https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html"
],
[
"6",
"SciPy – scipy.stats: distribuzioni e test",
"https://docs.scipy.org/doc/scipy/reference/stats.html"
],
[
"7",
"Pillow – Tutorial",
"https://pillow.readthedocs.io/en/stable/handbook/tutorial.html"
],
[
"7",
"Pillow – Image",
"https://pillow.readthedocs.io/en/stable/reference/Image.html"
],
[
"7",
"Pillow – ImageOps",
"https://pillow.readthedocs.io/en/stable/reference/ImageOps.html"
],
[
"7",
"Pillow – Formati",
"https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html"
],
[
"7",
"Netpbm – PPM",
"https://netpbm.sourceforge.net/doc/ppm.html"
],
[
"7",
"Matplotlib – imshow",
"https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.imshow.html"
],
[
"8",
"PyTorch – Learn the Basics",
"https://pytorch.org/tutorials/beginner/basics/intro.html"
],
[
"8",
"PyTorch – torch.nn",
"https://pytorch.org/docs/stable/nn.html"
],
[
"8",
"PyTorch – CrossEntropyLoss",
"https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html"
],
[
"8",
"PyTorch – Data loading",
"https://pytorch.org/docs/stable/data.html"
],
[
"8",
"PyTorch – torch.optim",
"https://pytorch.org/docs/stable/optim.html"
],
[
"8",
"torchvision – Modelli pre-addestrati",
"https://pytorch.org/vision/stable/models.html"
],
[
"8",
"torchvision – transforms v2",
"https://pytorch.org/vision/stable/transforms.html"
],
[
"9",
"scikit-learn – Clustering",
"https://scikit-learn.org/stable/modules/clustering.html"
],
[
"9",
"scikit-learn – KMeans",
"https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html"
],
[
"9",
"scikit-learn – t-SNE e altri metodi di manifold learning",
"https://scikit-learn.org/stable/modules/manifold.html"
],
[
"9",
"UMAP – documentazione",
"https://umap-learn.readthedocs.io/"
],
[
"9",
"scikit-learn – PCA e decomposizioni",
"https://scikit-learn.org/stable/modules/decomposition.html"
],
[
"9",
"scikit-learn – Outlier detection",
"https://scikit-learn.org/stable/modules/outlier_detection.html"
],
[
"9",
"scikit-learn – pairwise_distances",
"https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise_distances.html"
],
[
"10",
"Python – subprocess",
"https://docs.python.org/3/library/subprocess.html"
],
[
"10",
"SciPy – scipy.optimize",
"https://docs.scipy.org/doc/scipy/reference/optimize.html"
],
[
"10",
"Wikipedia – Hill climbing",
"https://en.wikipedia.org/wiki/Hill_climbing"
],
[
"10",
"Wikipedia – SPSA",
"https://en.wikipedia.org/wiki/Simultaneous_perturbation_stochastic_approximation"
],
[
"10",
"Distill – Feature Visualization",
"https://distill.pub/2017/feature-visualization/"
],
[
"11",
"Matplotlib – Pyplot tutorial",
"https://matplotlib.org/stable/tutorials/pyplot.html"
],
[
"11",
"Matplotlib – Galleria di esempi",
"https://matplotlib.org/stable/gallery/index.html"
],
[
"11",
"scikit-learn – ConfusionMatrixDisplay",
"https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html"
],
[
"13",
"scikit-learn – Model evaluation: metriche",
"https://scikit-learn.org/stable/modules/model_evaluation.html"
],
[
"13",
"scikit-learn – Validation e learning curve",
"https://scikit-learn.org/stable/modules/learning_curve.html"
],
[
"13",
"scikit-learn – Modelli lineari, Ridge, Lasso",
"https://scikit-learn.org/stable/modules/linear_model.html"
],
[
"13",
"scikit-learn – Nearest neighbors",
"https://scikit-learn.org/stable/modules/neighbors.html"
],
[
"13",
"scikit-learn – Alberi di decisione",
"https://scikit-learn.org/stable/modules/tree.html"
],
[
"13",
"scikit-learn – Ensemble",
"https://scikit-learn.org/stable/modules/ensemble.html"
],
[
"13",
"scikit-learn – SVM",
"https://scikit-learn.org/stable/modules/svm.html"
],
[
"13",
"scikit-learn – Imputazione dei valori mancanti",
"https://scikit-learn.org/stable/modules/impute.html"
],
[
"13",
"scikit-learn – ColumnTransformer",
"https://scikit-learn.org/stable/modules/compose.html#columntransformer-for-heterogeneous-data"
],
[
"13",
"Google – Machine Learning Crash Course",
"https://developers.google.com/machine-learning/crash-course"
],
[
"14",
"PyTorch – Learn the Basics",
"https://pytorch.org/tutorials/beginner/basics/intro.html"
],
[
"14",
"PyTorch – torch.nn (strati, attivazioni, perdite)",
"https://pytorch.org/docs/stable/nn.html"
],
[
"14",
"PyTorch – torch.optim (ottimizzatori e scheduler)",
"https://pytorch.org/docs/stable/optim.html"
],
[
"14",
"PyTorch – Autograd",
"https://pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html"
],
[
"14",
"Dive into Deep Learning – libro interattivo gratuito",
"https://d2l.ai/"
],
[
"14",
"Michael Nielsen – Neural Networks and Deep Learning",
"http://neuralnetworksanddeeplearning.com/"
],
[
"14",
"3Blue1Brown – Neural networks (video)",
"https://www.3blue1brown.com/topics/neural-networks"
],
[
"15",
"Hugging Face – corso LLM (gratuito)",
"https://huggingface.co/learn/llm-course"
],
[
"15",
"Hugging Face – Transformers: documentazione",
"https://huggingface.co/docs/transformers/index"
],
[
"15",
"Hugging Face – PEFT e LoRA",
"https://huggingface.co/docs/peft/index"
],
[
"15",
"PyTorch – nn.TransformerEncoderLayer",
"https://pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html"
],
[
"15",
"Jay Alammar – The Illustrated Transformer",
"https://jalammar.github.io/illustrated-transformer/"
],
[
"15",
"Stanford CS224n – NLP with Deep Learning",
"https://web.stanford.edu/class/cs224n/"
],
[
"15",
"Dive into Deep Learning – Attention e Transformer",
"https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html"
],
[
"15",
"Andrej Karpathy – Let's build GPT (video)",
"https://www.youtube.com/watch?v=kCc8FmEb1nY"
],
[
"16",
"torchvision – Modelli: detection e segmentazione",
"https://pytorch.org/vision/stable/models.html"
],
[
"16",
"torchvision – Operatori: nms, box_iou",
"https://pytorch.org/vision/stable/ops.html"
],
[
"16",
"Ultralytics YOLO – documentazione",
"https://docs.ultralytics.com/"
],
[
"16",
"Hugging Face – CLIP",
"https://huggingface.co/docs/transformers/model_doc/clip"
],
[
"16",
"Hugging Face – Diffusers",
"https://huggingface.co/docs/diffusers/index"
],
[
"16",
"Stanford CS231n – Deep Learning for Computer Vision",
"https://cs231n.stanford.edu/"
],
[
"16",
"Dive into Deep Learning – Computer vision",
"https://d2l.ai/chapter_computer-vision/index.html"
],
[
"16",
"Dive into Deep Learning – GAN",
"https://d2l.ai/chapter_generative-adversarial-networks/index.html"
],
[
"17",
"Sutton e Barto – Reinforcement Learning: An Introduction (libro gratuito)",
"http://incompleteideas.net/book/the-book-2nd.html"
],
[
"17",
"Gymnasium – documentazione e ambienti",
"https://gymnasium.farama.org/"
],
[
"17",
"OpenAI – Spinning Up in Deep RL",
"https://spinningup.openai.com/"
],
[
"17",
"PyTorch – tutorial DQN",
"https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html"
],
[
"17",
"Hugging Face – Deep RL Course",
"https://huggingface.co/learn/deep-rl-course"
],
[
"17",
"Stable-Baselines3 – documentazione",
"https://stable-baselines3.readthedocs.io/"
],
[
"18",
"LinuxCommand.org – Learning the shell",
"https://linuxcommand.org/lc3_learning_the_shell.php"
],
[
"18",
"MIT – The Missing Semester of Your CS Education",
"https://missing.csail.mit.edu/"
],
[
"18",
"Git – Pro Git (libro gratuito, in italiano)",
"https://git-scm.com/book/it/v2"
],
[
"18",
"GitHub – Git cheat sheet",
"https://education.github.com/git-cheat-sheet-education.pdf"
],
[
"18",
"OpenSSH – manuale di ssh",
"https://man.openbsd.org/ssh"
],
[
"18",
"tmux – guida introduttiva",
"https://github.com/tmux/tmux/wiki/Getting-Started"
],
[
"18",
"NVIDIA – nvidia-smi",
"https://developer.nvidia.com/system-management-interface"
]
]

# ================================================================ risorse: tutte le fonti citate in manuale e palestra, più quelle IOAI
RISORSE_OLIMPIADI = [
 ('Sito', 'OIA – Olimpiadi di Intelligenza Artificiale', 'https://oia.anpc.it/', 'Il sito ufficiale: regolamento, calendario, testi delle prove.'),
 ('Programma', 'IOAI – Syllabus 2027 (PDF)', 'https://ioai-official.org/wp-content/uploads/2026/11/IOAI_Syllabus.pdf', 'Il programma ufficiale delle Olimpiadi Internazionali: cosa bisogna sapere, in teoria e in pratica.'),
 ('Archivio', 'IOAI – risorse ufficiali', 'https://ioai-official.org/resources/', 'La pagina da cui viene questo elenco: prove internazionali, regionali e nazionali, corsi, libri.'),
 ('Archivio', 'IOAI 2026 – prove, dati e soluzioni', 'https://github.com/IOAI-isc/IOAI-2026', 'Le prove internazionali più recenti, con dataset e soluzioni di esempio.'),
 ('Archivio', 'IOAI 2025 – prove, dati e soluzioni', 'https://github.com/IOAI-official/IOAI-2025', ''),
 ('Archivio', 'IOAI 2024 – prove, dati e soluzioni', 'https://github.com/IOAI-official/IOAI-2024', ''),
 ('Archivio', 'Awesome IOAI tasks', 'https://github.com/open-cu/awesome-ioai-tasks', 'Raccolta della comunità di prove legate a IOAI.'),
 ('Archivio', 'Olimpiade polacca di IA – 1ª edizione (2024)', 'https://github.com/OlimpiadaAI/I-OlimpiadaAI', 'Prove nazionali con soluzioni.'),
 ('Archivio', 'Olimpiade polacca di IA – 2ª edizione (2025)', 'https://github.com/OlimpiadaAI/II-OlimpiadaAI', ''),
 ('Archivio', 'Olimpiade ungherese di IA (HAIO)', 'https://github.com/Hungarian-AI-Olympiad/HAIO-Hungarian-AI-Olympiad', 'Prove, soluzioni e materiali di allenamento.'),
 ('Archivio', 'Romania (ROAI) – problemi proposti e soluzioni', 'https://github.com/Olimpiada-AI/Propunere-probleme-si-solutii', ''),
 ('Archivio', 'Kazakistan – selezione IOAI 2025, soluzioni', 'https://github.com/batyrq/ioai-tst-kazakhstan', 'Quattro giorni di prove: restauro di immagini, clustering, difficoltà del codice, parole mascherate.'),
 ('Archivio', 'Malesia – programma di allenamento IOAI 2025', 'https://github.com/jaredliw/ioai-tsp-2025', 'Laboratori di ML e visione; contiene anche le prove cinesi NOAI 2024.'),
 ('Archivio', 'Singapore – prove di selezione 2024 e 2025', 'https://github.com/teodora-dimitrova/Singapore-Team-Selection', ''),
 ('Archivio', 'NECAI 2025 (Eurasia settentrionale) – Kaggle', 'https://www.kaggle.com/competitions/neoai-2025/overview', 'Nove sfide di NLP, visione e ML.'),
]

RISORSE_CORSI = [
 ('Corso', 'Google – Machine Learning Crash Course', 'https://developers.google.com/machine-learning/crash-course', 'Tutorial interattivi con notebook Colab.'),
 ('Corso', 'fast.ai – Practical Deep Learning', 'https://course.fast.ai/', 'Deep learning pratico con PyTorch.'),
 ('Corso', 'MIT 6.S191 – Introduction to Deep Learning', 'https://introtodeeplearning.com/', 'Le basi del deep learning a livello universitario.'),
 ('Corso', 'Elements of AI', 'https://www.elementsofai.com/', "Concetti di IA per principianti, senza programmazione."),
 ('Corso', 'Kaggle Learn', 'https://www.kaggle.com/learn', 'Lezioni brevi su notebook: Python, pandas, ML, deep learning.'),
 ('Corso', 'DeepLearning.AI – AI Python for Beginners', 'https://www.deeplearning.ai/short-courses/ai-python-for-beginners/', 'Python da zero.'),
 ('Corso', 'Andrew Ng – Machine Learning Specialization', 'https://www.coursera.org/specializations/machine-learning-introduction', 'Apprendimento supervisionato e non supervisionato (gratis in modalità uditore).'),
 ('Corso', 'Andrew Ng – Deep Learning Specialization', 'https://www.coursera.org/specializations/deep-learning', 'Reti neurali, CNN, modelli di sequenza.'),
 ('Corso', 'Harvard CS50 – Introduction to AI with Python', 'https://cs50.harvard.edu/ai/', 'Ricerca, conoscenza, ML e reti neurali.'),
 ('Corso', 'Python for Everybody', 'https://www.py4e.com/', 'Python di base e strutture dati.'),
 ('Corso', 'MIT 6.0001 – Introduction to Computer Science and Programming in Python', 'https://ocw.mit.edu/courses/6-0001-introduction-to-computer-science-and-programming-in-python-fall-2016/', 'Programmazione e pensiero computazionale.'),
 ('Corso', 'Microsoft – Generative AI for Beginners', 'https://github.com/microsoft/generative-ai-for-beginners', "Introduzione all'IA generativa."),
 ('Corso', 'Hugging Face – Agents Course', 'https://huggingface.co/learn/agents-course', 'Introduzione agli agenti.'),
 ('Libro', 'Dive into Deep Learning', 'https://d2l.ai/', 'Libro interattivo gratuito.'),
 ('Libro', 'Goodfellow, Bengio, Courville – Deep Learning', 'https://www.deeplearningbook.org/', 'Le basi teoriche.'),
 ('Libro', 'Andrew Ng – Machine Learning Yearning', 'https://info.deeplearning.ai/machine-learning-yearning-book', 'Come impostare un progetto di ML.'),
 ('Libro', 'Chollet – Deep Learning with Python (3ª edizione)', 'https://deeplearningwithpython.io/chapters/', 'Guida pratica al deep learning.'),
 ('Libro', 'Automate the Boring Stuff with Python', 'https://automatetheboringstuff.com/', 'Python per automatizzare: file, web, fogli di calcolo.'),
 ('Libro', 'NLTK – Natural Language Processing with Python', 'https://www.nltk.org/book/', 'Elaborazione del testo con Python.'),
 ('Tutorial', 'W3Schools – NumPy', 'https://www.w3schools.com/python/numpy/default.asp', 'Array e operazioni, con esempi.'),
 ('Tutorial', 'W3Schools – pandas', 'https://www.w3schools.com/python/pandas/default.asp', 'DataFrame e Series, con esempi.'),
 ('Tutorial', 'PyTorch – Tutorials', 'https://pytorch.org/tutorials/', 'Notebook di esempio su addestramento e deployment.'),
]

def _norm(u):
    return u.split('#')[0].rstrip('/').replace('http://', 'https://')

def _costruisci_risorse():
    gruppi, per_url, ordine = {}, {}, []
    def aggiungi(gruppo, tipo, titolo, url, nota, dove, percorso='base'):
        k = _norm(url)
        if k in per_url:
            r = per_url[k]
            if dove and dove not in r['dove']:
                r['dove'].append(dove)
            if nota and not r['nota']:
                r['nota'] = nota
            return
        r = {'tipo': tipo, 'titolo': titolo, 'url': url, 'nota': nota, 'dove': [dove] if dove else [], 'percorso': percorso}
        per_url[k] = r
        if gruppo not in gruppi:
            gruppi[gruppo] = []; ordine.append(gruppo)
        gruppi[gruppo].append(r)
    for r in RISORSE_OLIMPIADI:
        aggiungi('Olimpiadi: testi, programmi e archivi di prove', *r, dove=None)
    # capitolo del manuale → sezione della palestra che lo usa per primo
    cap_sez = {}
    for s in SEZIONI_CORSO:
        nome = s['titolo'] if s['n'] == 'P' else f"Sezione {s['n']} · {s['titolo']}"
        for a in s['manuale']:
            if a.startswith('cap'):
                cap_sez.setdefault(a[3:], (nome, s.get('percorso', 'base')))
    for s in SEZIONI_CORSO:
        nome = s['titolo'] if s['n'] == 'P' else f"Sezione {s['n']} · {s['titolo']}"
        dove = {'tipo': 'sez', 'id': f"sez{s['n']}", 'etichetta': 'Palestra · ' + ('Prerequisiti' if s['n'] == 'P' else f"sezione {s['n']}")}
        for tipo, titolo, url, nota in s['fonti']:
            aggiungi(nome, tipo, titolo, url, nota, dove, s.get('percorso', 'base'))
    for cap, testo, url in RISORSE_MANUALE:
        nome, perc = cap_sez.get(cap, ('Documentazione generale', 'base'))
        dove = {'tipo': 'man', 'id': f'cap{cap}', 'etichetta': f'Manuale · cap. {cap}'}
        aggiungi(nome, 'Doc', testo, url, '', dove, perc)
    for r in RISORSE_CORSI:
        aggiungi('Corsi e libri consigliati da IOAI', *r, dove=None)
    return [{'gruppo': g, 'voci': gruppi[g]} for g in ordine]

RISORSE = _costruisci_risorse()

import zlib as _zlib
MANUALE = _zlib.decompress(base64.b64decode("""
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
HgAbCvXtran5zTI9KukgbIg8q3OnSniZjHn7SHbnZjeuaTc2aX3QS0pKgRwPIA0ODjqIhQqMNRQtkA4esfKAFZWcYyKlDbeUSEQB4YJgex+vt1BSJM/fHfeZ
ZvcUEQ0v07UT6iKuc2e34LwKehry/2LWvlOemIhckLi367sZ9a5m5SkpQOp3k3xnqTOuzXJ5CN1xk+To6JIsSJchX+j+SJPdJTF7jgqQTB4ofeC+jgk0w0hB
wjaRQxsQgR2AI/JAVuHwqfsC3jQEZjv2wcwzLzwSDtopx3gwUMgLhQMn+yijAqnkc/q56xxH3hEWxySZxt2dHWCiTvxErDnbYTSCI05AlB34qCkiHzs5Gm37
OBkHtxyxvR/cgpq0Ozm5Ba87wKQJwynFBsjGyq+HSMU/OHpk372fUxBZ92REDeAtHO7MgCi2RcivYv9UkvNCfVNeXcU+qPCOCD4iHBayJoujLuvwocuHMN8+
tiPg+QDqw9SIt/1wZ2mfZGTpHxC1GqTE/iQ0FC84LgXJwIqDQy8vxWPkld4K4coLdUsCAHt49ZB+qt41yTbpZNepfYpL4Mr2vFhExS4vUp3I+ryDZQILvLgX
rP3ij1xHV4jM3qLl221PDm51dmFhHXfEOuRO6WNn13n3J+drDvUh2i6E59C3wUm7HyJEftwRwq6Sw4zhfVuMt1NhMUJLKtY00m4S8rgqYniUCsFeOmpM7GJj
ofGkBd+PRTg2/eFfpIAridMCFMmrMIUBXeaq8ydTiAKzfK1Osl7gR29Q0+/+SI4jIQHp6bz7s9CfUqFIOj5DXG47TwVekbCmaulO6UzoHGkxeRw+5IC8FoIP
dKk+pbIaaJ2JSSiXAoxC4enYd8dEQTdgnaQEveGcQHTKslkJzaMRSPVoOHijw54yyRWd8CrFzOWmi7OKS3pZfP6p4PjjO6W7mR0JBZTMHgoyq4nb/eDI4fFL
rw/gLG3j4ftHO3Z7ryZD1tzxSopFRjQW7tXqyR6J2BAmtqV1bapcaXZtvMJFdAzF1Q1CPPwJhe27zc84j4i8Wbew+DjEIhlNQiMY4ISKGGH9TswBpd3108NA
DdFmkMuq0O+uv7dlRSC1Vc5AWmla08Srk5bGumDSWF43tziufMmf/aw66qCOMFdFlEi11cSe3jsNgnXrv3HY5E4FVEhVvVDl13Z220Tei+xzW0jpQNvebVPF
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
""")).decode("utf-8")

if __name__ == '__main__' and 'ipykernel' not in sys.modules and not IN_COLAB:
    avvia_standalone()
