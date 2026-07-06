# -*- coding: utf-8 -*-
"""
greenrec_common.py
==================
Utilidades compartidas para el Hito 3 de "Green RecSys".

Contiene TODO lo reutilizable entre los notebooks por familia:
  - carga de datasets (MovieLens, Goodbooks, LastFM) + construccion del KG
  - metricas de ranking / diversidad / novedad
  - medicion de CO2 con CodeCarbon (OfflineEmissionsTracker)
  - baselines (Random, MostPopular)
  - runner de RecBole (CKE/KTUP/MKR/CFKG/RippleNet/KGAT/KGCN/KGNNLS)
  - runner de SSLRec por subprocess (KGIN/KGCL/KGRec/DiffKG) con shim de torch_scatter
  - RunStore: guardado incremental y resumible de resultados (CSV append) +
    guardado de recomendaciones top-K por usuario (para recomputar metricas /
    mostrar ejemplos sin re-entrenar)
  - run_and_log: orquesta una corrida (dataset, modelo, seed) capturando
    metricas + desglose de energia + n.º de parametros + config + hardware.

Uso tipico en un notebook de familia:
    from greenrec_common import *
    store = RunStore(mount_drive_results())          # resultados persistentes en Drive
    loaded = load_datasets(['ml-100k', 'lastfm-2k'])
    for ds, d in loaded.items():
        tr, va = split_train_val(d['inter'])
        for model in ['CKE', 'CFKG']:
            run_and_log(model, ds, tr, va, d['meta'], d['kg'], store)
"""

import os
import sys
import csv
import gzip
import json
import math
import time
import uuid
import zipfile
import datetime
import warnings
import urllib.request
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except Exception:
    plt = None
    sns = None

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, *a, **k):
        return x

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Configuracion global
# ---------------------------------------------------------------------------
RNG_SEED = 3633
np.random.seed(RNG_SEED)

K = 10               # Top-N para ranking
COUNTRY_ISO = 'CHL'  # mix electrico de Chile para CodeCarbon
DEFAULT_EPOCHS = 15
DEFAULT_EMB = 64
SSLREC_EPOCHS = 30
EVAL_USER_BATCH = 256  # usuarios por lote en la evaluacion full-sort de RecBole (acota memoria)

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

BASE = Path('/content') if IN_COLAB else Path('.')
DATA_DIR = BASE / 'data'
DATA_DIR.mkdir(parents=True, exist_ok=True)

# GPU / torch
try:
    import torch
    HAS_GPU = torch.cuda.is_available()
    DEVICE = 'cuda' if HAS_GPU else 'cpu'
    if HAS_GPU:
        print(f'GPU: {torch.cuda.get_device_name(0)}')
except Exception:
    torch = None
    HAS_GPU = False
    DEVICE = 'cpu'

GREENREC_VERSION = '2026.06.27-c'  # verifica que este numero coincida tras reiniciar el runtime
print('greenrec_common', GREENREC_VERSION, '| K =', K, '| Colab:', IN_COLAB, '| device:', DEVICE)


def _torch_version():
    try:
        return torch.__version__
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Shim torchdata.datapipes (dgl -> KGAT en RecBole)
# dgl importa torchdata.datapipes, removido en torchdata>=0.8 y sin wheel para
# Python 3.12. Reconstruimos los modulos desde torch.
# ---------------------------------------------------------------------------
import types as _types
try:
    from torchdata.datapipes.iter import IterDataPipe  # noqa: F401
except Exception:
    try:
        import torch.utils.data.datapipes.iter as _ti
        import torch.utils.data.datapipes.map as _tm
        from torch.utils.data import IterDataPipe as _IDP, MapDataPipe as _MDP
        from torch.utils.data.datapipes._decorator import functional_datapipe as _fdp
        _miter = _types.ModuleType('torchdata.datapipes.iter')
        _miter.__dict__.update(_ti.__dict__); _miter.IterDataPipe = _IDP
        _mmap = _types.ModuleType('torchdata.datapipes.map')
        _mmap.__dict__.update(_tm.__dict__); _mmap.MapDataPipe = _MDP
        _mdp = _types.ModuleType('torchdata.datapipes')
        _mdp.iter = _miter; _mdp.map = _mmap
        _mdp.functional_datapipe = _fdp
        _mdp.IterDataPipe = _IDP; _mdp.MapDataPipe = _MDP
        _mroot = _types.ModuleType('torchdata'); _mroot.datapipes = _mdp
        sys.modules['torchdata'] = _mroot
        sys.modules['torchdata.datapipes'] = _mdp
        sys.modules['torchdata.datapipes.iter'] = _miter
        sys.modules['torchdata.datapipes.map'] = _mmap
        print('Shim torchdata.datapipes (con IterDataPipe) OK')
    except Exception as _e:
        print('Shim torchdata.datapipes no aplicado:', _e)


# ===========================================================================
# 1. Carga de datasets
# ===========================================================================
def download_if_missing(url, target_path):
    target_path = Path(target_path)
    if target_path.exists():
        return target_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    print(f'Descargando {url} -> {target_path}')
    urllib.request.urlretrieve(url, target_path)
    return target_path


def unzip_if_missing(zip_path, target_dir, sentinel):
    target_dir = Path(target_dir)
    if (target_dir / sentinel).exists():
        return target_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target_dir)
    return target_dir


def load_ml_100k():
    base = DATA_DIR / 'ml-100k'
    zip_path = DATA_DIR / 'ml-100k.zip'
    download_if_missing('https://files.grouplens.org/datasets/movielens/ml-100k.zip', zip_path)
    unzip_if_missing(zip_path, DATA_DIR, 'ml-100k/u.data')

    inter = pd.read_csv(base / 'u.data', sep='\t',
                        names=['user', 'item', 'rating', 'timestamp'])
    item_cols = ['item', 'title', 'release_date', 'video_date', 'imdb_url'] + \
        [f'g_{i}' for i in range(19)]
    items = pd.read_csv(base / 'u.item', sep='|', encoding='latin-1', names=item_cols)

    genre_cols = [c for c in items.columns if c.startswith('g_')]
    triples = []
    for _, row in items.iterrows():
        for gc in genre_cols:
            if row[gc] == 1:
                triples.append((row['item'], 'has_genre', gc))
    kg = pd.DataFrame(triples, columns=['head', 'relation', 'tail'])
    item_meta = items[['item', 'title']].copy()
    item_meta['categories'] = items[genre_cols].apply(
        lambda r: [c for c in genre_cols if r[c] == 1], axis=1)
    return inter, kg, item_meta


def load_ml_1m():
    base = DATA_DIR / 'ml-1m'
    zip_path = DATA_DIR / 'ml-1m.zip'
    download_if_missing('https://files.grouplens.org/datasets/movielens/ml-1m.zip', zip_path)
    unzip_if_missing(zip_path, DATA_DIR, 'ml-1m/ratings.dat')

    inter = pd.read_csv(base / 'ratings.dat', sep='::', engine='python',
                        names=['user', 'item', 'rating', 'timestamp'])
    movies = pd.read_csv(base / 'movies.dat', sep='::', engine='python',
                         encoding='latin-1', names=['item', 'title', 'genres'])

    triples = []
    for _, row in movies.iterrows():
        for g in str(row['genres']).split('|'):
            triples.append((row['item'], 'has_genre', g))
    kg = pd.DataFrame(triples, columns=['head', 'relation', 'tail'])
    item_meta = movies[['item', 'title']].copy()
    item_meta['categories'] = movies['genres'].str.split('|')
    return inter, kg, item_meta


def load_ml_20m(sample_users=None):
    base = DATA_DIR / 'ml-20m'
    zip_path = DATA_DIR / 'ml-20m.zip'
    download_if_missing('https://files.grouplens.org/datasets/movielens/ml-20m.zip', zip_path)
    unzip_if_missing(zip_path, DATA_DIR, 'ml-20m/ratings.csv')

    inter = pd.read_csv(base / 'ratings.csv')
    inter.columns = ['user', 'item', 'rating', 'timestamp']
    if sample_users is not None:
        u_sample = (inter['user'].drop_duplicates()
                    .sample(sample_users, random_state=RNG_SEED))
        inter = inter[inter['user'].isin(u_sample)].reset_index(drop=True)

    movies = pd.read_csv(base / 'movies.csv')
    movies.columns = ['item', 'title', 'genres']
    triples = []
    for _, row in movies.iterrows():
        for g in str(row['genres']).split('|'):
            triples.append((row['item'], 'has_genre', g))
    kg = pd.DataFrame(triples, columns=['head', 'relation', 'tail'])
    item_meta = movies[['item', 'title']].copy()
    item_meta['categories'] = movies['genres'].str.split('|')
    return inter, kg, item_meta


def load_goodbooks():
    base = DATA_DIR / 'goodbooks-10k'
    base.mkdir(parents=True, exist_ok=True)
    files = {
        'ratings.csv':   'https://github.com/zygmuntz/goodbooks-10k/raw/master/ratings.csv',
        'books.csv':     'https://github.com/zygmuntz/goodbooks-10k/raw/master/books.csv',
        'tags.csv':      'https://github.com/zygmuntz/goodbooks-10k/raw/master/tags.csv',
        'book_tags.csv': 'https://github.com/zygmuntz/goodbooks-10k/raw/master/book_tags.csv',
    }
    for fname, url in files.items():
        download_if_missing(url, base / fname)

    inter = pd.read_csv(base / 'ratings.csv')
    inter.columns = ['user', 'item', 'rating']
    inter['timestamp'] = 0

    books = pd.read_csv(base / 'books.csv')
    tags = pd.read_csv(base / 'tags.csv')
    book_tags = pd.read_csv(base / 'book_tags.csv')
    bt = book_tags.merge(tags, on='tag_id')
    bt = bt.sort_values(['goodreads_book_id', 'count'], ascending=[True, False])
    bt_top = bt.groupby('goodreads_book_id').head(5)
    book_id_map = books.set_index('goodreads_book_id')['book_id'].to_dict()

    triples = []
    for _, row in books.iterrows():
        for a in str(row['authors']).split(', '):
            triples.append((row['book_id'], 'has_author', a))
    for _, row in bt_top.iterrows():
        bid = book_id_map.get(row['goodreads_book_id'])
        if bid is not None:
            triples.append((bid, 'has_tag', row['tag_name']))

    kg = pd.DataFrame(triples, columns=['head', 'relation', 'tail'])
    item_meta = books[['book_id', 'title', 'authors']].rename(columns={'book_id': 'item'})
    item_meta['categories'] = item_meta['authors'].str.split(', ')
    return inter, kg, item_meta


def load_lastfm_2k():
    base = DATA_DIR / 'hetrec2011-lastfm-2k'
    zip_path = DATA_DIR / 'hetrec2011-lastfm-2k.zip'
    url = 'https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip'
    download_if_missing(url, zip_path)
    unzip_if_missing(zip_path, base, 'user_artists.dat')

    inter = pd.read_csv(base / 'user_artists.dat', sep='\t')
    inter.columns = ['user', 'item', 'weight']
    inter['rating'] = 1
    inter['timestamp'] = 0
    inter = inter[['user', 'item', 'rating', 'timestamp', 'weight']]

    artists = pd.read_csv(base / 'artists.dat', sep='\t')[['id', 'name']]
    user_taggedartists = pd.read_csv(base / 'user_taggedartists.dat', sep='\t')
    tags = pd.read_csv(base / 'tags.dat', sep='\t', encoding='latin-1')

    uta = user_taggedartists.merge(tags, on='tagID')
    top_tags = (uta.groupby(['artistID', 'tagValue']).size()
                .reset_index(name='cnt')
                .sort_values(['artistID', 'cnt'], ascending=[True, False])
                .groupby('artistID').head(5))

    triples = [(row['artistID'], 'has_tag', row['tagValue'])
               for _, row in top_tags.iterrows()]
    kg = pd.DataFrame(triples, columns=['head', 'relation', 'tail'])
    item_meta = artists.rename(columns={'id': 'item', 'name': 'title'})
    item_meta['categories'] = item_meta['item'].map(
        top_tags.groupby('artistID')['tagValue'].apply(list).to_dict())
    return inter, kg, item_meta


DATASET_LOADERS = {
    'ml-100k': load_ml_100k,
    'ml-1m':   load_ml_1m,
    'ml-20m':  lambda: load_ml_20m(sample_users=5000),
    'goodbooks-10k': load_goodbooks,
    'lastfm-2k':     load_lastfm_2k,
}


def load_datasets(names):
    """Carga en memoria los datasets indicados. Devuelve {name: {inter, kg, meta}}."""
    loaded = {}
    for name in names:
        loader = DATASET_LOADERS[name]
        print(f'>> Cargando {name}...')
        try:
            inter, kg, meta = loader()
            loaded[name] = {'inter': inter, 'kg': kg, 'meta': meta}
            print(f'   OK: {inter["user"].nunique()} usuarios, {inter["item"].nunique()} items, '
                  f'{len(inter)} interacciones, KG: {len(kg)} triplas')
        except Exception as e:
            print(f'   [!] {name} no disponible: {e}')
    return loaded


# ===========================================================================
# 2. Metricas
# ===========================================================================
def precision_at_k(rec, rel, k):
    if k == 0:
        return 0.0
    return len(set(rec[:k]) & set(rel)) / k


def recall_at_k(rec, rel, k):
    if not rel:
        return 0.0
    return len(set(rec[:k]) & set(rel)) / len(rel)


def hit_at_k(rec, rel, k):
    return 1.0 if set(rec[:k]) & set(rel) else 0.0


def average_precision_at_k(rec, rel, k):
    rel_set = set(rel)
    if not rel_set:
        return 0.0
    score, hits = 0.0, 0
    for i, item in enumerate(rec[:k], start=1):
        if item in rel_set:
            hits += 1
            score += hits / i
    return score / min(len(rel_set), k)


def dcg_at_k(rec, rel, k):
    rel_set = set(rel)
    return sum((1.0 / math.log2(i + 2)) for i, item in enumerate(rec[:k]) if item in rel_set)


def ndcg_at_k(rec, rel, k):
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    if ideal == 0:
        return 0.0
    return dcg_at_k(rec, rel, k) / ideal


def reciprocal_rank(rec, rel):
    rel_set = set(rel)
    for i, item in enumerate(rec, start=1):
        if item in rel_set:
            return 1.0 / i
    return 0.0


def category_diversity(rec_dict, item_categories, k=10):
    scores = []
    for u, items in rec_dict.items():
        cats = []
        for it in items[:k]:
            for c in item_categories.get(it, []):
                cats.append(c)
        if cats:
            scores.append(len(set(cats)) / len(cats))
    return float(np.mean(scores)) if scores else 0.0


def item_coverage(rec_dict, total_items, k=10):
    seen = set()
    for items in rec_dict.values():
        seen.update(items[:k])
    return len(seen) / max(total_items, 1)


def novelty_self_info(rec_dict, item_pop, k=10):
    total = 0.0
    for items in rec_dict.values():
        for it in items[:k]:
            p = item_pop.get(it, 1e-6)
            total += math.log2(1.0 / max(p, 1e-10))
    return total / max(len(rec_dict), 1)


def mean_item_popularity(rec_dict, item_pop, k=10):
    vals = []
    for items in rec_dict.values():
        for it in items[:k]:
            vals.append(item_pop.get(it, 0.0))
    return float(np.mean(vals)) if vals else 0.0


def evaluate_recommendations(rec_dict, val_df, item_categories, item_pop, total_items, k=10):
    """Todas las metricas de ranking + diversidad + novedad sobre rec_dict vs val_df."""
    user_rel = val_df.groupby('user')['item'].apply(set).to_dict()
    p_l, r_l, h_l, ap_l, ndcg_l, rr_l = [], [], [], [], [], []
    for u, rec in rec_dict.items():
        rel = user_rel.get(u, set())
        if not rel:
            continue
        p_l.append(precision_at_k(rec, rel, k))
        r_l.append(recall_at_k(rec, rel, k))
        h_l.append(hit_at_k(rec, rel, k))
        ap_l.append(average_precision_at_k(rec, rel, k))
        ndcg_l.append(ndcg_at_k(rec, rel, k))
        rr_l.append(reciprocal_rank(rec, rel))
    return {
        f'Precision@{k}': float(np.mean(p_l)) if p_l else 0.0,
        f'Recall@{k}':    float(np.mean(r_l)) if r_l else 0.0,
        f'Hit@{k}':       float(np.mean(h_l)) if h_l else 0.0,
        f'MAP@{k}':       float(np.mean(ap_l)) if ap_l else 0.0,
        f'nDCG@{k}':      float(np.mean(ndcg_l)) if ndcg_l else 0.0,
        'MRR':            float(np.mean(rr_l)) if rr_l else 0.0,
        'Diversity':      category_diversity(rec_dict, item_categories, k),
        'ItemCoverage':   item_coverage(rec_dict, total_items, k),
        'Novelty':        novelty_self_info(rec_dict, item_pop, k),
        'MeanPop':        mean_item_popularity(rec_dict, item_pop, k),
    }


def split_train_val(inter, frac=0.8, seed=RNG_SEED):
    """Split aleatorio (mantiene cobertura de usuarios)."""
    inter = inter.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    cut = int(len(inter) * frac)
    return inter.iloc[:cut].copy(), inter.iloc[cut:].copy()


def build_eval_inputs(train_df, total_items_in_data, item_meta):
    n_users = train_df['user'].nunique()
    pop_count = train_df['item'].value_counts().to_dict()
    item_pop = {i: c / n_users for i, c in pop_count.items()}
    item_categories = dict(zip(
        item_meta['item'],
        item_meta['categories'].apply(lambda x: x if isinstance(x, list) else [])))
    return item_pop, item_categories, total_items_in_data


# ===========================================================================
# 3. CodeCarbon
# ===========================================================================
try:
    import inspect as _inspect
    from codecarbon import OfflineEmissionsTracker, EmissionsTracker
    _CC_OK = True
except Exception as _e:
    print('Aviso: codecarbon no disponible al importar:', _e)
    _CC_OK = False

# Si torch no ve CUDA, desactivamos la deteccion de GPU en CodeCarbon (evita
# NVMLLibraryMismatchError) y medimos CPU+RAM.
if _CC_OK:
    try:
        _use_gpu_power = bool(torch and torch.cuda.is_available())
    except Exception:
        _use_gpu_power = False
    if not _use_gpu_power:
        try:
            import codecarbon.core.gpu as _ccgpu
            if hasattr(_ccgpu, 'is_gpu_details_available'):
                _ccgpu.is_gpu_details_available = lambda *a, **k: False
            print('CodeCarbon: deteccion de GPU desactivada -> se mide CPU+RAM.')
        except Exception as _e:
            print('Aviso: no se pudo ajustar la deteccion de GPU en CodeCarbon:', _e)
    else:
        print('CodeCarbon: GPU detectada, se incluira su consumo.')
    _valid_kwargs = (set(_inspect.signature(EmissionsTracker.__init__).parameters.keys())
                     | set(_inspect.signature(OfflineEmissionsTracker.__init__).parameters.keys()))


def make_tracker(name):
    kwargs = {
        'project_name':        name,
        'log_level':           'error',
        'save_to_file':        False,
        'tracking_mode':       'process',
        'country_iso_code':    COUNTRY_ISO,
        'allow_multiple_runs': True,
    }
    kwargs = {k: v for k, v in kwargs.items() if k in _valid_kwargs}
    return OfflineEmissionsTracker(**kwargs)


def emissions_data_to_dict(tracker):
    """Extrae el desglose de energia/potencia de la ultima medicion de CodeCarbon."""
    d = getattr(tracker, 'final_emissions_data', None)
    if d is None:
        return {}
    g = lambda a: getattr(d, a, None)
    return {
        'energy_kWh':     g('energy_consumed'),
        'cpu_energy_kWh': g('cpu_energy'),
        'gpu_energy_kWh': g('gpu_energy'),
        'ram_energy_kWh': g('ram_energy'),
        'duration_s':     g('duration'),
        'cpu_power_W':    g('cpu_power'),
        'gpu_power_W':    g('gpu_power'),
        'ram_power_W':    g('ram_power'),
        'emissions_rate': g('emissions_rate'),
        'gpu_model':      g('gpu_model'),
        'cpu_model':      g('cpu_model'),
        'gpu_count':      g('gpu_count'),
    }


# ===========================================================================
# 4. Baselines
# ===========================================================================
class RandomRecommender:
    """Recomienda K items aleatorios no vistos por el usuario."""

    def __init__(self, seed=RNG_SEED):
        self.rng = np.random.default_rng(seed)

    def fit(self, train_df):
        self.all_items = train_df['item'].unique()
        self.user_seen = train_df.groupby('user')['item'].apply(set).to_dict()
        return self

    def recommend(self, users, k=10):
        out = {}
        for u in users:
            seen = self.user_seen.get(u, set())
            candidates = np.array([i for i in self.all_items if i not in seen])
            self.rng.shuffle(candidates)
            out[u] = candidates[:k].tolist()
        return out


class MostPopularRecommender:
    """Recomienda los K items mas populares no vistos."""

    def fit(self, train_df):
        self.popular = train_df['item'].value_counts().index.tolist()
        self.user_seen = train_df.groupby('user')['item'].apply(set).to_dict()
        return self

    def recommend(self, users, k=10):
        out = {}
        for u in users:
            seen = self.user_seen.get(u, set())
            out[u] = [i for i in self.popular if i not in seen][:k]
        return out


# ===========================================================================
# 5. RecBole
# ===========================================================================
def _rb_name(name):
    # Prefijo para que RecBole NO matchee sus datasets built-in (p.ej. ml-100k trae
    # su propio KG de Freebase) y use SIEMPRE nuestros archivos atomicos.
    return 'gr_' + ''.join(ch if (ch.isalnum() or ch == '_') else '_' for ch in str(name))


def to_recbole_atomic(name, inter, kg, item_meta, out_root=None):
    out_root = out_root or str(BASE / 'data' / 'recbole')
    rb = _rb_name(name)
    out = Path(out_root) / rb
    out.mkdir(parents=True, exist_ok=True)

    inter_out = inter[['user', 'item', 'rating', 'timestamp']].copy()
    inter_out.columns = ['user_id:token', 'item_id:token', 'rating:float', 'timestamp:float']
    inter_out.to_csv(out / f'{rb}.inter', sep='\t', index=False)

    items_unique = inter['item'].unique()
    link = pd.DataFrame({'item_id:token': items_unique, 'entity_id:token': items_unique})
    link.to_csv(out / f'{rb}.link', sep='\t', index=False)

    kg_out = kg.copy()
    kg_out['head'] = kg_out['head'].astype(str)
    kg_out['tail'] = 'a_' + kg_out['tail'].astype(str)
    kg_out.columns = ['head_id:token', 'relation_id:token', 'tail_id:token']
    kg_out.to_csv(out / f'{rb}.kg', sep='\t', index=False)
    return out


def run_recbole_model(model_name, dataset_name, atomic_dir,
                      epochs=5, embedding_size=32, extra_config=None):
    """Entrena un modelo RecBole. Devuelve (rec_dict, train_time, infer_time, n_params)."""
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_model, get_trainer, init_seed
    from recbole.utils.case_study import full_sort_topk

    _argv_backup = sys.argv
    sys.argv = sys.argv[:1]
    n_params = None
    rb = Path(atomic_dir).name  # nombre prefijado (gr_<dataset>): fuerza usar nuestros archivos
    cfg_dict = {
        'data_path': str(Path(atomic_dir).parent),
        'dataset': rb,
        'model': model_name,
        'epochs': epochs,
        'embedding_size': embedding_size,
        'train_batch_size': 1024,
        'eval_batch_size': 1024,
        'topk': [K],
        'metrics': ['Recall', 'NDCG', 'Precision'],
        'valid_metric': f'NDCG@{K}',
        'load_col': {
            'inter': ['user_id', 'item_id', 'rating', 'timestamp'],
            'kg':    ['head_id', 'relation_id', 'tail_id'],
            'link':  ['item_id', 'entity_id'],
        },
        'eval_args': {
            'split': {'RS': [0.8, 0.1, 0.1]},
            'order': 'RO',
            'group_by': 'user',
            'mode': 'full',
        },
        'seed': RNG_SEED,
        'use_gpu': HAS_GPU,
        'device': DEVICE,
    }
    if extra_config:
        cfg_dict.update(extra_config)

    try:
        config = Config(model=model_name, dataset=rb, config_dict=cfg_dict)
        init_seed(config['seed'], config['reproducibility'])
        dataset = create_dataset(config)
        train_data, valid_data, test_data = data_preparation(config, dataset)

        model = get_model(config['model'])(config, train_data._dataset).to(config['device'])
        try:
            n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        except Exception:
            n_params = None
        trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)

        t0 = time.time()
        trainer.fit(train_data, valid_data, saved=False, show_progress=False)
        train_time = time.time() - t0

        t0 = time.time()
        uid_field = dataset.uid_field
        user_tokens = dataset.field2id_token[uid_field][1:]
        uid_series = dataset.token2id(uid_field, user_tokens)
        # Filtra usuarios SIN historial de entrenamiento. En datasets ralos (p.ej.
        # lastfm-2k) el split deja usuarios sin train -> RecBole crashea en full_sort
        # con full_like(None). Esos usuarios no son recomendables de todas formas.
        try:
            _hist = test_data.uid2history_item
            uid_series = np.array([int(u) for u in uid_series
                                   if _hist[int(u)] is not None and len(_hist[int(u)]) > 0])
        except Exception as _e:
            print('     [aviso] no se pudo filtrar usuarios sin historial:', _e)
        # Evaluacion por LOTES de usuarios: acota memoria (evita OOM en datasets grandes).
        # Tolerante a usuarios problematicos: si un lote falla (p.ej. full_like(None) por
        # usuarios sin historial en lastfm-2k), reintenta usuario por usuario y descarta
        # solo los que fallan, en vez de tumbar todo el modelo.
        _iid_parts, _ok_uids = [], []
        for _i in range(0, len(uid_series), EVAL_USER_BATCH):
            _chunk = np.asarray(uid_series[_i:_i + EVAL_USER_BATCH])
            try:
                _, _iid = full_sort_topk(_chunk, model, test_data, k=K, device=config['device'])
                _iid_parts.append(_iid.cpu().numpy()); _ok_uids.append(_chunk)
            except Exception:
                for _u in _chunk:
                    try:
                        _, _iid = full_sort_topk(np.array([int(_u)]), model, test_data,
                                                 k=K, device=config['device'])
                        _iid_parts.append(_iid.cpu().numpy()); _ok_uids.append(np.array([int(_u)]))
                    except Exception:
                        pass
        if _iid_parts:
            topk_iid = np.concatenate(_iid_parts, axis=0)
            uid_series = np.concatenate(_ok_uids)
        else:
            raise RuntimeError('full_sort fallo para todos los usuarios (revisa el dataset/modelo).')
        infer_time = time.time() - t0

        rec_dict = {}
        iid_field = dataset.iid_field
        for u_internal, items_internal in zip(uid_series, topk_iid):
            u_token = dataset.id2token(uid_field, u_internal)
            items_token = [dataset.id2token(iid_field, i) for i in items_internal]
            try:
                rec_dict[int(u_token)] = [int(t) for t in items_token]
            except (ValueError, TypeError):
                rec_dict[u_token] = list(items_token)
    finally:
        sys.argv = _argv_backup

    return rec_dict, train_time, infer_time, n_params


# ===========================================================================
# 6. SSLRec (via subprocess)
# ===========================================================================
import subprocess
try:
    import yaml
except Exception:
    yaml = None

SSLREC_DIR = BASE / 'SSLRec'
SSLREC_REPO = 'https://github.com/HKUDS/SSLRec.git'

# Driver que replica main.py de SSLRec, vuelca metricas + n_params + (best-effort)
# top-K de recomendaciones por usuario a JSON.
_SSLREC_DRIVER_LINES = [
    'import json',
    'from config.configurator import configs',
    'from trainer.trainer import init_seed',
    'from models.bulid_model import build_model',
    'from trainer.logger import Logger',
    'from data_utils.build_data_handler import build_data_handler',
    'from trainer.build_trainer import build_trainer',
    'init_seed()',
    'dh = build_data_handler(); dh.load_data()',
    "model = build_model(dh).to(configs['device'])",
    'trainer = build_trainer(dh, Logger())',
    'best = trainer.train(model)',
    'res = trainer.test(best)',
    "ks = configs['test']['k']",
    'out = {}',
    'for _m, _arr in res.items():',
    '    try: _vals = [float(x) for x in list(_arr)]',
    '    except Exception: _vals = [float(_arr)]',
    '    out[_m] = {int(k): v for k, v in zip(ks, _vals)}',
    'try:',
    "    out['_n_params'] = int(sum(p.numel() for p in best.parameters() if p.requires_grad))",
    'except Exception:',
    "    out['_n_params'] = None",
    "json.dump(out, open('_gr_result.json', 'w'))",
    '# best-effort: top-K recomendaciones por usuario (mismo protocolo que la metrica)',
    'try:',
    '    import torch as _t',
    '    best.eval()',
    '    _metric = trainer.metric',
    '    _topk = max(ks)',
    '    _recs = {}',
    '    with _t.no_grad():',
    '        for tem in dh.test_dataloader:',
    "            batch = list(map(lambda x: x.long().to(configs['device']), tem))",
    '            pred = best.full_predict(batch)',
    '            tu = batch[0]',
    '            pred = _metric._mask_history_pos(pred, tu, dh.test_dataloader)',
    '            _, rate = _t.topk(pred, k=_topk)',
    '            for _u, _its in zip(tu.cpu().tolist(), rate.cpu().tolist()):',
    '                _recs[int(_u)] = [int(i) for i in _its]',
    "    json.dump(_recs, open('_gr_recs.json', 'w'))",
    'except Exception as _e:',
    "    open('_gr_recs_error.txt', 'w').write(repr(_e))",
    "print('GR_DRIVER_OK')",
]


def ensure_sslrec():
    """Clona SSLRec (una vez), aplica parches de compatibilidad y escribe el driver."""
    if not SSLREC_DIR.exists():
        print('Clonando SSLRec...')
        subprocess.run(['git', 'clone', '--depth', '1', SSLREC_REPO, str(SSLREC_DIR)], check=True)

    # Parche: data handler KG solo conoce mind/alibaba-fashion/last-fm -> predir por defecto.
    _dh = SSLREC_DIR / 'data_utils' / 'data_handler_kg.py'
    _t = _dh.read_text(encoding='utf-8')
    if 'GR_PATCH_PREDIR' not in _t:
        _ls = _t.splitlines()
        for _i, _l in enumerate(_ls):
            if "if configs['data']['name'] == 'mind':" in _l:
                _ind = _l[:len(_l) - len(_l.lstrip())]
                _ls.insert(_i, _ind + "predir = './datasets/kg/' + configs['data']['name'] + '_kg/'  # GR_PATCH_PREDIR")
                break
        _dh.write_text(chr(10).join(_ls), encoding='utf-8')

    # Shim torch_scatter (sin instalar torch-scatter, problematico en torch 2.x/py3.12).
    _shim = [
        'import torch',
        '',
        'def _broadcast(index, src, dim):',
        '    if dim < 0:',
        '        dim = src.dim() + dim',
        '    shape = [1] * src.dim()',
        '    shape[dim] = -1',
        '    return index.view(shape).expand_as(src)',
        '',
        'def scatter_sum(src, index, dim=-1, out=None, dim_size=None):',
        '    idx = _broadcast(index, src, dim)',
        '    d = dim if dim >= 0 else src.dim() + dim',
        '    if dim_size is None:',
        '        dim_size = int(index.max()) + 1 if index.numel() > 0 else 0',
        '    size = list(src.size()); size[d] = dim_size',
        '    res = src.new_zeros(size)',
        '    res.scatter_add_(d, idx, src)',
        '    return res',
        '',
        'def scatter_add(src, index, dim=-1, out=None, dim_size=None):',
        '    return scatter_sum(src, index, dim, out, dim_size)',
        '',
        'def scatter_mean(src, index, dim=-1, out=None, dim_size=None):',
        '    s = scatter_sum(src, index, dim, None, dim_size)',
        '    cnt = scatter_sum(torch.ones_like(src), index, dim, None, dim_size).clamp(min=1)',
        '    return s / cnt',
        '',
        'def _softmax(src, index, dim, dim_size):',
        '    idx = _broadcast(index, src, dim)',
        '    d = dim if dim >= 0 else src.dim() + dim',
        '    if dim_size is None:',
        '        dim_size = int(index.max()) + 1 if index.numel() > 0 else 0',
        '    size = list(src.size()); size[d] = dim_size',
        "    mx = src.new_full(size, float('-inf'))",
        "    mx.scatter_reduce_(d, idx, src, reduce='amax', include_self=True)",
        '    mx_g = mx.gather(d, idx)',
        '    out = (src - mx_g).exp()',
        '    sm = scatter_sum(out, index, dim, None, dim_size)',
        '    sm_g = sm.gather(d, idx) + 1e-16',
        '    return out / sm_g',
        '',
        'def scatter_softmax(src, index, dim=-1, dim_size=None):',
        '    return _softmax(src, index, dim, dim_size)',
        '',
        'def geometric_softmax(src, index, dim=0, dim_size=None):',
        '    return _softmax(src, index, dim, dim_size)',
    ]
    (SSLREC_DIR / 'torch_scatter.py').write_text(chr(10).join(_shim))

    # KGRec usa torch_geometric.utils.softmax (dim=0) -> redirige al shim.
    _kr = SSLREC_DIR / 'models' / 'kg' / 'kgrec.py'
    if _kr.exists():
        _kt = _kr.read_text(encoding='utf-8')
        if 'from torch_geometric.utils import softmax as scatter_softmax' in _kt:
            _kt = _kt.replace('from torch_geometric.utils import softmax as scatter_softmax',
                              'from torch_scatter import geometric_softmax as scatter_softmax')
            _kr.write_text(_kt, encoding='utf-8')

    # DiffKG: datasets_diff.py usa torch sin importarlo (bug de SSLRec).
    _dd = SSLREC_DIR / 'data_utils' / 'datasets_diff.py'
    if _dd.exists():
        _ddt = _dd.read_text(encoding='utf-8')
        if not any(l.strip() == 'import torch' for l in _ddt.splitlines()):
            _dd.write_text('import torch\n' + _ddt, encoding='utf-8')

    (SSLREC_DIR / '_gr_driver.py').write_text(chr(10).join(_SSLREC_DRIVER_LINES))
    return SSLREC_DIR


def to_sslrec_format(name, train_df, val_df, kg):
    """Convierte (train, val, kg) al formato KGAT/SSLRec con IDs contiguos.
    Guarda tambien id_maps.json para mapear los IDs internos de vuelta a los originales."""
    out = SSLREC_DIR / 'datasets' / 'kg' / (name + '_kg')
    out.mkdir(parents=True, exist_ok=True)
    users = sorted(train_df['user'].unique().tolist())
    items = sorted(set(train_df['item'].unique()).union(val_df['item'].unique()))
    u2i = {u: k for k, u in enumerate(users)}
    i2i = {it: k for k, it in enumerate(items)}
    n_items = len(items)
    kgf = kg[kg['head'].isin(i2i)].copy()
    ent_map = dict(i2i); nxt = n_items
    for t in kgf['tail']:
        if t not in ent_map:
            ent_map[t] = nxt; nxt += 1
    rels = sorted(kgf['relation'].astype(str).unique().tolist())
    r2i = {r: k for k, r in enumerate(rels)}

    def write_cf(df, path):
        df = df[df['user'].isin(u2i) & df['item'].isin(i2i)]
        with open(path, 'w') as f:
            for u, grp in df.groupby('user'):
                its = [str(i2i[it]) for it in dict.fromkeys(grp['item'])]
                f.write(str(u2i[u]) + ' ' + ' '.join(its) + '\n')

    write_cf(train_df, out / 'train.txt')
    write_cf(val_df,   out / 'test.txt')
    with open(out / 'kg_final.txt', 'w') as f:
        for h, r, t in zip(kgf['head'], kgf['relation'].astype(str), kgf['tail']):
            f.write('%d %d %d\n' % (ent_map[h], r2i[r], ent_map[t]))

    # inversos para mapear las recomendaciones de vuelta a IDs originales
    id_maps = {
        'user_inv': {str(v): (int(k) if isinstance(k, (int, np.integer)) else k) for k, v in u2i.items()},
        'item_inv': {str(v): (int(k) if isinstance(k, (int, np.integer)) else k) for k, v in i2i.items()},
    }
    json.dump(id_maps, open(out / 'id_maps.json', 'w'))
    return out, dict(n_users=len(users), n_items=n_items, n_entities=nxt, n_relations=len(rels))


def patch_sslrec_yaml(model_name, dataset_name, epochs, overrides=None):
    """Sobreescribe el YAML del modelo. `overrides` aplica hiperparametros:
    'lr'/'learning_rate' -> optimizer.lr; el resto (incl. embedding_size) -> model.<key>."""
    yml = SSLREC_DIR / 'config' / 'modelconf' / (model_name.lower() + '.yml')
    cfg = yaml.safe_load(open(yml, encoding='utf-8'))
    cfg.setdefault('data', {})['name'] = dataset_name
    cfg['data']['type'] = 'kg'
    cfg.setdefault('train', {})['epoch'] = epochs
    cfg['train']['save_model'] = False
    cfg.setdefault('test', {})['metrics'] = ['recall', 'ndcg']
    cfg['test']['k'] = [K, 20]
    cfg.setdefault('model', {})['embedding_size'] = DEFAULT_EMB
    cfg.setdefault('optimizer', {})
    for key, val in (overrides or {}).items():
        if key in ('lr', 'learning_rate'):
            cfg['optimizer']['lr'] = val
        else:
            cfg['model'][key] = val
    yaml.safe_dump(cfg, open(yml, 'w', encoding='utf-8'))


def run_sslrec_model(model_name, dataset_name, train_df, val_df, kg, epochs=None, overrides=None):
    """Entrena un modelo SSLRec via subprocess.
    Devuelve (metrics_dict, train_time, n_params, rec_dict_o_None)."""
    ensure_sslrec()
    epochs = epochs or SSLREC_EPOCHS
    ds_dir, _stats = to_sslrec_format(dataset_name, train_df, val_df, kg)
    patch_sslrec_yaml(model_name, dataset_name, epochs, overrides=overrides)

    res_file = SSLREC_DIR / '_gr_result.json'
    recs_file = SSLREC_DIR / '_gr_recs.json'
    for f in (res_file, recs_file):
        if f.exists():
            f.unlink()

    t0 = time.time()
    proc = subprocess.run(
        ['python', '_gr_driver.py', '--model', model_name.lower(), '--device', DEVICE, '--cuda', '0'],
        cwd=str(SSLREC_DIR), capture_output=True, text=True)
    train_time = time.time() - t0

    if not res_file.exists():
        tail = (proc.stdout or '')[-1200:] + '\n--- stderr ---\n' + (proc.stderr or '')[-1200:]
        raise RuntimeError('SSLRec no produjo _gr_result.json.\n' + tail)

    res = _safe_json(res_file)
    recall = res.get('recall', {}).get(str(K), float('nan'))
    ndcg = res.get('ndcg', {}).get(str(K), float('nan'))
    n_params = res.get('_n_params', None)
    metrics = {f'Recall@{K}': recall, f'nDCG@{K}': ndcg}

    # mapear recomendaciones internas -> IDs originales (best-effort)
    rec_dict = None
    if recs_file.exists():
        try:
            internal = _safe_json(recs_file)
            id_maps = _safe_json(ds_dir / 'id_maps.json')
            uinv = id_maps.get('user_inv', {}); iinv = id_maps.get('item_inv', {})
            rec_dict = {}
            for u_int, items_int in internal.items():
                u = uinv.get(str(u_int), u_int)
                rec_dict[u] = [iinv.get(str(i), i) for i in items_int]
        except Exception as e:
            print('     [aviso] no se pudieron mapear recs de SSLRec:', e)
            rec_dict = None
    return metrics, train_time, n_params, rec_dict


def _safe_json(path):
    with open(path) as f:
        return json.load(f)


# ===========================================================================
# 7. Registros de modelos (familias / framework / config)
# ===========================================================================
BASELINE_MODELS = ['Random', 'MostPopular']
RECBOLE_MODELS = ['CKE', 'KTUP', 'MKR', 'CFKG', 'RippleNet', 'KGCN', 'KGNNLS']
SSLREC_MODELS = ['KGIN', 'KGCL', 'KGRec', 'DiffKG']
ALL_MODELS = BASELINE_MODELS + RECBOLE_MODELS + SSLREC_MODELS

MODEL_FAMILY = {
    'Random': 'Trivial', 'MostPopular': 'Trivial',
    'CKE': 'Embedding', 'KTUP': 'Embedding', 'CFKG': 'Embedding',
    'MKR': 'Multi-task',
    'RippleNet': 'Propagacion',
    'KGCN': 'GNN', 'KGNNLS': 'GNN', 'KGIN': 'GNN',
    'KGCL': 'Contrastivo', 'KGRec': 'Auto-supervisado', 'DiffKG': 'Difusion',
}
MODEL_FRAMEWORK = {m: 'propio' for m in BASELINE_MODELS}
MODEL_FRAMEWORK.update({m: 'RecBole' for m in RECBOLE_MODELS})
MODEL_FRAMEWORK.update({m: 'SSLRec' for m in SSLREC_MODELS})

RECBOLE_MODEL_CONFIG = {
    'CKE':       {'epochs': DEFAULT_EPOCHS, 'embedding_size': DEFAULT_EMB, 'learning_rate': 1e-3},
    'KTUP':      {'epochs': DEFAULT_EPOCHS, 'embedding_size': DEFAULT_EMB, 'learning_rate': 1e-3},
    'MKR':       {'epochs': DEFAULT_EPOCHS, 'embedding_size': 32, 'learning_rate': 2e-3, 'train_batch_size': 256},
    'CFKG':      {'epochs': DEFAULT_EPOCHS, 'embedding_size': DEFAULT_EMB, 'learning_rate': 1e-3},
    'RippleNet': {'epochs': DEFAULT_EPOCHS, 'embedding_size': DEFAULT_EMB, 'learning_rate': 1e-2},
    'KGCN':      {'epochs': DEFAULT_EPOCHS, 'embedding_size': DEFAULT_EMB, 'learning_rate': 2e-3},
    'KGNNLS':    {'epochs': DEFAULT_EPOCHS, 'embedding_size': DEFAULT_EMB, 'learning_rate': 2e-3},
}

_NAN = float('nan')


# ===========================================================================
# 8. RunStore: guardado incremental / resumible
# ===========================================================================
_MET = [f'Precision@{K}', f'Recall@{K}', f'Hit@{K}', f'MAP@{K}', f'nDCG@{K}',
        'MRR', 'Diversity', 'ItemCoverage', 'Novelty', 'MeanPop']
_ENERGY = ['energy_kWh', 'cpu_energy_kWh', 'gpu_energy_kWh', 'ram_energy_kWh',
           'duration_s', 'cpu_power_W', 'gpu_power_W', 'ram_power_W', 'emissions_rate',
           'gpu_model', 'cpu_model', 'gpu_count']
RESULT_COLUMNS = (
    ['run_id', 'timestamp', 'dataset', 'model', 'family', 'framework', 'seed', 'tag', 'status', 'error']
    + _MET
    + ['CO2_kg', 'CO2_mg', 'nDCG_per_gCO2', 'TrainTime_s', 'InferTime_s', 'n_params']
    + _ENERGY
    + [f'sslrec_Recall@{K}', f'sslrec_nDCG@{K}', 'country_iso', 'torch_version', 'config_json', 'recs_file']
)


def mount_drive_results(subdir='GreenRecSys/H3'):
    """Devuelve un directorio persistente para resultados (Drive en Colab, ./results local)."""
    if IN_COLAB:
        try:
            from google.colab import drive
            drive.mount('/content/drive')
            p = Path('/content/drive/MyDrive') / subdir
        except Exception as e:
            print('Aviso: no se pudo montar Drive, se usa disco local:', e)
            p = BASE / 'results'
    else:
        p = BASE / 'results'
    p.mkdir(parents=True, exist_ok=True)
    print('Resultados ->', p)
    return p


def _coerce_items(items):
    out = []
    for x in items:
        if isinstance(x, (int, np.integer)):
            out.append(int(x))
        elif isinstance(x, (float, np.floating)):
            out.append(int(x))
        else:
            out.append(str(x))
    return out


class RunStore:
    """Almacen append-only de resultados + recomendaciones, resumible entre sesiones."""

    def __init__(self, results_dir, csv_name='h3_results.csv'):
        self.dir = Path(results_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.csv = self.dir / csv_name
        self.recs_dir = self.dir / 'recs'
        self.recs_dir.mkdir(parents=True, exist_ok=True)

    def done(self, dataset, model, seed=RNG_SEED, tag=''):
        """True si ya existe una corrida exitosa (status=ok) para (dataset, model, seed, tag)."""
        if not self.csv.exists():
            return False
        try:
            df = pd.read_csv(self.csv)
        except Exception:
            return False
        if not len(df):
            return False
        m = (df['dataset'] == dataset) & (df['model'] == model)
        if 'status' in df.columns:
            m = m & (df['status'] == 'ok')
        if 'seed' in df.columns:
            m = m & (df['seed'] == seed)
        if 'tag' in df.columns:
            m = m & (df['tag'].fillna('') == tag)
        elif tag:
            return False
        return bool(m.any())

    def append(self, row):
        """Append robusto y resistente a cambios de esquema (escritura atomica)."""
        df_new = pd.DataFrame([row])
        if self.csv.exists():
            try:
                old = pd.read_csv(self.csv)
            except Exception:
                old = pd.DataFrame()
            df = pd.concat([old, df_new], ignore_index=True)
        else:
            df = df_new
        cols = [c for c in RESULT_COLUMNS if c in df.columns] + \
               [c for c in df.columns if c not in RESULT_COLUMNS]
        tmp = self.csv.with_suffix('.tmp')
        df[cols].to_csv(tmp, index=False)
        os.replace(tmp, self.csv)

    def save_recs(self, dataset, model, seed, rec_dict, tag=''):
        suffix = ('__' + ''.join(ch if ch.isalnum() else '_' for ch in tag)) if tag else ''
        fn = f'{dataset}__{model}__s{seed}{suffix}.json.gz'
        p = self.recs_dir / fn
        payload = {str(u): _coerce_items(items) for u, items in rec_dict.items()}
        with gzip.open(p, 'wt', encoding='utf-8') as f:
            json.dump(payload, f)
        return str(p.relative_to(self.dir))

    def load(self):
        return pd.read_csv(self.csv) if self.csv.exists() else pd.DataFrame()

    def load_recs(self, recs_file):
        p = self.dir / recs_file
        with gzip.open(p, 'rt', encoding='utf-8') as f:
            return json.load(f)


# ===========================================================================
# 9. Orquestador: run_and_log
# ===========================================================================
def run_and_log(model_name, dataset_name, train_df, val_df, item_meta, kg, store,
                seed=RNG_SEED, save_recs=True, recbole_config=None, sslrec_overrides=None,
                sslrec_epochs=None, tag='', skip_if_done=True, verbose=True):
    """Corre un (modelo, dataset, seed, tag), captura TODO y lo guarda en `store`.
    Si ya existe una corrida exitosa con ese tag, la salta (resume).
    `tag` distingue variantes del mismo modelo (p.ej. fine-tuning OFAT)."""
    if skip_if_done and store.done(dataset_name, model_name, seed, tag):
        if verbose:
            print(f'  = {model_name}@{dataset_name} [{tag or "base"}] ya hecho, se salta.')
        return None

    family = MODEL_FAMILY.get(model_name, '?')
    framework = MODEL_FRAMEWORK.get(model_name, '?')
    val_users = val_df['user'].unique().tolist()
    item_pop, item_cats, total_items = build_eval_inputs(
        train_df, train_df['item'].nunique(), item_meta)

    row = {
        'run_id': uuid.uuid4().hex[:12],
        'timestamp': datetime.datetime.utcnow().isoformat(timespec='seconds'),
        'dataset': dataset_name, 'model': model_name, 'family': family,
        'framework': framework, 'seed': seed, 'tag': tag, 'status': 'ok', 'error': '',
        'country_iso': COUNTRY_ISO, 'torch_version': _torch_version(),
    }

    tracker = None
    try:
        tracker = make_tracker(f'{dataset_name}-{model_name}')
        tracker.start()
    except Exception as e:
        if verbose:
            print(f'     [aviso] tracker CO2 no disponible ({type(e).__name__})')
        tracker = None

    t0 = time.time()
    rec_dict = None
    sslrec_metrics = None
    n_params = None
    infer_time = 0.0
    try:
        if model_name == 'Random':
            rec_dict = RandomRecommender(seed=seed).fit(train_df).recommend(val_users, k=K)
            train_time = time.time() - t0; n_params = 0
        elif model_name == 'MostPopular':
            rec_dict = MostPopularRecommender().fit(train_df).recommend(val_users, k=K)
            train_time = time.time() - t0; n_params = 0
        elif model_name in SSLREC_MODELS:
            row['config_json'] = json.dumps(sslrec_overrides or {})
            sslrec_metrics, train_time, n_params, rec_dict = run_sslrec_model(
                model_name, dataset_name, train_df, val_df, kg,
                epochs=sslrec_epochs, overrides=sslrec_overrides)
        else:
            atomic_dir = to_recbole_atomic(dataset_name, train_df, kg, item_meta)
            cfg = dict(RECBOLE_MODEL_CONFIG.get(model_name, {}))
            if recbole_config:
                cfg.update(recbole_config)
            row['config_json'] = json.dumps(cfg)
            extra = {k: v for k, v in cfg.items() if k not in ('epochs', 'embedding_size')}
            rec_dict, train_time, infer_time, n_params = run_recbole_model(
                model_name, dataset_name, atomic_dir,
                epochs=cfg.get('epochs', 5), embedding_size=cfg.get('embedding_size', 32),
                extra_config=extra)
    except Exception as e:
        if tracker is not None:
            try:
                tracker.stop()
            except Exception:
                pass
        row['status'] = 'error'
        row['error'] = str(e)[:300]
        store.append(row)
        if verbose:
            print(f'     [!] {model_name}@{dataset_name} fallo: {str(e)[:140]}')
        return row

    # detener tracker + desglose de energia
    co2 = float('nan'); ed = {}
    if tracker is not None:
        try:
            c = tracker.stop()
            co2 = float(c) if c is not None else float('nan')
            ed = emissions_data_to_dict(tracker)
        except Exception:
            pass

    # metricas: preferimos NUESTRO evaluador sobre rec_dict (comparable entre todos);
    # si SSLRec no entrego recs, usamos su auto-reporte (solo Recall/nDCG).
    if rec_dict:
        metrics = evaluate_recommendations(rec_dict, val_df, item_cats, item_pop, total_items, k=K)
    elif sslrec_metrics is not None:
        metrics = {f'Precision@{K}': _NAN, f'Recall@{K}': sslrec_metrics.get(f'Recall@{K}', _NAN),
                   f'Hit@{K}': _NAN, f'MAP@{K}': _NAN, f'nDCG@{K}': sslrec_metrics.get(f'nDCG@{K}', _NAN),
                   'MRR': _NAN, 'Diversity': _NAN, 'ItemCoverage': _NAN, 'Novelty': _NAN, 'MeanPop': _NAN}
    else:
        metrics = {}

    # auto-reporte de SSLRec (para contraste con nuestro evaluador)
    if sslrec_metrics is not None:
        row[f'sslrec_Recall@{K}'] = sslrec_metrics.get(f'Recall@{K}', _NAN)
        row[f'sslrec_nDCG@{K}'] = sslrec_metrics.get(f'nDCG@{K}', _NAN)

    co2_g = co2 * 1e3
    ndcg = metrics.get(f'nDCG@{K}', float('nan'))
    eff = (ndcg / co2_g) if (co2_g and co2_g > 0 and ndcg == ndcg) else float('nan')
    row.update(metrics)
    row.update({
        'CO2_kg': co2, 'CO2_mg': co2 * 1e6, 'nDCG_per_gCO2': eff,
        'TrainTime_s': round(train_time, 3), 'InferTime_s': round(infer_time, 3),
        'n_params': n_params,
    })
    row.update(ed)

    if save_recs and rec_dict:
        try:
            row['recs_file'] = store.save_recs(dataset_name, model_name, seed, rec_dict, tag=tag)
        except Exception as e:
            if verbose:
                print('     [aviso] no se pudieron guardar recs:', e)

    store.append(row)
    if verbose:
        _nd = metrics.get(f'nDCG@{K}', float('nan'))
        print(f'  ok {model_name}@{dataset_name}: nDCG@{K}={_nd:.4f} '
              f'CO2={co2 * 1e6:.1f}mg t={train_time:.1f}s params={n_params}')
    return row


# ===========================================================================
# 10. Ejemplos legibles de recomendaciones (titulos)
# ===========================================================================
def recommendation_examples(store, dataset, item_meta, models=None, n_users=3,
                            k=K, seed=RNG_SEED):
    """Construye ejemplos legibles: para n_users usuarios, los titulos top-k
    recomendados por cada modelo. Devuelve un DataFrame (usuario x modelo)."""
    id2title = dict(zip(item_meta['item'], item_meta['title']))
    df = store.load()
    if not len(df):
        return pd.DataFrame()
    sub = df[(df['dataset'] == dataset) & (df['recs_file'].notna())]
    if models:
        sub = sub[sub['model'].isin(models)]
    recs_by_model = {}
    for _, r in sub.iterrows():
        try:
            recs_by_model[r['model']] = store.load_recs(r['recs_file'])
        except Exception:
            continue
    if not recs_by_model:
        return pd.DataFrame()
    # usuarios comunes a todos los modelos disponibles
    common = None
    for d in recs_by_model.values():
        ks = set(d.keys())
        common = ks if common is None else (common & ks)
    common = sorted(common, key=lambda x: str(x))[:n_users]

    def titles(model, u):
        items = recs_by_model[model].get(str(u), recs_by_model[model].get(u, []))[:k]
        out = []
        for it in items:
            try:
                key = int(it)
            except Exception:
                key = it
            out.append(str(id2title.get(key, it)))
        return out

    rows = []
    for u in common:
        row = {'user': u}
        for m in recs_by_model:
            row[m] = ' | '.join(titles(m, u))
        rows.append(row)
    return pd.DataFrame(rows).set_index('user')


# ===========================================================================
# 11. Estudio del costo de fine-tuning (sensibilidad por hiperparametro, OFAT)
# ===========================================================================
# Para cada modelo: hiperparametros clave con 3 valores y su valor por defecto
# ('base'). El barrido OFAT (one-factor-at-a-time) corre el baseline + los
# valores != base de cada hiperparametro -> 1 + 2*H corridas por modelo.
# Las claves RecBole son del config de RecBole; las de SSLRec, del YAML del modelo.
FINETUNE_GRID = {
    # --- RecBole: embedding / multi-task ---
    'CKE': {
        'learning_rate':    {'base': 1e-3, 'values': [1e-4, 1e-3, 1e-2]},
        'embedding_size':   {'base': 64,   'values': [32, 64, 128]},
        'kg_embedding_size': {'base': 64,  'values': [32, 64, 128]},
    },
    'KTUP': {
        'learning_rate':  {'base': 1e-3, 'values': [1e-4, 1e-3, 1e-2]},
        'embedding_size': {'base': 64,   'values': [32, 64, 128]},
        'train_rec_step': {'base': 5,    'values': [3, 5, 8]},
    },
    'MKR': {
        'learning_rate':     {'base': 2e-3, 'values': [5e-4, 2e-3, 5e-3]},
        'embedding_size':    {'base': 32,   'values': [16, 32, 64]},
        'kg_embedding_size': {'base': 64,   'values': [32, 64, 128]},
    },
    'CFKG': {
        'learning_rate':  {'base': 1e-3, 'values': [1e-4, 1e-3, 1e-2]},
        'embedding_size': {'base': 64,   'values': [32, 64, 128]},
        'loss_function':  {'base': 'inner_product', 'values': ['inner_product', 'transe']},
    },
    # --- RecBole: propagacion / GNN ---
    'RippleNet': {
        'learning_rate':  {'base': 1e-2, 'values': [1e-3, 1e-2, 5e-2]},
        'embedding_size': {'base': 64,   'values': [32, 64, 128]},
        'n_hop':          {'base': 2,    'values': [1, 2, 3]},
        'n_memory':       {'base': 16,   'values': [8, 16, 32]},
    },
    'KGCN': {
        'learning_rate':  {'base': 2e-3, 'values': [5e-4, 2e-3, 1e-2]},
        'embedding_size': {'base': 64,   'values': [32, 64, 128]},
        'n_iter':         {'base': 1,    'values': [1, 2, 3]},
        'aggregator':     {'base': 'sum', 'values': ['sum', 'concat', 'neighbor']},
    },
    'KGNNLS': {
        'learning_rate':  {'base': 2e-3, 'values': [5e-4, 2e-3, 1e-2]},
        'embedding_size': {'base': 64,   'values': [32, 64, 128]},
        'n_iter':         {'base': 1,    'values': [1, 2, 3]},
        'ls_weight':      {'base': 1.0,  'values': [0.1, 0.5, 1.0]},
    },
    # --- SSLRec (claves del YAML del modelo) ---
    'KGIN': {
        'learning_rate':  {'base': 1e-4, 'values': [1e-4, 1e-3, 1e-2]},
        'embedding_size': {'base': 64,   'values': [32, 64, 128]},
        'layer_num':      {'base': 2,    'values': [1, 2, 3]},
        'n_factors':      {'base': 4,    'values': [2, 4, 8]},
    },
    'KGCL': {
        'learning_rate':  {'base': 1e-3, 'values': [1e-4, 1e-3, 1e-2]},
        'embedding_size': {'base': 64,   'values': [32, 64, 128]},
        'tau':            {'base': 0.2,  'values': [0.1, 0.2, 0.5]},
        'cl_weight':      {'base': 0.1,  'values': [0.01, 0.1, 1.0]},
    },
    'KGRec': {
        'learning_rate':  {'base': 1e-4, 'values': [1e-4, 1e-3, 1e-2]},
        'embedding_size': {'base': 64,   'values': [32, 64, 128]},
        'tau':            {'base': 0.2,  'values': [0.1, 0.2, 0.5]},
        'cl_coef':        {'base': 1e-3, 'values': [1e-4, 1e-3, 1e-2]},
    },
    'DiffKG': {
        'learning_rate':  {'base': 1e-3, 'values': [1e-4, 1e-3, 1e-2]},
        'embedding_size': {'base': 64,   'values': [32, 64, 128]},
        'steps':          {'base': 5,    'values': [3, 5, 10]},
        'noise_scale':    {'base': 0.1,  'values': [0.05, 0.1, 0.2]},
    },
}


def run_ofat_sweep(model_name, dataset_name, train_df, val_df, item_meta, kg, store,
                   sslrec_epochs=None, verbose=True):
    """Barrido OFAT del costo de fine-tuning de un modelo sobre un dataset.
    Corre el baseline (tag='base') + cada valor != base de cada hiperparametro
    (tag='<hp>=<valor>'). Guarda todo en `store` (resumible). No guarda recs (solo metricas)."""
    grid = FINETUNE_GRID.get(model_name, {})
    if not grid:
        if verbose:
            print(f'  (sin grid de fine-tuning para {model_name}; se omite)')
        return
    is_sslrec = model_name in SSLREC_MODELS

    # baseline (config por defecto del modelo)
    run_and_log(model_name, dataset_name, train_df, val_df, item_meta, kg, store,
                tag='base', save_recs=False, sslrec_epochs=sslrec_epochs, verbose=verbose)

    for hp, spec in grid.items():
        base = spec['base']
        for v in spec['values']:
            if v == base:
                continue
            tag = f'{hp}={v}'
            if is_sslrec:
                run_and_log(model_name, dataset_name, train_df, val_df, item_meta, kg, store,
                            tag=tag, sslrec_overrides={hp: v}, save_recs=False,
                            sslrec_epochs=sslrec_epochs, verbose=verbose)
            else:
                run_and_log(model_name, dataset_name, train_df, val_df, item_meta, kg, store,
                            tag=tag, recbole_config={hp: v}, save_recs=False, verbose=verbose)


def finetuning_sensitivity(store, dataset, metric='nDCG@10'):
    """A partir de un barrido OFAT, calcula sensibilidad y costo de fine-tuning por modelo.
    Devuelve (df_por_hiperparametro, df_resumen_por_modelo)."""
    df = store.load()
    if not len(df):
        return pd.DataFrame(), pd.DataFrame()
    df = df[(df['dataset'] == dataset) & (df['status'] == 'ok')].copy()
    df['tag'] = df['tag'].fillna('')
    rows_hp, rows_model = [], []
    for model in df['model'].unique():
        sub = df[df['model'] == model]
        base = sub[sub['tag'] == 'base']
        if not len(base):
            continue
        base_ndcg = float(base[metric].iloc[0])
        co2_total = float(sub['CO2_mg'].sum())
        grid = FINETUNE_GRID.get(model, {})
        best = base_ndcg
        n_hp = len(grid)
        prod = 1
        for hp, spec in grid.items():
            vals = spec['values']
            prod *= len(vals)
            # nDCG en cada valor: el base aporta el valor 'base'; los demas, su run
            points = {spec['base']: base_ndcg}
            for v in vals:
                if v == spec['base']:
                    continue
                r = sub[sub['tag'] == f'{hp}={v}']
                if len(r):
                    points[v] = float(r[metric].iloc[0])
            vals_ndcg = [x for x in points.values() if x == x]  # sin NaN
            if len(vals_ndcg) >= 2:
                rng = max(vals_ndcg) - min(vals_ndcg)
                sens = rng / base_ndcg if base_ndcg > 0 else float('nan')
                best = max(best, max(vals_ndcg))
                rows_hp.append({'model': model, 'family': MODEL_FAMILY.get(model, '?'),
                                'hiperparametro': hp, 'n_valores': len(vals),
                                'base': base_ndcg, 'min': min(vals_ndcg), 'max': max(vals_ndcg),
                                'rango_abs': rng, 'sensibilidad_rel': sens})
        mean_run = float(sub['CO2_mg'].mean())
        rows_model.append({
            'model': model, 'family': MODEL_FAMILY.get(model, '?'),
            'n_hiperparams': n_hp,
            'sweep_runs': int(len(sub)),
            'sweep_CO2_mg': co2_total,
            'base_nDCG': base_ndcg, 'best_nDCG': best,
            'ganancia_abs': best - base_ndcg,
            'ganancia_rel': (best - base_ndcg) / base_ndcg if base_ndcg > 0 else float('nan'),
            'grid_completo_runs': prod,
            'grid_completo_CO2_mg_proy': prod * mean_run,
        })
    df_hp = pd.DataFrame(rows_hp)
    df_model = pd.DataFrame(rows_model)
    if len(df_hp):
        # sensibilidad maxima por modelo (la perilla mas influyente)
        top = (df_hp.sort_values('sensibilidad_rel', ascending=False)
               .groupby('model').first()[['hiperparametro', 'sensibilidad_rel']]
               .rename(columns={'hiperparametro': 'hp_mas_sensible',
                                'sensibilidad_rel': 'sensibilidad_max'}))
        df_model = df_model.merge(top, on='model', how='left')
    return df_hp, df_model
