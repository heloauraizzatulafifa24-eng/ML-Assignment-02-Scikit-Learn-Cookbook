"""Validasi sumber data Assignment 2. Jalankan dari direktori mana pun."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import hashlib
import time
import numpy as np
import pandas as pd
from sklearn import datasets as ds

CACHE = Path(__file__).resolve().parent / 'cache'
NLTK = CACHE / 'nltk'
FILES = {
    "nltk/taggers/averaged_perceptron_tagger_eng.zip": (
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/taggers/averaged_perceptron_tagger_eng.zip",
        "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b"),
    "nltk/corpora/brown.zip": (
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.zip",
        "9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6"),
    "nltk/corpora/movie_reviews.zip": (
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/movie_reviews.zip",
        "a41211ae685019137410268134db6a1a14428c89b671eb83056151a878539008"),
    "nltk/tokenizers/punkt.zip": (
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt.zip",
        "51c3078994aeaf650bfc8e028be4fb42b4a0d177d41c012b6a983979653660ec"),
    "nltk/tokenizers/punkt_tab.zip": (
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip",
        "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"),
    "nltk/corpora/reuters.zip": (
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/reuters.zip",
        "9a59a43823f02a6e2777075c989a3dc454e4b6f68e0332ee3c0e8264075b62f5"),
    "nltk/corpora/stopwords.zip": (
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/stopwords.zip",
        "48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b"),
    "english.whl": (
        "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
        "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"),
    "wine.zip": (
        "https://archive.ics.uci.edu/static/public/186/wine+quality.zip",
        "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"),
    "sensor.zip": (
        "https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip",
        "4ae3f46aa98eedff564a9f6924d1635173e2fd2c816004342a9be93076d3a81a"),
    "kdd.gz": (
        "https://ndownloader.figshare.com/files/5976042",
        "8045aca0d84e70e622d1148d7df782496f6333bf6eb979a1b0837c42a9fd9561"),
}


def verify(condition, detail):
    if not condition:
        raise ValueError(f"Data tidak sesuai dengan skema sumber. {detail}")


def obtain(name):
    url, expected = FILES[name]
    dest = CACHE / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    valid = dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected
    if not valid:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=90) as stream:
                    raw = stream.read()
                verify(hashlib.sha256(raw).hexdigest() == expected, name + ' (SHA-256)')
                temp = dest.with_suffix('.part')
                temp.write_bytes(raw)
                temp.replace(dest)
                break
            except Exception as exc:
                if attempt == 2:
                    raise RuntimeError(f"Gagal mengambil {url}. Periksa koneksi dan versi sumber. {exc}") from exc
                time.sleep(2 ** attempt)
    print("cache" if valid else "unduh", name)
    if name.endswith(('.zip', '.whl')) and name.startswith(('nltk/', 'english')):
        # Pulihkan juga anggota arsip yang hilang atau rusak saat cache masih valid.
        with ZipFile(dest) as z:
            for member in z.infolist():
                if member.is_dir() or (name == 'english.whl' and not member.filename.startswith('en_core_web_sm/en_core_web_sm-3.8.0/')):
                    continue
                target = dest.parent / member.filename
                if not target.is_file() or target.read_bytes() != z.read(member):
                    z.extract(member, dest.parent)


def real_data():
    with ZipFile(CACHE / 'wine.zip') as z:
        wine = pd.read_csv(z.open('winequality-red.csv'), sep=';')
    with ZipFile(CACHE / 'sensor.zip') as z:
        train, test = (pd.read_csv(z.open(f), index_col=0) for f in ('datatraining.txt','datatest2.txt'))
    net = pd.read_csv(CACHE / 'kdd.gz', header=None, usecols=[0,4,5,22,23,41])
    return wine, net, train, test


def california():
    try:
        obj = ds.fetch_california_housing(data_home=str(CACHE / 'sklearn'))
        verify(obj.data.shape == (20640,8) and obj.target.shape == (20640,)
               and np.isfinite(obj.data).all() and np.isclose(obj.target.mean(),2.068558169), 'California')
        return obj
    except Exception as exc:
        raise RuntimeError("Periksa cache/sklearn dan koneksi ke https://ndownloader.figshare.com/files/5976036") from exc


def main():
    start = time.monotonic()
    CACHE.mkdir(exist_ok=True)
    for name, shape in [('iris',(150,4)), ('wine',(178,13)), ('digits',(1797,64)),
                        ('breast_cancer',(569,30)), ('diabetes',(442,10))]:
        x,y = getattr(ds,'load_'+name)(return_X_y=True)
        verify(x.shape == shape and y.shape == shape[:1] and np.isfinite(x).all() and np.isfinite(y).all(), name)
        print(name, x.shape, y.shape)
    for name in ['blobs','circles','moons','regression','classification','multilabel_classification']:
        x,y = getattr(ds,'make_'+name)(n_samples=100, random_state=2024)
        verify(len(x)==len(y)==100 and np.isfinite(x).all() and np.isfinite(y).all(), name)
        print('make_'+name, x.shape, y.shape)
    print("California", california().data.shape)
    for name in FILES:
        obtain(name)
    wine, net, train, test = real_data()
    for t, shape, target in [(wine,(1599,12),'quality'), (net,(494021,6),41),
                             (train,(8143,7),'Occupancy'),(test,(9752,7),'Occupancy')]:
        verify(t.shape==shape and not t.isna().any().any() and t[target].nunique()>1, str(target))
        print(target, t.shape, t[target].nunique())
    import nltk
    nltk.data.path[:] = [str(NLTK)]
    from nltk.corpus import brown, reuters, movie_reviews, stopwords
    for obj,n in [(brown,500),(reuters,10788),(movie_reviews,2000)]:
        ids = obj.fileids()
        verify(len(ids)==n and obj.categories(ids[0]) and len(obj.raw(ids[0]))>0, ids[0])
        print(ids[0],len(ids),len(obj.categories()))
    verify('the' in stopwords.words('english'), 'stopwords')
    print(nltk.pos_tag(nltk.word_tokenize('Learning from data.')))
    import spacy
    nlp = spacy.load(CACHE/'en_core_web_sm/en_core_web_sm-3.8.0')
    doc = nlp('London is a city.')
    verify(doc[0].pos_ and doc.ents, 'spaCy')
    print('spaCy', nlp.meta['version'], 'Durasi (s)', round(time.monotonic()-start,2))


if __name__ == '__main__':
    main()
