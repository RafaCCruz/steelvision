"""Gerador de imagens sintéticas de superfície de chapa de aço laminada.

Serve para demonstrar o pipeline sem depender de dados proprietários.
Para dados reais (ex.: NEU Surface Defect Database), veja o README.
"""
import cv2
import numpy as np

CLASSES = ["sem_defeito", "trinca", "inclusao", "arranhao", "carepa", "mancha"]
NOMES = {
    "sem_defeito": "Sem defeito",
    "trinca": "Trinca",
    "inclusao": "Inclusão",
    "arranhao": "Arranhão",
    "carepa": "Carepa",
    "mancha": "Mancha de oxidação",
}
SIZE = 96


def _base(rng):
    """Textura de aço laminado: ruído multi-escala + estrias na direção de laminação."""
    img = rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32)
    fine = cv2.GaussianBlur(img, (0, 0), 0.8)
    mid = cv2.GaussianBlur(rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32), (0, 0), 4) * 3
    streak = cv2.GaussianBlur(rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32), (25, 1), 0) * 4
    base = 0.55 + 0.04 * fine + 0.05 * mid + 0.03 * streak
    return base * rng.uniform(0.85, 1.15)


def _trinca(img, rng):
    def walk(x, y, n, ang):
        for _ in range(n):
            ang += rng.normal(0, 0.45)
            nx, ny = x + 3 * np.cos(ang), y + 3 * np.sin(ang)
            cv2.line(img, (int(x), int(y)), (int(nx), int(ny)), 0.12, int(rng.integers(1, 3)))
            x, y = nx, ny
            if rng.random() < 0.08:
                walk(x, y, int(rng.integers(3, 8)), ang + rng.choice([-1, 1]) * 0.9)
    walk(rng.uniform(10, SIZE - 10), rng.uniform(10, SIZE - 10), int(rng.integers(10, 22)),
         rng.uniform(0, 2 * np.pi))


def _inclusao(img, rng):
    for _ in range(int(rng.integers(3, 9))):
        c = (int(rng.integers(8, SIZE - 8)), int(rng.integers(8, SIZE - 8)))
        ax = (int(rng.integers(2, 6)), int(rng.integers(2, 5)))
        cv2.ellipse(img, c, ax, rng.uniform(0, 180), 0, 360, float(rng.uniform(0.08, 0.2)), -1)


def _arranhao(img, rng):
    for _ in range(int(rng.integers(1, 4))):
        y = int(rng.integers(8, SIZE - 8))
        x0, x1 = int(rng.integers(0, 25)), int(rng.integers(70, SIZE))
        y1 = y + int(rng.integers(-6, 7))
        cv2.line(img, (x0, y), (x1, y1), float(rng.choice([0.2, 0.9])), 1)


def _carepa(img, rng):
    mask = cv2.GaussianBlur(rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32), (0, 0), 6)
    mask = (mask > np.quantile(mask, rng.uniform(0.55, 0.75))).astype(np.float32)
    rough = rng.normal(0, 0.16, (SIZE, SIZE)).astype(np.float32)
    img += mask * (rough - 0.08)


def _mancha(img, rng):
    for _ in range(int(rng.integers(1, 3))):
        c = (int(rng.integers(15, SIZE - 15)), int(rng.integers(15, SIZE - 15)))
        layer = np.zeros_like(img)
        cv2.ellipse(layer, c, (int(rng.integers(10, 22)), int(rng.integers(8, 16))),
                    rng.uniform(0, 180), 0, 360, 1.0, -1)
        layer = cv2.GaussianBlur(layer, (0, 0), 5)
        img -= layer * rng.uniform(0.18, 0.3)


_FN = {"trinca": _trinca, "inclusao": _inclusao, "arranhao": _arranhao,
       "carepa": _carepa, "mancha": _mancha}


def gerar(classe, rng=None):
    """Retorna imagem float32 (SIZE, SIZE) em [0, 1]."""
    rng = rng or np.random.default_rng()
    img = _base(rng)
    if classe in _FN:
        _FN[classe](img, rng)
    img += rng.normal(0, 0.012, img.shape).astype(np.float32)
    return np.clip(img, 0, 1).astype(np.float32)


def dataset(n_por_classe, seed):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for i, c in enumerate(CLASSES):
        for _ in range(n_por_classe):
            X.append(gerar(c, rng))
            y.append(i)
    X = np.stack(X)[:, None]
    return X, np.array(y)
