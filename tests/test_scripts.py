"""Roda no pytest os roteiros de cada issue e as regras que eles nao cobriam."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from quadtree import QuadTree  # noqa: E402

ROTEIROS = sorted((RAIZ / "tests").glob("teste_issue*.py"))


@pytest.mark.parametrize("roteiro", ROTEIROS, ids=lambda r: r.stem)
def test_roteiro(roteiro):
    ambiente = {**os.environ, "MPLBACKEND": "Agg", "PYTHONPATH": str(RAIZ), "PYTHONUTF8": "1"}
    fim = subprocess.run(
        [sys.executable, str(roteiro)], cwd=RAIZ, env=ambiente, capture_output=True, text=True
    )
    assert fim.returncode == 0, fim.stdout + fim.stderr


def folhas(no):
    if no.eh_folha:
        return [no]
    return [folha for filho in no.filhos for folha in folhas(filho)]


@pytest.mark.parametrize("min_bloco", [1, 2, 4, 8])
@pytest.mark.parametrize("forma", [(64, 64), (37, 51), (3, 90)])
def test_nenhum_bloco_menor_que_o_minimo(min_bloco, forma):
    ruido = np.random.default_rng(1).integers(0, 256, forma, dtype=np.uint8)
    arvore = QuadTree(limiar=0, min_bloco=min_bloco, max_nivel=20)
    arvore.inserir(ruido)
    blocos = folhas(arvore.raiz)
    if min(forma) >= min_bloco:
        assert min(min(b.largura, b.altura) for b in blocos) >= min_bloco
    # as folhas cobrem a imagem inteira, sem sobrar nem repetir pixel
    assert sum(b.total_pixels() for b in blocos) == ruido.size


def test_limiar_zero_ate_o_pixel_nao_perde_nada():
    ruido = np.random.default_rng(2).integers(0, 256, (32, 32), dtype=np.uint8)
    arvore = QuadTree(limiar=0, min_bloco=1, max_nivel=20)
    arvore.inserir(ruido)
    assert np.array_equal(arvore.reconstruir(ruido.shape), ruido)
    volta = QuadTree.deserializar(arvore.serializar())
    assert np.array_equal(volta.reconstruir(ruido.shape), ruido)
