"""Detetor de plantas desconhecidas: compara cada fotografia com as fotografias de validação
da espécie prevista e rejeita-a se for pouco parecida. Gera ../app/referencia_detetor.npz.
"""
import json
import sys
from pathlib import Path

import numpy as np

from tarefa1 import CLASSES, PASTA
from tarefa4 import lista_imagens, lotes

MODELO = PASTA.parent / "app" / "hikeflora_modelo.keras"
SAIDA_APP = PASTA.parent / "app" / "referencia_detetor.npz"
SAIDA = PASTA / "resultados" / "detetor"
NOMES = list(CLASSES.values())
K = 5               # fotografias de referência mais parecidas
ACEITAR = 0.90      # fração da validação que deve ser aceite


def resumos(modelo, caminhos):
    """Vetores de 1 280 valores e probabilidades de cada imagem."""
    extrator = modelo.get_layer("extrator_congelado")
    vetores, probs = [], []
    for lote in lotes(caminhos):
        v = extrator(lote, training=False).numpy()
        vetores.append(v)
        probs.append(modelo.get_layer("classificador")(v, training=False).numpy())
    v = np.concatenate(vetores)
    return v / np.linalg.norm(v, axis=1, keepdims=True), np.concatenate(probs)


def semelhanca(vetores, classes, referencia, rotulos_ref, excluir_proprio=False):
    """Semelhança média com as K imagens de referência mais parecidas."""
    s = vetores @ referencia.T
    if excluir_proprio:
        np.fill_diagonal(s, -np.inf)
    resultado = np.empty(len(vetores))
    for i, c in enumerate(classes):
        da_classe = s[i, rotulos_ref == c]
        resultado[i] = np.sort(da_classe)[-K:].mean()
    return resultado


def principal(pasta_desconhecidas=None):
    from tensorflow import keras
    modelo = keras.models.load_model(MODELO, compile=False)

    caminhos_val, y_val = lista_imagens("validacao", "val", 220)
    ref, p_val = resumos(modelo, caminhos_val)
    y_val = np.asarray(y_val)
    prev_val = p_val.argmax(axis=1)
    s_val = semelhanca(ref, prev_val, ref, y_val, excluir_proprio=True)
    limiar = float(np.quantile(s_val, 1 - ACEITAR))
    np.savez_compressed(SAIDA_APP, referencia=ref.astype(np.float16), rotulos=y_val.astype(np.int8),
                        limiar=np.float32(limiar), k=np.int8(K))

    caminhos_teste, y_teste = lista_imagens("teste", "test", 220)
    v_teste, p_teste = resumos(modelo, caminhos_teste)
    prev_teste = p_teste.argmax(axis=1)
    s_teste = semelhanca(v_teste, prev_teste, ref, y_val)
    aceites = s_teste >= limiar
    resumo = dict(
        k=K, limiar=round(limiar, 4), referencia="validação (1 100 imagens, 220 por espécie)",
        validacao_aceite=float(np.mean(s_val >= limiar)),
        teste_aceite=float(aceites.mean()),
        teste_accuracy_todas=float(np.mean(prev_teste == np.asarray(y_teste))),
        teste_accuracy_aceites=float(np.mean(prev_teste[aceites] == np.asarray(y_teste)[aceites])),
        teste_rejeitadas_erradas=int(np.sum(~aceites & (prev_teste != np.asarray(y_teste)))),
        teste_rejeitadas=int(np.sum(~aceites)),
    )
    if pasta_desconhecidas:
        ficheiros = sorted(f for f in Path(pasta_desconhecidas).iterdir()
                           if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        v, p = resumos(modelo, [str(f) for f in ficheiros])
        s = semelhanca(v, p.argmax(axis=1), ref, y_val)
        resumo["desconhecidas"] = [dict(imagem=f.name, prevista=NOMES[int(p[i].argmax())],
                                        confianca=round(float(p[i].max()), 4), semelhanca=round(float(s[i]), 4),
                                        rejeitada=bool(s[i] < limiar)) for i, f in enumerate(ficheiros)]
        resumo["desconhecidas_rejeitadas"] = f"{sum(d['rejeitada'] for d in resumo['desconhecidas'])} de {len(ficheiros)}"
    SAIDA.mkdir(parents=True, exist_ok=True)
    (SAIDA / "detetor.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    principal(sys.argv[1] if len(sys.argv) > 1 else None)
