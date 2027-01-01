"""Tarefa 5: avaliar o modelo escolhido no conjunto de teste (usado uma única vez)."""
import argparse
import json
from time import perf_counter

import numpy as np
from openpyxl import Workbook, load_workbook

from tarefa1 import CLASSES, PASTA, SAIDA as LISTAS, guardar_csv, ler_csv

SAIDA = PASTA / "resultados" / "tarefa5"
MODELO = PASTA / "resultados" / "tarefa4" / "modelo_selecionado.keras"
NOMES = list(CLASSES.values())
N = len(NOMES)
POR_ESPECIE = 220


def verificar_independencia():
    """O teste não pode partilhar fotografias nem observações com treino ou validação."""
    teste = ler_csv(LISTAS / "teste.csv")
    usadas = ler_csv(LISTAS / "treino_100.csv") + ler_csv(LISTAS / "validacao.csv")
    comum_fotos = {l["PN_hash"] for l in teste} & {l["PN_hash"] for l in usadas}
    comum_obs = {l["PN_observation_id"] for l in teste} & {l["PN_observation_id"] for l in usadas}
    if comum_fotos or comum_obs:
        raise ValueError("O conjunto de teste não é independente do treino ou da validação")
    return len(teste)


def metricas(y, previsto):
    """Matriz de confusão e métricas por classe e em média macro."""
    y, previsto = np.asarray(y), np.asarray(previsto)
    matriz = np.zeros((N, N), dtype=int)
    np.add.at(matriz, (y, previsto), 1)
    total = matriz.sum()
    vp = np.diag(matriz).astype(float)
    fp = matriz.sum(axis=0) - vp
    fn = matriz.sum(axis=1) - vp
    vn = total - vp - fp - fn

    def dividir(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)

    precisao = dividir(vp, vp + fp)
    recall = dividir(vp, vp + fn)
    especificidade = dividir(vn, vn + fp)
    f1 = dividir(2 * precisao * recall, precisao + recall)
    return dict(
        matriz=matriz.tolist(),
        accuracy=float(vp.sum() / total),
        precision_macro=float(precisao.mean()), recall_macro=float(recall.mean()),
        especificidade_macro=float(especificidade.mean()), f1_macro=float(f1.mean()),
        por_classe=[dict(classe=NOMES[i], suporte=int(matriz[i].sum()), precision=float(precisao[i]),
                         recall=float(recall[i]), especificidade=float(especificidade[i]),
                         f1=float(f1[i])) for i in range(N)])


def confusoes_principais(matriz, quantas=5):
    pares = [(matriz[i][j], NOMES[i], NOMES[j]) for i in range(N) for j in range(N) if i != j]
    return [dict(real=r, prevista=p, imagens=int(n)) for n, r, p in sorted(pares, reverse=True)[:quantas]]


def desenhar_matriz(matriz, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = np.array(matriz)
    percentagens = m / m.sum(axis=1, keepdims=True)
    figura, eixo = plt.subplots(figsize=(6.2, 5.2))
    imagem = eixo.imshow(percentagens, cmap="Blues", vmin=0, vmax=1)
    eixo.set_xticks(range(N), NOMES, rotation=35, ha="right")
    eixo.set_yticks(range(N), NOMES)
    eixo.set_xlabel("Classe prevista")
    eixo.set_ylabel("Classe real")
    eixo.set_title("Matriz de confusão no conjunto de teste")
    for i in range(N):
        for j in range(N):
            cor = "white" if percentagens[i, j] > 0.5 else "black"
            eixo.text(j, i, f"{m[i, j]}\n{percentagens[i, j]:.0%}", ha="center", va="center",
                      color=cor, fontsize=9)
    figura.colorbar(imagem, ax=eixo, label="Fração da classe real")
    figura.tight_layout()
    figura.savefig(caminho, dpi=200)
    plt.close(figura)


def guardar_excel(resumo):
    livro = Workbook()
    folha = livro.active
    folha.title = "Métricas"
    folha.append(["Métrica", "Valor"])
    for nome, chave in [("Accuracy", "accuracy"), ("Precision (macro)", "precision_macro"),
                        ("Recall (macro)", "recall_macro"), ("Especificidade (macro)", "especificidade_macro"),
                        ("F1-score (macro)", "f1_macro")]:
        folha.append([nome, resumo[chave]])
        folha.cell(folha.max_row, 2).number_format = "0.00%"
    por_classe = livro.create_sheet("Por classe")
    por_classe.append(["Classe", "Imagens", "Precision", "Recall", "Especificidade", "F1-score"])
    for c in resumo["por_classe"]:
        por_classe.append([c["classe"], c["suporte"], c["precision"], c["recall"], c["especificidade"], c["f1"]])
        for coluna in range(3, 7):
            por_classe.cell(por_classe.max_row, coluna).number_format = "0.00%"
    matriz = livro.create_sheet("Matriz de confusão")
    matriz.append(["Real \\ Prevista", *NOMES])
    for nome, linha in zip(NOMES, resumo["matriz"]):
        matriz.append([nome, *linha])
    config = livro.create_sheet("Modelo")
    for k, v in resumo["modelo"].items():
        config.append([k, json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v])
    for aba in livro:
        for celula in aba[1]:
            aba.column_dimensions[celula.column_letter].width = 24
    livro.save(SAIDA / "metricas_teste.xlsx")


def avaliar(repetir):
    from tensorflow import keras
    from tarefa4 import lista_imagens, lotes
    if (SAIDA / "teste.json").exists() and not repetir:
        raise SystemExit("O teste já foi usado. Usa --testar para conferir os resultados guardados "
                         "ou --repetir se mudaste o modelo e precisas de o avaliar de novo.")
    verificar_independencia()
    estudo = json.loads((PASTA / "resultados/tarefa4/estudo.json").read_text(encoding="utf-8"))
    caminhos, y = lista_imagens("teste", "test", POR_ESPECIE)
    modelo = keras.models.load_model(MODELO, compile=False)
    inicio = perf_counter()
    probs = modelo.predict(lotes(caminhos), verbose=0)
    segundos = perf_counter() - inicio
    if probs.shape != (len(y), N) or not np.isfinite(probs).all():
        raise ValueError("Previsões inválidas")
    previsto = probs.argmax(axis=1)

    resumo = metricas(y, previsto)
    resumo["imagens_teste"] = len(y)
    resumo["confusoes_principais"] = confusoes_principais(resumo["matriz"])
    resumo["modelo"] = dict(ficheiro=str(MODELO.relative_to(PASTA)),
                            treino_percentagem=estudo["percentagem_escolhida"],
                            configuracao_topo=estudo["configuracao_tarefa3"],
                            parametros=int(modelo.count_params()),
                            segundos_previsao=round(segundos, 2))
    SAIDA.mkdir(parents=True, exist_ok=True)
    (SAIDA / "teste.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    guardar_csv(SAIDA / "previsoes_teste.csv",
                [dict(imagem=c.split("dataset/")[-1], real=NOMES[r], prevista=NOMES[p],
                      confianca=f"{probs[i, p]:.4f}", certa=int(r == p),
                      **{f"p_{n}": f"{probs[i, k]:.4f}" for k, n in enumerate(NOMES)})
                 for i, (c, r, p) in enumerate(zip(caminhos, y, previsto))])
    guardar_excel(resumo)
    desenhar_matriz(resumo["matriz"], SAIDA / "matriz_confusao.png")
    print(f"Imagens de teste: {len(y)}")
    print(f"Accuracy: {resumo['accuracy']:.2%} | Precision: {resumo['precision_macro']:.2%} | "
          f"Recall: {resumo['recall_macro']:.2%} | F1: {resumo['f1_macro']:.2%}")


def testar():
    """Conferir os ficheiros guardados e voltar a prever com o modelo reaberto."""
    from tensorflow import keras
    from tarefa4 import lista_imagens, lotes
    resumo = json.loads((SAIDA / "teste.json").read_text(encoding="utf-8"))
    matriz = np.array(resumo["matriz"])
    if matriz.shape != (N, N) or matriz.sum() != N * POR_ESPECIE or resumo["imagens_teste"] != N * POR_ESPECIE:
        raise ValueError("Matriz de confusão ou número de imagens inesperado")
    if (matriz.sum(axis=1) != POR_ESPECIE).any():
        raise ValueError("Cada classe deve ter 220 imagens de teste")
    y = np.repeat(np.arange(N), matriz.sum(axis=1))
    previsto = np.concatenate([np.repeat(np.arange(N), linha) for linha in matriz])
    novas = metricas(y, previsto)
    for chave in ("accuracy", "precision_macro", "recall_macro", "especificidade_macro", "f1_macro"):
        np.testing.assert_allclose(novas[chave], resumo[chave], atol=1e-12)
    verificar_independencia()

    livro = load_workbook(SAIDA / "metricas_teste.xlsx", read_only=True)
    try:
        folha = list(livro["Métricas"].values)
        np.testing.assert_allclose(folha[1][1], resumo["accuracy"], atol=1e-12)
        if len(list(livro["Matriz de confusão"].values)) != N + 1:
            raise ValueError("Excel incompleto")
    finally:
        livro.close()

    caminhos, y_teste = lista_imagens("teste", "test", POR_ESPECIE)
    modelo = keras.models.load_model(MODELO, compile=False)
    probs = modelo.predict(lotes(caminhos), verbose=0)
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-5)
    acc = float(np.mean(probs.argmax(axis=1) == y_teste))
    np.testing.assert_allclose(acc, resumo["accuracy"], atol=1e-9)
    print(f"Accuracy no teste: {acc:.2%} ({int(round(acc * len(y_teste)))} de {len(y_teste)})")
    print("TAREFA 5 OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testar", action="store_true", help="Conferir os resultados sem avaliar de novo")
    parser.add_argument("--repetir", action="store_true", help="Avaliar outra vez, mesmo que já exista resultado")
    argumentos = parser.parse_args()
    if not argumentos.testar:
        avaliar(argumentos.repetir)
    testar()
