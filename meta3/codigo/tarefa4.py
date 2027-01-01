"""Tarefa 4: medir o efeito da quantidade de treino na classificação das plantas."""
import argparse
import json
from collections import Counter
from time import perf_counter

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.chart import LineChart, Reference

from tarefa1 import CLASSES, DATASET, PASTA, PERCENTAGENS, SAIDA as LISTAS, ler_csv

SAIDA = PASTA / "resultados/tarefa4"
MODELO = SAIDA / "modelo_selecionado.keras"
CONFIG = PASTA / "resultados/tarefa3/configuracao_tarefa4.json"


def lista_imagens(nome, particao, por_especie):
    linhas = ler_csv(LISTAS / f"{nome}.csv")
    caminhos, rotulos = [], []
    for linha in linhas:
        especie = f"{int(linha['species_id']):04d}"
        relativo = f"{particao}/{especie}/{linha['PN_hash']}.jpg"
        if linha["split"] != particao or linha["caminho_relativo"] != relativo:
            raise ValueError(f"Partição ou caminho incorreto em {nome}")
        caminhos.append(str(DATASET / relativo))
        rotulos.append(list(CLASSES).index(especie))
    if Counter(rotulos) != {i: por_especie for i in range(5)} or len(set(caminhos)) != len(caminhos):
        raise ValueError(f"Lista desequilibrada ou com repetições: {nome}")
    return caminhos, np.array(rotulos)


def lotes(caminhos):
    import tensorflow as tf
    from modelo import imagem_rgb, BATCH
    # Aplicar exatamente o mesmo pré-processamento usado nas Tarefas 2 e 3.
    imagens = tf.data.Dataset.from_tensor_slices(caminhos).map(imagem_rgb)
    return imagens.batch(BATCH).prefetch(1)


def guardar_excel(resumo):
    livro = Workbook()
    folha = livro.active
    folha.title = "Comparação"
    folha.append(["Treino (%)", "Imagens", "Melhor accuracy val.", "Melhor época", "Épocas",
                  "Extração treino (s)", "Treino do topo (s)", "Total treino (s)"])
    epocas = livro.create_sheet("Épocas")
    epocas.append(["Treino (%)", "Época", "Accuracy treino", "Accuracy val.", "Loss treino", "Loss val."])
    for r in resumo["experiencias"]:
        folha.append([r["percentagem"], r["imagens"], r["val_accuracy"], r["melhor_epoca"],
                      len(r["historico"]), r["extracao_s"], r["topo_s"], r["total_s"]])
        folha.cell(folha.max_row, 3).number_format = "0.00%"
        for e in r["historico"]:
            epocas.append([r["percentagem"], e["epoca"], e["accuracy"], e["val_accuracy"],
                           e["loss"], e["val_loss"]])
    for coluna, titulo, posicao in [(3, "Accuracy de validação", "J2"), (8, "Tempo total de treino (s)", "J18")]:
        grafico = LineChart()
        grafico.title = titulo
        grafico.x_axis.title = "Imagens de treino"
        grafico.add_data(Reference(folha, min_col=coluna, min_row=1, max_row=5), titles_from_data=True)
        grafico.set_categories(Reference(folha, min_col=2, min_row=2, max_row=5))
        folha.add_chart(grafico, posicao)
    config = livro.create_sheet("Configuração")
    for k, v in resumo["configuracao_tarefa3"].items():
        config.append([k, v])
    config.append(["Treino selecionado (%)", resumo["percentagem_escolhida"]])
    for aba in livro:
        for celula in aba[1]:
            aba.column_dimensions[celula.column_letter].width = 24
    livro.save(SAIDA / "estudo_tamanho.xlsx")


def treinar():
    from tensorflow import keras
    from modelo import treinar_topo
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    taxa, dropout = config["learning_rate"], config["dropout"]
    referencia = keras.models.load_model(PASTA / "resultados/tarefa2/hikeflora_tarefa2.keras", compile=False)
    extrator = referencia.get_layer("extrator_congelado")
    extrator.trainable = False
    # Todas as experiências usam a mesma validação. Só varia o conjunto de treino.
    caminhos_val, y_val = lista_imagens("validacao", "val", 220)
    x_val = extrator.predict(lotes(caminhos_val), verbose=0)
    experiencias = []
    melhor_accuracy = -1
    for p in PERCENTAGENS:
        caminhos, y = lista_imagens(f"treino_{p}", "train", 1760*p//100)
        print(f"Treino com {p}%: {len(y)} imagens", flush=True)
        inicio = perf_counter()
        x = extrator.predict(lotes(caminhos), verbose=0)
        fim_extracao = perf_counter()
        # A função anterior chama ao conjunto de treino "treino_25".
        # Aqui recebe os vetores do tamanho atual e cria sempre um topo novo.
        vetores = {"treino_25": (x, y), "validacao": (x_val, y_val)}
        topo, historico = treinar_topo(vetores, taxa, dropout)
        fim = perf_counter()
        melhor = max(historico, key=lambda e: e["val_accuracy"])
        acc = melhor["val_accuracy"]
        experiencias.append(dict(percentagem=p, imagens=len(y), val_accuracy=acc,
                                 melhor_epoca=melhor["epoca"], extracao_s=fim_extracao-inicio,
                                 topo_s=fim-fim_extracao, total_s=fim-inicio, historico=historico))
        print(f"Validação: {acc:.2%} | Melhor época: {melhor['epoca']} | Total: {fim-inicio:.1f} s")
        # Em empate fica o menor conjunto, pois percorremos os tamanhos por ordem.
        if acc > melhor_accuracy:
            melhor_accuracy = acc
            percentagem_escolhida = p
            entrada = keras.Input((128, 128, 3))
            modelo_escolhido = keras.Model(entrada, topo(extrator(entrada, training=False)))
    SAIDA.mkdir(parents=True, exist_ok=True)
    modelo_escolhido.save(MODELO)
    resumo = dict(configuracao_tarefa3=config, percentagem_escolhida=percentagem_escolhida,
                  validacao=len(y_val), classes=list(CLASSES.items()), experiencias=experiencias)
    (SAIDA / "estudo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    guardar_excel(resumo)


def testar():
    from tensorflow import keras
    resumo = json.loads((SAIDA / "estudo.json").read_text(encoding="utf-8"))
    linhas = resumo["experiencias"]
    if [r["percentagem"] for r in linhas] != list(PERCENTAGENS) or resumo["validacao"] != 1100:
        raise ValueError("Tamanhos de treino ou validação inesperados")
    if resumo["configuracao_tarefa3"] != json.loads(CONFIG.read_text(encoding="utf-8")):
        raise ValueError("A configuração da Tarefa 3 mudou desde o treino")
    livro = load_workbook(SAIDA / "estudo_tamanho.xlsx", read_only=True)
    try:
        tabela = list(livro["Comparação"].values)[1:]
        if len(tabela) != 4:
            raise ValueError("Excel incompleto")
        for r, celulas in zip(linhas, tabela):
            melhor = max(r["historico"], key=lambda e: e["val_accuracy"])
            if r["imagens"] != 88*r["percentagem"] or r["melhor_epoca"] != melhor["epoca"] or r["val_accuracy"] != melhor["val_accuracy"]:
                raise ValueError("Resultado inconsistente com o histórico")
            np.testing.assert_allclose(celulas[:4], [r["percentagem"], r["imagens"], r["val_accuracy"], r["melhor_epoca"]])
    finally:
        livro.close()
    escolhido = max(linhas, key=lambda r: r["val_accuracy"])
    if escolhido["percentagem"] != resumo["percentagem_escolhida"]:
        raise ValueError("Seleção incorreta")
    # Reabrir o modelo e confirmar a accuracy nas mesmas 1 100 fotos de validação.
    modelo = keras.models.load_model(MODELO, compile=False)
    caminhos, y = lista_imagens("validacao", "val", 220)
    probs = modelo.predict(lotes(caminhos), verbose=0)
    if probs.shape != (1100, 5) or not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError("Previsões inválidas")
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-5)
    acc = np.mean(probs.argmax(axis=1) == y)
    np.testing.assert_allclose(acc, escolhido["val_accuracy"], atol=1e-6)
    print(f"Modelo escolhido: {escolhido['percentagem']}% de treino | Validação: {acc:.2%}")
    print("TAREFA 4 OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testar", action="store_true", help="Conferir a experiência sem repetir os treinos")
    if not parser.parse_args().testar:
        treinar()
    testar()
