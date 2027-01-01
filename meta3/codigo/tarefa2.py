"""Tarefa 2: treinar o modelo de referência e confirmar que se pode reabrir."""
import argparse
import json
from time import perf_counter

import numpy as np
import tensorflow as tf
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from tensorflow import keras

from modelo import criar_extrator, extrair_vetores, imagem_rgb, treinar_topo
from tarefa1 import CLASSES, DATASET, PASTA, SAIDA as LISTAS, guardar_csv, ler_csv

SAIDA = PASTA / "resultados" / "tarefa2"
MODELO = SAIDA / "hikeflora_tarefa2.keras"


def amostras():
    # Uma fotografia de validação por espécie, na ordem das cinco saídas do modelo.
    linhas = ler_csv(LISTAS / "validacao.csv")
    return [next(l["caminho_relativo"] for l in linhas if int(l["species_id"]) == int(c))
            for c in CLASSES]


def prever(modelo, caminhos):
    imagens = [imagem_rgb(str(DATASET / caminho)) for caminho in caminhos]
    return modelo(tf.stack(imagens), training=False).numpy()


def exportar_excel(historico, resumo):
    livro = Workbook()
    folha = livro.active
    folha.title = "Épocas"
    folha.append(["Época", "Accuracy treino", "Accuracy validação", "Loss treino", "Loss validação"])
    for e in historico:
        folha.append([e["epoca"], e["accuracy"], e["val_accuracy"], e["loss"], e["val_loss"]])
    grafico = LineChart()
    grafico.title = "Accuracy por época"
    grafico.add_data(Reference(folha, min_col=2, max_col=3, min_row=1, max_row=folha.max_row),
                     titles_from_data=True)
    grafico.set_categories(Reference(folha, min_col=1, min_row=2, max_row=folha.max_row))
    folha.add_chart(grafico, "G2")
    config = livro.create_sheet("Resumo")
    for nome, valor in resumo.items():
        config.append([nome, json.dumps(valor, ensure_ascii=False) if isinstance(valor, list) else valor])
    config.column_dimensions["A"].width = 30
    config.column_dimensions["B"].width = 54
    livro.save(SAIDA / "experiencia_tarefa2.xlsx")


def treinar():
    SAIDA.mkdir(parents=True, exist_ok=True)
    inicio = perf_counter()
    extrator = criar_extrator()
    vetores = extrair_vetores(extrator)
    topo, historico = treinar_topo(vetores, taxa=0.001, dropout=0.3)

    # Juntar a base e o topo num modelo que recebe diretamente uma imagem RGB.
    entrada = keras.Input((128, 128, 3))
    saida = topo(extrator(entrada, training=False))
    modelo = keras.Model(entrada, saida, name="HikeFlora")
    caminhos = amostras()
    antes = prever(modelo, caminhos)
    modelo.save(MODELO)
    referencia = {"imagens": caminhos, "probabilidades": antes.tolist()}
    (SAIDA / "previsoes_antes.json").write_text(json.dumps(referencia, indent=2), encoding="utf-8")

    melhor = max(historico, key=lambda e: e["val_accuracy"])
    resumo = {"base": "MobileNetV2 ImageNet congelada", "classes": list(CLASSES.items()),
              "entrada": "RGB 128x128, 0 a 255; resize bilinear; normalização interna para [-1,1]",
              "treino": 2200, "validacao": 1100, "unidades": 128, "learning_rate": 0.001,
              "dropout": 0.3, "batch_size": 32, "semente": 42, "epocas_max": 12, "paciencia": 3,
              "melhor_epoca": melhor["epoca"], "val_accuracy": melhor["val_accuracy"],
              "parametros": modelo.count_params(), "parametros_treinaveis": topo.count_params(),
              "segundos_ate_gravacao": round(perf_counter()-inicio, 2)}
    guardar_csv(SAIDA / "historico.csv", historico)
    (SAIDA / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    exportar_excel(historico, resumo)
    print(f"Melhor accuracy de validação: {melhor['val_accuracy']:.2%}")


def testar():
    # Reabrir o .keras e comparar as previsões com as obtidas antes de o guardar.
    modelo = keras.models.load_model(MODELO, compile=False)
    referencia = json.loads((SAIDA / "previsoes_antes.json").read_text(encoding="utf-8"))
    if referencia["imagens"] != amostras() or modelo.get_layer("extrator_congelado").trainable_weights:
        raise ValueError("Amostras ou base congelada inesperadas")
    depois = prever(modelo, referencia["imagens"])
    if depois.shape != (5, 5) or not np.isfinite(depois).all() or (depois < 0).any():
        raise ValueError("Probabilidades inválidas")
    antes = np.array(referencia["probabilidades"])
    np.testing.assert_allclose(depois.sum(axis=1), 1, atol=1e-5)
    np.testing.assert_allclose(depois, antes, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(depois.argmax(axis=1), antes.argmax(axis=1))
    for especie, probs in zip(CLASSES.values(), depois):
        prevista = list(CLASSES.values())[probs.argmax()]
        print(f"Real: {especie} | Prevista: {prevista} ({probs.max():.1%})")
    print("TAREFA 2 OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testar", action="store_true", help="Apenas reabrir e verificar o modelo")
    if not parser.parse_args().testar:
        treinar()
    testar()
