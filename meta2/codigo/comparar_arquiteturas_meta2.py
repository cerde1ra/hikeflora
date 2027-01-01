"""Compara 9 arquiteturas CNN (2 ou 3 blocos convolucionais) com treino reduzido."""

import csv
import json
import time

import tensorflow as tf

from meta2_comum import (
    PASTA_RESULTADOS,
    SEMENTE,
    carregar_dataset,
    construir_cnn,
)


ARQUITETURAS = [
    ([16, 32], [64]),
    ([16, 32], [128]),
    ([16, 32], [64, 32]),
    ([16, 32, 64], [64]),
    ([16, 32, 64], [128]),
    ([16, 32, 64], [256]),
    ([16, 32, 64], [64, 32]),
    ([16, 32, 64], [128, 32]),
    ([16, 32, 64], [128, 64]),
]

LEARNING_RATE_BASE = 0.001
DROPOUT_BASE = 0.5
EPOCAS = 8


def texto(valores):
    return "-".join(str(valor) for valor in valores)


def main():
    PASTA_RESULTADOS.mkdir(exist_ok=True)
    ficheiro_csv = PASTA_RESULTADOS / "meta2_arquiteturas.csv"
    melhor_arquitetura = None
    melhor_accuracy = -1.0
    total = len(ARQUITETURAS)

    with ficheiro_csv.open("w", newline="", encoding="utf-8") as ficheiro:
        escritor = csv.writer(ficheiro)
        escritor.writerow([
            "numero", "filtros_conv", "neuronios_camadas_densas",
            "val_accuracy", "melhor_epoca", "parametros", "tempo_segundos",
        ])

        for numero, (filtros, unidades) in enumerate(ARQUITETURAS, start=1):
            # Cada arquitetura começa com a mesma semente e os mesmos dados.
            tf.keras.backend.clear_session()
            # Reinicia as sementes do Python, NumPy e TensorFlow em cada teste.
            tf.keras.utils.set_random_seed(SEMENTE)
            treino, numero_treino = carregar_dataset("train", usar_subconjunto=True)
            validacao, numero_validacao = carregar_dataset("val")

            if numero == 1:
                print(
                    f"Treino reduzido: {numero_treino} imagens; "
                        f"validação: {numero_validacao} imagens."
                )

            modelo = construir_cnn(
                unidades, LEARNING_RATE_BASE, DROPOUT_BASE, filtros
            )
            inicio = time.perf_counter()
            historico = modelo.fit(
                treino,
                validation_data=validacao,
                epochs=EPOCAS,
                verbose=0,
            )
            duracao = time.perf_counter() - inicio

            valores_accuracy = historico.history["val_accuracy"]
            indice_melhor = max(
                range(len(valores_accuracy)), key=valores_accuracy.__getitem__
            )
            accuracy = valores_accuracy[indice_melhor]
            parametros = modelo.count_params()

            escritor.writerow([
                numero,
                texto(filtros),
                texto(unidades),
                f"{accuracy:.6f}",
                indice_melhor + 1,
                parametros,
                f"{duracao:.2f}",
            ])
            ficheiro.flush()

            print(
                f"Arquitetura {numero}/{total} | filtros {filtros} | "
                f"neurónios {unidades} | val_accuracy={accuracy:.4f} | "
                f"parâmetros={parametros} | tempo={duracao:.1f}s"
            )

            if accuracy > melhor_accuracy:
                melhor_accuracy = accuracy
                melhor_arquitetura = {
                    "filtros_conv": filtros,
                    "unidades_dense": unidades,
                    "learning_rate": LEARNING_RATE_BASE,
                    "dropout_rate": DROPOUT_BASE,
                    "val_accuracy": float(accuracy),
                    "melhor_epoca": indice_melhor + 1,
                    "parametros": int(parametros),
                    "imagens_treino": numero_treino,
                    "imagens_validacao": numero_validacao,
                }

            del modelo

    ficheiro_json = PASTA_RESULTADOS / "meta2_arquitetura_escolhida.json"
    ficheiro_json.write_text(
        json.dumps(melhor_arquitetura, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"\nArquitetura escolhida: filtros {melhor_arquitetura['filtros_conv']}, "
        f"neurónios {melhor_arquitetura['unidades_dense']}"
    )
    print(f"Accuracy de validação: {melhor_accuracy:.4f}")
    print(f"Tabela guardada em: {ficheiro_csv}")
    print(f"Configuração guardada em: {ficheiro_json}")


if __name__ == "__main__":
    main()
