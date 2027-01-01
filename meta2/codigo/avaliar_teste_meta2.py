
import csv
import json
import sys
import time

import numpy as np
import tensorflow as tf

from meta2_comum import (
    BATCH_SIZE,
    CLASSES,
    NOMES_CLASSES,
    PASTA_DATASET,
    PASTA_PROJETO,
    PASTA_RESULTADOS,
    SEMENTE,
    TAMANHO_IMAGEM,
    construir_cnn,
    ficheiros_da_classe,
)


EPOCAS_MAXIMAS = 30
PACIENCIA = 6               
LIMITE_MINUTOS_MODELO = 17  
PASTA_MODELOS = PASTA_PROJETO / "modelos"


def carregar_particao(particao):
    """Lê uma partição inteira, guarda-a em memória e devolve (dados, rótulos)."""
    caminhos, rotulos = [], []
    for indice, classe in enumerate(CLASSES):
        ficheiros = ficheiros_da_classe(PASTA_DATASET / particao / classe)
        if not ficheiros:
            raise FileNotFoundError(f"Sem imagens em {particao}/{classe}")
        caminhos.extend(str(f) for f in ficheiros)
        rotulos.extend([indice] * len(ficheiros))

    def ler_imagem(caminho, rotulo):
        imagem = tf.io.decode_jpeg(tf.io.read_file(caminho), channels=3)
        imagem = tf.image.resize(imagem, TAMANHO_IMAGEM)
        return tf.cast(tf.round(imagem), tf.uint8), rotulo

    dados = (
        tf.data.Dataset.from_tensor_slices((caminhos, rotulos))
        .map(ler_imagem, num_parallel_calls=tf.data.AUTOTUNE)
        .cache()
    )
    if particao == "train":
        dados = dados.shuffle(
            len(caminhos), seed=SEMENTE, reshuffle_each_iteration=True
        )
    dados = (
        dados.map(lambda x, y: (tf.cast(x, tf.float32), y))
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    return dados, np.array(rotulos)


class LimiteTempo(tf.keras.callbacks.Callback):
    """Para o treino se ultrapassar o tempo máximo por modelo."""

    def __init__(self, segundos):
        super().__init__()
        self.segundos = segundos

    def on_train_begin(self, logs=None):
        self.inicio = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        if time.perf_counter() - self.inicio > self.segundos:
            print("  Limite de tempo atingido; a parar o treino.")
            self.model.stop_training = True


def configuracoes_a_avaliar(pedidos):
    """Lê as melhores configurações dos JSON produzidos pela pesquisa."""
    arquitetura = json.loads(
        (PASTA_RESULTADOS / "meta2_arquitetura_escolhida.json")
        .read_text(encoding="utf-8")
    )
    configuracoes = {
        "referencia": {
            "learning_rate": 0.001,
            "dropout_rate": 0.5,
            "val_accuracy_pesquisa": arquitetura["val_accuracy"],
        }
    }
    for nome in ("pso", "gwo"):
        ficheiro = PASTA_RESULTADOS / f"meta2_{nome}_melhor.json"
        if not ficheiro.exists():
            continue
        melhor = json.loads(ficheiro.read_text(encoding="utf-8"))
        configuracoes[nome] = {
            "learning_rate": melhor["learning_rate"],
            "dropout_rate": melhor["dropout_rate"],
            "val_accuracy_pesquisa": melhor["val_accuracy"],
        }

    em_falta = [nome for nome in pedidos if nome not in configuracoes]
    if em_falta:
        raise SystemExit(f"Configurações em falta: {em_falta}")
    estrutura = {
        "filtros_conv": arquitetura.get("filtros_conv", [16, 32]),
        "unidades_dense": arquitetura["unidades_dense"],
    }
    return estrutura, {n: configuracoes[n] for n in pedidos}


def metricas(verdadeiros, previstos):
    """Accuracy, precision, recall e F1 (por classe e macro) + matriz de confusão."""
    numero_classes = len(CLASSES)
    matriz = np.zeros((numero_classes, numero_classes), dtype=int)
    np.add.at(matriz, (verdadeiros, previstos), 1)

    vp = np.diag(matriz).astype(float)
    previstos_por_classe = matriz.sum(axis=0)  # vp + fp
    reais_por_classe = matriz.sum(axis=1)      # vp + fn
    precisao = np.divide(vp, previstos_por_classe,
                         out=np.zeros_like(vp), where=previstos_por_classe > 0)
    recall = np.divide(vp, reais_por_classe,
                       out=np.zeros_like(vp), where=reais_por_classe > 0)
    soma = precisao + recall
    f1 = np.divide(2 * precisao * recall, soma,
                   out=np.zeros_like(vp), where=soma > 0)

    return {
        "accuracy": float(vp.sum() / matriz.sum()),
        "precision_macro": float(precisao.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "precision": precisao,
        "recall": recall,
        "f1": f1,
        "matriz": matriz,
    }


def treinar_e_avaliar(nome, estrutura, config, treino, validacao, teste,
                      rotulos_teste):
    print(f"\n=== {nome.upper()} | lr={config['learning_rate']:.6f} | "
          f"dropout={config['dropout_rate']:.4f} ===")
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEMENTE)
    modelo = construir_cnn(
        estrutura["unidades_dense"], config["learning_rate"],
        config["dropout_rate"], estrutura["filtros_conv"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=PACIENCIA,
            restore_best_weights=True,
        ),
        LimiteTempo(LIMITE_MINUTOS_MODELO * 60),
    ]

    inicio = time.perf_counter()
    historico = modelo.fit(
        treino, validation_data=validacao, epochs=EPOCAS_MAXIMAS,
        callbacks=callbacks, verbose=2,
    )
    duracao = time.perf_counter() - inicio

    val_acc = historico.history["val_accuracy"]
    melhor_epoca = int(np.argmax(val_acc)) + 1

    probabilidades = modelo.predict(teste, verbose=0)
    previstos = np.argmax(probabilidades, axis=1)
    resultado = metricas(rotulos_teste, previstos)
    resultado.update({
        "modelo": nome,
        "learning_rate": config["learning_rate"],
        "dropout_rate": config["dropout_rate"],
        "val_accuracy_pesquisa": config["val_accuracy_pesquisa"],
        "val_accuracy_final": float(max(val_acc)),
        "melhor_epoca": melhor_epoca,
        "epocas_treinadas": len(val_acc),
        "tempo_treino_segundos": duracao,
    })

    PASTA_MODELOS.mkdir(exist_ok=True)
    modelo.save(PASTA_MODELOS / f"meta2_{nome}.keras")
    with (PASTA_RESULTADOS / f"meta2_final_{nome}_historico.csv").open(
        "w", newline="", encoding="utf-8"
    ) as ficheiro:
        escritor = csv.writer(ficheiro)
        chaves = ["loss", "accuracy", "val_loss", "val_accuracy"]
        escritor.writerow(["epoca"] + chaves)
        for i in range(len(val_acc)):
            escritor.writerow([i + 1] + [historico.history[c][i] for c in chaves])

    resultado["parametros"] = int(modelo.count_params())
    resultado["parado_por_tempo"] = int(duracao > LIMITE_MINUTOS_MODELO * 60)
    print(f"  Melhor época: {melhor_epoca}/{len(val_acc)} | "
          f"val={resultado['val_accuracy_final']:.4f} | "
          f"teste={resultado['accuracy']:.4f} | {duracao / 60:.1f} min")
    return resultado


def relatorio_texto(resultados, numero_treino, estrutura):
    linhas = [
        "Meta 2 — avaliação final no conjunto de teste",
        f"Arquitetura: filtros {estrutura['filtros_conv']}, "
        f"neurónios {estrutura['unidades_dense']}; "
        f"{resultados[0]['parametros']} parâmetros.",
        f"Treino final: {numero_treino} imagens (conjunto completo); "
        f"máx. {EPOCAS_MAXIMAS} épocas, EarlyStopping(val_accuracy, "
        f"paciência={PACIENCIA}), taxa de aprendizagem constante.",
        "",
        f"{'modelo':<11}{'lr':>10}{'dropout':>9}{'val_pesq':>10}"
        f"{'val_final':>10}{'acc':>8}{'prec':>8}{'recall':>8}{'f1':>8}",
    ]
    for r in resultados:
        linhas.append(
            f"{r['modelo']:<11}{r['learning_rate']:>10.6f}"
            f"{r['dropout_rate']:>9.4f}{r['val_accuracy_pesquisa']:>10.4f}"
            f"{r['val_accuracy_final']:>10.4f}{r['accuracy']:>8.4f}"
            f"{r['precision_macro']:>8.4f}{r['recall_macro']:>8.4f}"
            f"{r['f1_macro']:>8.4f}"
        )
    for r in resultados:
        linhas += ["", f"--- {r['modelo']} — por classe: precision | recall | F1"]
        for i, nome in enumerate(NOMES_CLASSES):
            linhas.append(f"{nome:<13}{r['precision'][i]:.4f} | "
                          f"{r['recall'][i]:.4f} | {r['f1'][i]:.4f}")
        linhas.append("Matriz de confusão (linhas = real, colunas = previsto)")
        linhas.append("classe," + ",".join(NOMES_CLASSES))
        for i, nome in enumerate(NOMES_CLASSES):
            linhas.append(nome + "," + ",".join(map(str, r["matriz"][i])))
    return "\n".join(linhas)


def guardar_csv(resultados):
    with (PASTA_RESULTADOS / "meta2_metricas_teste.csv").open(
        "w", newline="", encoding="utf-8"
    ) as ficheiro:
        campos = ["modelo", "learning_rate", "dropout_rate",
                  "val_accuracy_pesquisa", "val_accuracy_final", "accuracy",
                  "precision_macro", "recall_macro", "f1_macro",
                  "melhor_epoca", "epocas_treinadas", "tempo_treino_segundos",
                  "parametros", "parado_por_tempo"]
        escritor = csv.DictWriter(ficheiro, fieldnames=campos,
                                  extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(resultados)

    with (PASTA_RESULTADOS / "meta2_metricas_por_classe.csv").open(
        "w", newline="", encoding="utf-8"
    ) as ficheiro:
        escritor = csv.writer(ficheiro)
        escritor.writerow(["modelo", "classe", "precision", "recall", "f1",
                           "suporte"])
        for r in resultados:
            for i, nome in enumerate(NOMES_CLASSES):
                escritor.writerow([r["modelo"], nome, f"{r['precision'][i]:.4f}",
                                   f"{r['recall'][i]:.4f}", f"{r['f1'][i]:.4f}",
                                   int(r["matriz"][i].sum())])


def main():
    pedidos = sys.argv[1:] or ["pso", "gwo", "referencia"]
    estrutura, configuracoes = configuracoes_a_avaliar(pedidos)

    inicio_total = time.perf_counter()
    treino, rotulos_treino = carregar_particao("train")
    validacao, _ = carregar_particao("val")
    teste, rotulos_teste = carregar_particao("test")
    print(f"Treino: {len(rotulos_treino)} | teste: {len(rotulos_teste)} | "
          f"filtros: {estrutura['filtros_conv']} | "
          f"neurónios: {estrutura['unidades_dense']}")

    resultados = [
        treinar_e_avaliar(nome, estrutura, config, treino, validacao,
                          teste, rotulos_teste)
        for nome, config in configuracoes.items()
    ]

    texto = relatorio_texto(resultados, len(rotulos_treino), estrutura)
    (PASTA_RESULTADOS / "meta2_avaliacao_teste.txt").write_text(
        texto, encoding="utf-8")
    guardar_csv(resultados)
    print("\n" + texto)
    print(f"\nTempo total: {(time.perf_counter() - inicio_total) / 60:.1f} min")
    print("Resultados em resultados/meta2_avaliacao_teste.txt, "
          "meta2_metricas_teste.csv e meta2_metricas_por_classe.csv")


if __name__ == "__main__":
    main()
