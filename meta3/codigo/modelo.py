"""Parte comum às tarefas 2 e 3: preparar imagens, extrair características e treinar o topo."""
import numpy as np
import tensorflow as tf
from tensorflow import keras

from tarefa1 import CLASSES, DATASET, SAIDA as LISTAS, ler_csv

TAMANHO = 128
BATCH = 32
SEMENTE = 42
EPOCAS = 12


def imagem_rgb(caminho):
    dados = tf.io.read_file(caminho)
    imagem = tf.io.decode_jpeg(dados, channels=3)
    return tf.image.resize(imagem, (TAMANHO, TAMANHO), method="bilinear")


def criar_extrator():
    # A base ImageNet fica congelada durante todas as experiências.
    base = keras.applications.MobileNetV2(weights="imagenet", include_top=False,
                                           input_shape=(TAMANHO, TAMANHO, 3))
    base.trainable = False
    entrada = keras.Input((TAMANHO, TAMANHO, 3))
    normalizada = keras.layers.Rescaling(1/127.5, offset=-1)(entrada)
    mapas = base(normalizada, training=False)
    vetor = keras.layers.GlobalAveragePooling2D()(mapas)
    extrator = keras.Model(entrada, vetor, name="extrator_congelado")
    extrator.trainable = False
    return extrator


def extrair_vetores(extrator):
    # Ler apenas treino e validação. A base fixa permite reutilizar os mesmos vetores.
    vetores = {}
    for nome, esperado in [("treino_25", 2200), ("validacao", 1100)]:
        linhas = ler_csv(LISTAS / f"{nome}.csv")
        caminhos = [str(DATASET / l["caminho_relativo"]) for l in linhas]
        rotulos = [list(CLASSES).index(f"{int(l['species_id']):04d}") for l in linhas]
        if len(rotulos) != esperado:
            raise ValueError(f"Verifica a lista {nome}")
        print(f"{nome}: {esperado} imagens", flush=True)
        fotos = tf.data.Dataset.from_tensor_slices(caminhos).map(imagem_rgb)
        x = extrator.predict(fotos.batch(BATCH).prefetch(1), verbose=2)
        vetores[nome] = x, np.array(rotulos)
    return vetores


def treinar_topo(vetores, taxa, dropout):
    # Reiniciar a semente para comparar os candidatos com as mesmas condições iniciais.
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEMENTE)
    topo = keras.Sequential([
        keras.Input((1280,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(len(CLASSES), activation="softmax")
    ], name="classificador")
    topo.compile(optimizer=keras.optimizers.Adam(taxa),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    parada = keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max",
                                           patience=3, restore_best_weights=True)
    x, y = vetores["treino_25"]
    treino = topo.fit(x, y, validation_data=vetores["validacao"], epochs=EPOCAS,
                      batch_size=BATCH, shuffle=True, callbacks=[parada], verbose=0)
    historico = []
    for i in range(len(treino.history["loss"])):
        epoca = {"epoca": i+1}
        for nome, valores in treino.history.items():
            epoca[nome] = float(valores[i])
            if not np.isfinite(epoca[nome]):
                raise ValueError(f"Métrica inválida: {nome}")
        historico.append(epoca)
    return topo, historico
