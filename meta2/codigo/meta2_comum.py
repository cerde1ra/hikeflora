"""Funções partilhadas pelos ensaios da Meta 2 do HikeFlora."""

import json
import random
import time
from pathlib import Path

import numpy as np
import tensorflow as tf


PASTA_PROJETO = Path(__file__).resolve().parent
PASTA_DATASET = PASTA_PROJETO / "dataset"
PASTA_RESULTADOS = PASTA_PROJETO / "resultados"

CLASSES = ["0008", "0172", "0200", "0225", "0237"]
NOMES_CLASSES = [
    "Gerânio", "Alfazema", "Papoila", "Trevo-branco", "Morangueiro"
]

TAMANHO_IMAGEM = (128, 128)
BATCH_SIZE = 32
SEMENTE = 42
IMAGENS_TREINO_POR_CLASSE = 440  # 25% das 1760 imagens de treino
FILTROS_BASE = [16, 32]          # bloco convolucional da Meta I

# Espaço de pesquisa comum ao PSO e ao GWO (os agentes movem-se em [0, 1]²).
LR_EXPOENTE_MIN, LR_EXPOENTE_MAX = -4, -2   # taxa de aprendizagem 1e-4 a 1e-2
DROPOUT_MIN, DROPOUT_MAX = 0.2, 0.7


def ficheiros_da_classe(pasta):
    """Devolve as imagens JPG, JPEG ou PNG de uma pasta, por ordem."""
    ficheiros = []
    for extensao in ("*.jpg", "*.jpeg", "*.png"):
        ficheiros.extend(pasta.glob(extensao))
    return sorted(ficheiros)


def carregar_dataset(particao, usar_subconjunto=False):
    """Carrega imagens por lotes; o subconjunto de treino mantém as classes equilibradas."""
    caminhos = []
    rotulos = []

    for indice, classe in enumerate(CLASSES):
        pasta_classe = PASTA_DATASET / particao / classe
        ficheiros = ficheiros_da_classe(pasta_classe)

        if usar_subconjunto:
            gerador = random.Random(SEMENTE + indice)
            gerador.shuffle(ficheiros)
            ficheiros = ficheiros[:IMAGENS_TREINO_POR_CLASSE]

        if not ficheiros:
            raise FileNotFoundError(f"Não encontrei imagens em {pasta_classe}")

        if usar_subconjunto and len(ficheiros) < IMAGENS_TREINO_POR_CLASSE:
            raise ValueError(
                f"A classe {classe} precisa de pelo menos "
                f"{IMAGENS_TREINO_POR_CLASSE} imagens de treino."
            )

        caminhos.extend(str(ficheiro) for ficheiro in ficheiros)
        rotulos.extend([indice] * len(ficheiros))

    # Lê e redimensiona cada imagem quando for necessária para o treino.
    def ler_imagem(caminho, rotulo):
        conteudo = tf.io.read_file(caminho)
        imagem = tf.io.decode_jpeg(conteudo, channels=3)
        imagem = tf.image.resize(imagem, TAMANHO_IMAGEM)
        return imagem, rotulo

    dados = tf.data.Dataset.from_tensor_slices((caminhos, rotulos))
    if particao == "train":
        dados = dados.shuffle(
            len(caminhos), seed=SEMENTE, reshuffle_each_iteration=True
        )
    dados = dados.map(ler_imagem).batch(BATCH_SIZE)
    return dados, len(caminhos)


def construir_cnn(unidades_dense, learning_rate, dropout_rate,
                  filtros=FILTROS_BASE):
    """Cria a CNN: um bloco Conv2D 3x3 + MaxPooling por cada valor de `filtros`,
    seguido das camadas densas indicadas, dropout e saída softmax."""
    camadas = [
        tf.keras.Input(shape=(128, 128, 3)),
        tf.keras.layers.Rescaling(1.0 / 255),
    ]
    for numero_filtros in filtros:
        camadas.append(tf.keras.layers.Conv2D(numero_filtros, 3, activation="relu"))
        camadas.append(tf.keras.layers.MaxPooling2D(2))
    camadas.append(tf.keras.layers.Flatten())

    # Adiciona uma ou duas camadas densas conforme a arquitetura testada.
    for numero_neuronios in unidades_dense:
        camadas.append(
            tf.keras.layers.Dense(numero_neuronios, activation="relu")
        )

    camadas.extend([
        tf.keras.layers.Dropout(dropout_rate),
        tf.keras.layers.Dense(len(CLASSES), activation="softmax"),
    ])

    modelo = tf.keras.Sequential(camadas)
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def converter_configuracao(posicao):
    """Converte uma posição em [0, 1]² na taxa de aprendizagem e no dropout."""
    # Escala logarítmica para a taxa de aprendizagem; linear para o dropout.
    expoente = LR_EXPOENTE_MIN + (LR_EXPOENTE_MAX - LR_EXPOENTE_MIN) * float(posicao[0])
    learning_rate = 10 ** expoente
    dropout_rate = DROPOUT_MIN + (DROPOUT_MAX - DROPOUT_MIN) * float(posicao[1])
    return learning_rate, dropout_rate


def ler_arquitetura():
    """Lê a arquitetura escolhida por comparar_arquiteturas_meta2.py."""
    ficheiro = PASTA_RESULTADOS / "meta2_arquitetura_escolhida.json"
    if not ficheiro.exists():
        raise FileNotFoundError(
            "Executa primeiro comparar_arquiteturas_meta2.py para escolher "
            "a arquitetura."
        )
    arquitetura = json.loads(ficheiro.read_text(encoding="utf-8"))
    arquitetura.setdefault("filtros_conv", FILTROS_BASE)
    return arquitetura


class FuncaoObjetivo:
    """Função objetivo comum ao PSO e ao GWO.

    Recebe uma posição, treina a CNN durante `epocas` com o subconjunto de
    treino e devolve 1 - melhor val_accuracy. Como o treino usa semente fixa,
    a mesma configuração dá sempre o mesmo valor: uma posição já treinada é
    respondida da memória, sem gastar outro treino. O CSV regista todas as
    chamadas e indica quais foram repetidas.
    """

    CABECALHO = [
        "chamada", "treino", "repetida", "learning_rate", "dropout_rate",
        "val_accuracy", "melhor_epoca", "funcao_objetivo", "parametros",
        "tempo_segundos",
    ]

    def __init__(self, arquitetura, epocas, escritor_csv, ficheiro_csv):
        self.filtros = arquitetura["filtros_conv"]
        self.unidades_dense = arquitetura["unidades_dense"]
        self.epocas = epocas
        self.escritor = escritor_csv
        self.ficheiro = ficheiro_csv
        self.memoria = {}
        self.treinos = []
        self.chamadas = 0
        self.escritor.writerow(self.CABECALHO)

    def __call__(self, posicao):
        self.chamadas += 1
        chave = tuple(round(float(valor), 12) for valor in posicao)
        repetida = chave in self.memoria
        if not repetida:
            self.memoria[chave] = self._treinar(posicao)
        r = self.memoria[chave]

        self.escritor.writerow([
            self.chamadas, r["treino"], int(repetida),
            f"{r['learning_rate']:.8f}", f"{r['dropout_rate']:.4f}",
            f"{r['val_accuracy']:.6f}", r["melhor_epoca"],
            f"{r['funcao_objetivo']:.6f}", r["parametros"],
            "0.00" if repetida else f"{r['tempo_segundos']:.2f}",
        ])
        self.ficheiro.flush()
        print(
            f"Chamada {self.chamadas} | treino {r['treino']}"
            f"{' (repetida, sem treinar)' if repetida else ''} | "
            f"lr={r['learning_rate']:.6f} | dropout={r['dropout_rate']:.3f} | "
            f"val_accuracy={r['val_accuracy']:.4f}"
        )
        return r["funcao_objetivo"]

    def _treinar(self, posicao):

        estado_numpy = np.random.get_state()
        estado_python = random.getstate()
        try:
            learning_rate, dropout_rate = converter_configuracao(posicao)
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(SEMENTE)
            treino, _ = carregar_dataset("train", usar_subconjunto=True)
            validacao, _ = carregar_dataset("val")
            modelo = construir_cnn(
                self.unidades_dense, learning_rate, dropout_rate, self.filtros
            )

            inicio = time.perf_counter()
            historico = modelo.fit(
                treino, validation_data=validacao, epochs=self.epocas, verbose=0
            )
            duracao = time.perf_counter() - inicio

            valores = historico.history["val_accuracy"]
            melhor_epoca = int(np.argmax(valores)) + 1
            accuracy = float(max(valores))
            resultado = {
                "treino": len(self.treinos) + 1,
                "posicao": [float(valor) for valor in posicao],
                "learning_rate": learning_rate,
                "dropout_rate": dropout_rate,
                "val_accuracy": accuracy,
                "melhor_epoca": melhor_epoca,
                "funcao_objetivo": 1.0 - accuracy,
                "parametros": int(modelo.count_params()),
                "tempo_segundos": duracao,
            }
            self.treinos.append(resultado)
            del modelo
            return resultado
        finally:
            np.random.set_state(estado_numpy)
            random.setstate(estado_python)

    def melhor(self):
        """Melhor configuração treinada (em empate, a encontrada primeiro)."""
        return min(self.treinos, key=lambda r: r["funcao_objetivo"])

    def tempo_treino_total(self):
        return sum(r["tempo_segundos"] for r in self.treinos)
