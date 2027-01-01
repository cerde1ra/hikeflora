"""Tarefa 3: comparar o PSO da Meta 2 com Random Search usando o mesmo orçamento."""
import argparse
import json
from time import perf_counter

from pesquisa import ORCAMENTO, parametros, pso, random_search
from tarefa1 import PASTA
from relatorio3 import exportar, verificar

SAIDA = PASTA / "resultados" / "tarefa3"


def pesquisar():
    from tensorflow import keras
    from modelo import criar_extrator, extrair_vetores, treinar_topo

    SAIDA.mkdir(parents=True, exist_ok=True)
    modelo_guardado = PASTA / "resultados/tarefa2/hikeflora_tarefa2.keras"
    if modelo_guardado.is_file():
        modelo = keras.models.load_model(modelo_guardado, compile=False)
        extrator = modelo.get_layer("extrator_congelado")
        origem = "Base guardada na Tarefa 2"
    else:
        extrator = criar_extrator()
        origem = "MobileNetV2 ImageNet"
    print(origem)
    vetores = extrair_vetores(extrator)
    ensaios = []
    for nome, procurar in [("PSO", pso), ("Random Search", random_search)]:
        memoria = {}

        def avaliar(posicao):
            # Uma posição já avaliada pelo método não consome outro treino.
            chave = tuple(posicao.round(12))
            if chave in memoria:
                return memoria[chave]
            taxa, dropout = parametros(posicao)
            inicio = perf_counter()
            _, historico = treinar_topo(vetores, taxa, dropout)
            duracao = perf_counter() - inicio
            melhor = max(historico, key=lambda e: e["val_accuracy"])
            custo = 1 - melhor["val_accuracy"]
            numero = len(memoria) + 1
            ensaios.append({"metodo": nome, "ensaio": numero, "learning_rate": taxa,
                            "dropout": dropout, "val_accuracy": melhor["val_accuracy"],
                            "melhor_epoca": melhor["epoca"], "objetivo": custo,
                            "segundos": duracao, "historico": historico})
            memoria[chave] = custo
            print(f"{nome} {numero}/{ORCAMENTO}: validação {melhor['val_accuracy']:.2%}", flush=True)
            return custo

        procurar(avaliar, memoria)

    resultado = {"extrator": origem, "treino": 2200, "validacao": 1100, "semente": 42,
                 "batch_size": 32, "epocas_max": 12, "paciencia": 3, "unidades": 128,
                 "orcamento_por_metodo": ORCAMENTO, "ensaios": ensaios}
    # Publicar o resultado consolidado só quando os dois métodos terminarem.
    temporario = SAIDA / "pesquisa.tmp"
    temporario.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    temporario.replace(SAIDA / "pesquisa.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument("--testar", action="store_true", help="Conferir resultados existentes")
    grupo.add_argument("--excel", action="store_true", help="Recriar o Excel sem repetir o treino")
    args = parser.parse_args()
    if not args.testar and not args.excel:
        pesquisar()
    if not args.testar:
        exportar(SAIDA)
    verificar(SAIDA)
