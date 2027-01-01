"""Otimiza learning rate e dropout da CNN usando o GWO da SwarmPackagePy.

Condições iguais às do PSO (otimizar_pso_meta2.py): 5 agentes, 8 iterações,
45 posições avaliadas, 18 épocas por treino, mesma população inicial,
mesma função objetivo (meta2_comum.FuncaoObjetivo) e mesmo espaço de pesquisa.

A biblioteca volta a chamar a função objetivo para o líder alfa, para a melhor
solução global e para a população final. Essas posições já foram treinadas,
por isso a FuncaoObjetivo responde-lhes da memória: há mais chamadas do que
treinos, mas o número de treinos (45) é igual ao do PSO.
"""

import csv
import json
import time

import numpy as np
import SwarmPackagePy as swarm

from meta2_comum import (
    DROPOUT_MAX,
    DROPOUT_MIN,
    PASTA_RESULTADOS,
    SEMENTE,
    FuncaoObjetivo,
    carregar_dataset,
    ler_arquitetura,
)


NUMERO_LOBOS = 5
ITERACOES = 8               
EPOCAS_POR_TESTE = 18


def main():
    PASTA_RESULTADOS.mkdir(exist_ok=True)
    arquitetura = ler_arquitetura()
    _, numero_treino = carregar_dataset("train", usar_subconjunto=True)
    _, numero_validacao = carregar_dataset("val")
    print(
        f"Arquitetura fixa: filtros {arquitetura['filtros_conv']}, neurónios "
        f"{arquitetura['unidades_dense']}; treino reduzido: {numero_treino}; "
        f"validação: {numero_validacao}; dropout em [{DROPOUT_MIN}, {DROPOUT_MAX}]."
    )

    ficheiro_csv = PASTA_RESULTADOS / "meta2_gwo_historico.csv"
    with ficheiro_csv.open("w", newline="", encoding="utf-8") as ficheiro:
        objetivo = FuncaoObjetivo(
            arquitetura, EPOCAS_POR_TESTE, csv.writer(ficheiro), ficheiro
        )

        np.random.seed(SEMENTE)
        inicio_pesquisa = time.perf_counter()
        algoritmo = swarm.gwo(
            NUMERO_LOBOS, objetivo, 0.0, 1.0, 2, ITERACOES
        )
        tempo_total = time.perf_counter() - inicio_pesquisa

    melhor = objetivo.melhor()
    melhor_configuracao = {
        "algoritmo": "GWO",
        "filtros_conv": arquitetura["filtros_conv"],
        "unidades_dense": arquitetura["unidades_dense"],
        "learning_rate": melhor["learning_rate"],
        "dropout_rate": melhor["dropout_rate"],
        "val_accuracy": melhor["val_accuracy"],
        "melhor_epoca": melhor["melhor_epoca"],
        "funcao_objetivo": melhor["funcao_objetivo"],
        "encontrada_no_treino": melhor["treino"],
        "posicao": melhor["posicao"],
        "chamadas_funcao_objetivo": objetivo.chamadas,
        "treinos_realizados": len(objetivo.treinos),
        "agentes": NUMERO_LOBOS,
        "iteracoes": ITERACOES,
        "epocas_por_treino": EPOCAS_POR_TESTE,
        "parametros": melhor["parametros"],
        "tempo_total_segundos": tempo_total,
        "tempo_treinos_segundos": objetivo.tempo_treino_total(),
        "melhor_posicao_gwo": [float(valor) for valor in algoritmo.get_Gbest()],
    }
    ficheiro_melhor = PASTA_RESULTADOS / "meta2_gwo_melhor.json"
    ficheiro_melhor.write_text(
        json.dumps(melhor_configuracao, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nPesquisa GWO concluída.")
    print(f"Chamadas à função objetivo: {objetivo.chamadas}")
    print(f"Treinos realizados: {len(objetivo.treinos)} (esperados: 45)")
    print(f"Melhor learning rate: {melhor['learning_rate']:.8f}")
    print(f"Melhor dropout: {melhor['dropout_rate']:.4f}")
    print(f"Melhor accuracy de validação: {melhor['val_accuracy']:.4f} "
          f"(treino {melhor['treino']})")
    print(f"Tempo total da pesquisa: {tempo_total / 60:.1f} minutos")
    print(f"Histórico guardado em: {ficheiro_csv}")
    print(f"Melhor configuração guardada em: {ficheiro_melhor}")

    if len(objetivo.treinos) != 5 * (ITERACOES + 1):
        print("ATENÇÃO: o número de treinos não foi 45; "
              "confirma a versão da SwarmPackagePy.")


if __name__ == "__main__":
    main()
