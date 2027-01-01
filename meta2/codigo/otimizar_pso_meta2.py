"""Otimiza learning rate e dropout da CNN usando o PSO clássico.

Condições iguais às do GWO (otimizar_gwo_meta2.py): 5 agentes, 8 iterações,
45 posições avaliadas, 18 épocas por treino, mesma população inicial,
mesma função objetivo (meta2_comum.FuncaoObjetivo) e mesmo espaço de pesquisa.
"""

import csv
import json
import time

import numpy as np

from meta2_comum import (
    DROPOUT_MAX,
    DROPOUT_MIN,
    PASTA_RESULTADOS,
    SEMENTE,
    FuncaoObjetivo,
    carregar_dataset,
    ler_arquitetura,
)


NUMERO_PARTICULAS = 5
ITERACOES = 8               

ORCAMENTO_TREINOS = NUMERO_PARTICULAS * (ITERACOES + 1)
MAXIMO_ITERACOES = 3 * ITERACOES  
EPOCAS_POR_TESTE = 18
INERCIA = 0.729            
PESO_PESSOAL = 1.49
PESO_GLOBAL = 1.49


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

    ficheiro_csv = PASTA_RESULTADOS / "meta2_pso_historico.csv"
    with ficheiro_csv.open("w", newline="", encoding="utf-8") as ficheiro:
        objetivo = FuncaoObjetivo(
            arquitetura, EPOCAS_POR_TESTE, csv.writer(ficheiro), ficheiro
        )

      
        posicoes = np.random.RandomState(SEMENTE).uniform(
            0.0, 1.0, (NUMERO_PARTICULAS, 2)
        )
        velocidades = np.zeros((NUMERO_PARTICULAS, 2))
        gerador = np.random.default_rng(SEMENTE)

        inicio_pesquisa = time.perf_counter()
        melhores_pessoais = posicoes.copy()
        custos_pessoais = np.array([objetivo(posicao) for posicao in posicoes])
        indice_melhor = int(np.argmin(custos_pessoais))
        melhor_global = melhores_pessoais[indice_melhor].copy()
        custo_global = float(custos_pessoais[indice_melhor])

        iteracao = 0
        while (len(objetivo.treinos) < ORCAMENTO_TREINOS
               and iteracao < MAXIMO_ITERACOES):
            iteracao += 1
            for indice in range(NUMERO_PARTICULAS):
                if len(objetivo.treinos) >= ORCAMENTO_TREINOS:
                    break
                aleatorio_pessoal = gerador.random(2)
                aleatorio_global = gerador.random(2)

                velocidades[indice] = (
                    INERCIA * velocidades[indice]
                    + PESO_PESSOAL * aleatorio_pessoal
                    * (melhores_pessoais[indice] - posicoes[indice])
                    + PESO_GLOBAL * aleatorio_global
                    * (melhor_global - posicoes[indice])
                )
                nova_posicao = posicoes[indice] + velocidades[indice]
               
                fora = (nova_posicao < 0.0) | (nova_posicao > 1.0)
                velocidades[indice][fora] = 0.0
                posicoes[indice] = np.clip(nova_posicao, 0.0, 1.0)

                custo = objetivo(posicoes[indice])
                if custo < custos_pessoais[indice]:
                    melhores_pessoais[indice] = posicoes[indice].copy()
                    custos_pessoais[indice] = custo
                if custo < custo_global:
                    melhor_global = posicoes[indice].copy()
                    custo_global = custo

            print(
                f"Iteração {iteracao} | treinos {len(objetivo.treinos)}/"
                f"{ORCAMENTO_TREINOS} | melhor val_accuracy={1.0 - custo_global:.4f}"
            )

        tempo_total = time.perf_counter() - inicio_pesquisa

    melhor = objetivo.melhor()
    melhor_configuracao = {
        "algoritmo": "PSO",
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
        "agentes": NUMERO_PARTICULAS,
        "iteracoes_previstas": ITERACOES,
        "iteracoes_realizadas": iteracao,
        "epocas_por_treino": EPOCAS_POR_TESTE,
        "inercia": INERCIA,
        "peso_pessoal": PESO_PESSOAL,
        "peso_global": PESO_GLOBAL,
        "parametros": melhor["parametros"],
        "tempo_total_segundos": tempo_total,
        "tempo_treinos_segundos": objetivo.tempo_treino_total(),
    }
    ficheiro_melhor = PASTA_RESULTADOS / "meta2_pso_melhor.json"
    ficheiro_melhor.write_text(
        json.dumps(melhor_configuracao, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nPesquisa PSO concluída.")
    print(f"Chamadas à função objetivo: {objetivo.chamadas}")
    print(f"Treinos realizados: {len(objetivo.treinos)} "
          f"(orçamento: {ORCAMENTO_TREINOS}) em {iteracao} iterações")
    print(f"Melhor learning rate: {melhor['learning_rate']:.8f}")
    print(f"Melhor dropout: {melhor['dropout_rate']:.4f}")
    print(f"Melhor accuracy de validação: {melhor['val_accuracy']:.4f} "
          f"(treino {melhor['treino']})")
    print(f"Tempo total da pesquisa: {tempo_total / 60:.1f} minutos")
    print(f"Histórico guardado em: {ficheiro_csv}")
    print(f"Melhor configuração guardada em: {ficheiro_melhor}")


if __name__ == "__main__":
    main()
