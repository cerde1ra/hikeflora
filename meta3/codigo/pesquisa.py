"""Os dois métodos escolhem posições. A função avaliar treina o topo e devolve o custo."""
import numpy as np

SEMENTE = 42
PARTICULAS = 5
ORCAMENTO = 20


def parametros(posicao):
    # A taxa varia por ordens de grandeza; o dropout varia em escala linear.
    taxa = 10 ** (-4 + 2 * float(posicao[0]))
    dropout = 0.2 + 0.5 * float(posicao[1])
    return taxa, dropout


def populacao_inicial():
    return np.random.RandomState(SEMENTE).uniform(size=(PARTICULAS, 2))


def random_search(avaliar, memoria):
    gerador = np.random.default_rng(SEMENTE + 1)
    for posicao in populacao_inicial():
        avaliar(posicao)
    while len(memoria) < ORCAMENTO:
        avaliar(gerador.random(2))


def pso(avaliar, memoria):
    gerador = np.random.default_rng(SEMENTE)
    posicoes = populacao_inicial()
    velocidades = np.zeros_like(posicoes)
    melhores = posicoes.copy()
    custos = np.array([avaliar(p) for p in posicoes])

    while len(memoria) < ORCAMENTO:
        total_anterior = len(memoria)
        for i in range(PARTICULAS):
            # A partícula combina inércia, experiência própria e melhor posição do grupo.
            global_melhor = melhores[np.argmin(custos)]
            pessoal = 1.49 * gerador.random(2) * (melhores[i] - posicoes[i])
            social = 1.49 * gerador.random(2) * (global_melhor - posicoes[i])
            velocidades[i] = 0.729 * velocidades[i] + pessoal + social
            nova = posicoes[i] + velocidades[i]
            velocidades[i][(nova < 0) | (nova > 1)] = 0
            posicoes[i] = np.clip(nova, 0, 1)
            custo = avaliar(posicoes[i])
            if custo < custos[i]:
                melhores[i] = posicoes[i]
                custos[i] = custo
            if len(memoria) == ORCAMENTO:
                return
        # Se todo o enxame ficar parado, recomeçar com a pior partícula.
        if len(memoria) == total_anterior:
            i = int(np.argmax(custos))
            posicoes[i] = gerador.random(2)
            velocidades[i] = 0
            melhores[i] = posicoes[i]
            custos[i] = avaliar(posicoes[i])
