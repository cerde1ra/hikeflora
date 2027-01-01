"""Conferência e Excel da Tarefa 3. O código de apresentação fica separado do PSO."""
import json
import math

from openpyxl import Workbook, load_workbook
from openpyxl.chart import LineChart, Reference, ScatterChart, Series
from pesquisa import ORCAMENTO, PARTICULAS

METODOS = ("PSO", "Random Search")
CAMPOS = ("metodo", "ensaio", "learning_rate", "dropout", "val_accuracy", "melhor_epoca",
          "objetivo", "segundos")


def ler_resultado(pasta):
    dados = json.loads((pasta / "pesquisa.json").read_text(encoding="utf-8"))
    ensaios = dados["ensaios"]
    if len(ensaios) != 2 * ORCAMENTO or (dados["treino"], dados["validacao"]) != (2200, 1100):
        raise ValueError("Número de ensaios ou de imagens incorreto")
    iniciais = []
    for metodo in METODOS:
        linhas = [r for r in ensaios if r["metodo"] == metodo]
        configs = [(r["learning_rate"], r["dropout"]) for r in linhas]
        if len(set(configs)) != ORCAMENTO or [r["ensaio"] for r in linhas] != list(range(1, ORCAMENTO+1)):
            raise ValueError(f"Orçamento ou numeração incorretos: {metodo}")
        iniciais.append(configs[:PARTICULAS])
        for r in linhas:
            if not (0.0001 <= r["learning_rate"] <= 0.01 and 0.2 <= r["dropout"] <= 0.7):
                raise ValueError("Híper-parâmetro fora do intervalo")
            historico = r["historico"]
            if not 1 <= len(historico) <= 12:
                raise ValueError("Número de épocas inválido")
            for i, e in enumerate(historico, 1):
                if e["epoca"] != i or not (0 <= e["val_accuracy"] <= 1 and 0 <= e["accuracy"] <= 1):
                    raise ValueError("Época ou accuracy inválida")
                if not all(math.isfinite(e[k]) and e[k] >= 0 for k in ("loss", "val_loss")):
                    raise ValueError("Loss inválida")
            melhor = max(historico, key=lambda e: e["val_accuracy"])
            if r["val_accuracy"] != melhor["val_accuracy"] or r["melhor_epoca"] != melhor["epoca"]:
                raise ValueError("Melhor época incorreta")
            if not math.isclose(r["objetivo"], 1-r["val_accuracy"], abs_tol=1e-10):
                raise ValueError("Função objetivo incorreta")
    if iniciais[0] != iniciais[1]:
        raise ValueError("Os métodos começaram em posições diferentes")
    return dados


def selecionar(ensaios):
    # max conserva o primeiro ensaio em caso de empate.
    melhor = max(ensaios, key=lambda r: r["val_accuracy"])
    return {k: melhor[k] for k in CAMPOS if k != "segundos"}


def exportar(pasta):
    dados = ler_resultado(pasta)
    ensaios = dados["ensaios"]
    livro = Workbook()
    resumo = livro.active
    resumo.title = "Resumo"
    resumo.append(["Parâmetro", "Valor"])
    for k, v in dados.items():
        if k != "ensaios":
            resumo.append([k, v])
    resumo.append(["Método", "Melhor accuracy", "Ensaio", "Tempo de treino do topo (s)"])
    tentativas = livro.create_sheet("Ensaios")
    tentativas.append(list(CAMPOS))
    epocas = livro.create_sheet("Épocas")
    epocas.append(["Método", "Ensaio", "Época", "Accuracy", "Val accuracy", "Loss", "Val loss"])
    evolucao = livro.create_sheet("Evolução")
    evolucao.append(["Ensaio", *METODOS])
    curvas = []
    for metodo in METODOS:
        linhas = [r for r in ensaios if r["metodo"] == metodo]
        melhor = selecionar(linhas)
        resumo.append([metodo, melhor["val_accuracy"], melhor["ensaio"], sum(r["segundos"] for r in linhas)])
        curva = []
        recorde = 0
        for r in linhas:
            tentativas.append([r[k] for k in CAMPOS])
            for e in r["historico"]:
                epocas.append([metodo, r["ensaio"], e["epoca"], e["accuracy"], e["val_accuracy"], e["loss"], e["val_loss"]])
            recorde = max(recorde, r["val_accuracy"])
            curva.append(recorde)
        curvas.append(curva)
    for i in range(ORCAMENTO):
        evolucao.append([i+1, curvas[0][i], curvas[1][i]])
    grafico = LineChart()
    grafico.title = "Melhor accuracy de validação acumulada"
    grafico.add_data(Reference(evolucao, min_col=2, max_col=3, min_row=1, max_row=ORCAMENTO+1), titles_from_data=True)
    grafico.set_categories(Reference(evolucao, min_col=1, min_row=2, max_row=ORCAMENTO+1))
    evolucao.add_chart(grafico, "E2")

    # Cada ponto é um treino; a cor/símbolo identifica o método.
    for coluna, nome, celula in [(3, "Learning rate", "J2"), (4, "Dropout", "J18")]:
        grafico = ScatterChart()
        grafico.title = f"Accuracy de validação por {nome}"
        grafico.x_axis.title = nome
        grafico.y_axis.title = "Accuracy de validação"
        if coluna == 3:
            grafico.x_axis.scaling.logBase = 10
        for i, metodo in enumerate(METODOS):
            inicio = 2 + i*ORCAMENTO
            fim = inicio + ORCAMENTO - 1
            x = Reference(tentativas, min_col=coluna, min_row=inicio, max_row=fim)
            y = Reference(tentativas, min_col=5, min_row=inicio, max_row=fim)
            serie = Series(y, x, title=metodo)
            serie.marker.symbol = ("circle", "triangle")[i]
            serie.graphicalProperties.line.noFill = True
            grafico.series.append(serie)
        tentativas.add_chart(grafico, celula)
    resumo.column_dimensions["A"].width = 25
    resumo.column_dimensions["B"].width = 44
    livro.save(pasta / "comparacao.xlsx")
    config = selecionar(ensaios)
    (pasta / "configuracao_tarefa4.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def verificar(pasta):
    ensaios = ler_resultado(pasta)["ensaios"]
    escolhido = json.loads((pasta / "configuracao_tarefa4.json").read_text(encoding="utf-8"))
    if escolhido != selecionar(ensaios):
        raise ValueError("Configuração exportada incorreta")
    livro = load_workbook(pasta / "comparacao.xlsx", read_only=True)
    try:
        linhas = list(livro["Ensaios"].values)
        if len(linhas) != len(ensaios)+1 or tuple(linhas[0]) != CAMPOS:
            raise ValueError("Tabela de ensaios incompleta")
        for linha, registo in zip(linhas[1:], ensaios):
            for valor, nome in zip(linha, CAMPOS):
                esperado = registo[nome]
                if isinstance(esperado, str):
                    igual = valor == esperado
                else:
                    igual = math.isclose(valor, esperado, abs_tol=1e-12)
                if not igual:
                    raise ValueError(f"Excel incorreto no campo {nome}")
    finally:
        livro.close()
    for metodo in METODOS:
        melhor = selecionar([r for r in ensaios if r["metodo"] == metodo])
        print(f"{metodo}: {ORCAMENTO} configurações; melhor validação {melhor['val_accuracy']:.2%}")
    print("Configuração para a Tarefa 4:", escolhido)
    print("TAREFA 3 OK")
