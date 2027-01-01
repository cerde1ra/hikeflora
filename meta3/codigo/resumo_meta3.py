"""Junta os resultados das Tarefas 2 a 5 num Excel e desenha os gráficos do relatório."""
import csv
import json

import numpy as np
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference, ScatterChart, Series
from openpyxl.drawing.image import Image as ImagemExcel

from tarefa1 import PASTA

R = PASTA / "resultados"
SAIDA = R / "graficos"
AZUL, LARANJA, CINZA, TEXTO = "#257de0", "#f47230", "#666666", "#191919"
METODOS = {"PSO": (AZUL, "o"), "Random Search": (LARANJA, "^")}


def ler(caminho):
    return json.loads((R / caminho).read_text(encoding="utf-8"))


def estilo(eixo):
    for lado in ("top", "right"):
        eixo.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        eixo.spines[lado].set_color("#bbbbbb")
    eixo.tick_params(colors=CINZA, labelsize=9)
    eixo.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    eixo.set_axisbelow(True)


def percentagem(eixo, casas=0):
    from matplotlib.ticker import FuncFormatter
    eixo.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.{casas}%}".replace(".", ",")))


def graficos(pesquisa, estudo, historico):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.labelcolor": TEXTO, "axes.titlecolor": TEXTO})
    SAIDA.mkdir(exist_ok=True)
    ensaios = pesquisa["ensaios"]

    # Modelo de referência
    figura, eixo = plt.subplots(figsize=(6.4, 3.2))
    epocas = [h["epoca"] for h in historico]
    for chave, cor, nome in [("accuracy", AZUL, "Treino"), ("val_accuracy", LARANJA, "Validação")]:
        eixo.plot(epocas, [h[chave] for h in historico], color=cor, linewidth=2, marker="o",
                  markersize=5, label=nome)
    melhor = max(historico, key=lambda h: h["val_accuracy"])
    eixo.annotate(f"melhor época ({melhor['epoca']})", (melhor["epoca"], melhor["val_accuracy"]),
                  xytext=(0, -22), textcoords="offset points", ha="center", fontsize=8, color=CINZA)
    eixo.set_xlabel("Época")
    eixo.set_ylabel("Accuracy")
    eixo.set_title("Modelo de referência (lr 0,001, dropout 0,3)", loc="left")
    percentagem(eixo)
    estilo(eixo)
    eixo.legend(frameon=False, fontsize=9)
    figura.tight_layout()
    figura.savefig(SAIDA / "fig_referencia.png", dpi=200)
    plt.close(figura)

    # Sensibilidade aos híper-parâmetros
    figura, eixos = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for metodo, (cor, marcador) in METODOS.items():
        linhas = [r for r in ensaios if r["metodo"] == metodo]
        for eixo, chave in zip(eixos, ("learning_rate", "dropout")):
            eixo.scatter([r[chave] for r in linhas], [r["val_accuracy"] for r in linhas], s=42,
                         color=cor, marker=marcador, edgecolor="white", linewidth=1.2, label=metodo,
                         alpha=0.9)
    eixos[0].set_xscale("log")
    eixos[0].set_xlabel("Learning rate (escala log.)")
    eixos[1].set_xlabel("Dropout")
    eixos[0].set_ylabel("Accuracy de validação")
    eixos[0].set_title("(a) Learning rate", loc="left")
    eixos[1].set_title("(b) Dropout", loc="left")
    for eixo in eixos:
        estilo(eixo)
    percentagem(eixos[0], 1)
    figura.legend(*eixos[0].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=2,
                  loc="upper center", bbox_to_anchor=(0.5, 1.0))
    figura.tight_layout(rect=(0, 0, 1, 0.93))
    figura.savefig(SAIDA / "fig_sensibilidade.png", dpi=200)
    plt.close(figura)

    # Convergência
    figura, eixo = plt.subplots(figsize=(6.4, 3.0))
    for metodo, (cor, _) in METODOS.items():
        valores = np.maximum.accumulate([r["val_accuracy"] for r in ensaios if r["metodo"] == metodo])
        eixo.step(range(1, len(valores) + 1), valores, where="post", color=cor, linewidth=2, label=metodo)
        eixo.text(len(valores) + 0.3, valores[-1], f"{valores[-1]:.2%}".replace(".", ","),
                  color=TEXTO, fontsize=8, va="center")
    eixo.axvline(5.5, color="#bbbbbb", linestyle=":", linewidth=1)
    eixo.text(5.7, 0.8945, "fim das 5 posições iniciais", fontsize=8, color=CINZA)
    eixo.set_xlabel("Configurações avaliadas")
    eixo.set_ylabel("Melhor accuracy de validação")
    eixo.set_xlim(0.5, 23)
    eixo.set_ylim(0.891, 0.896)
    eixo.set_yticks([0.891, 0.892, 0.893, 0.894, 0.895, 0.896])
    eixo.set_xticks(range(0, 21, 5))
    percentagem(eixo, 1)
    estilo(eixo)
    eixo.legend(frameon=False, fontsize=9, loc="lower right")
    figura.tight_layout()
    figura.savefig(SAIDA / "fig_convergencia.png", dpi=200)
    plt.close(figura)

    # Tamanho do conjunto de treino
    linhas = estudo["experiencias"]
    imagens = [r["imagens"] for r in linhas]
    figura, eixos = plt.subplots(1, 2, figsize=(7.2, 3.0))
    eixos[0].plot(imagens, [r["val_accuracy"] for r in linhas], color=AZUL, linewidth=2, marker="o", markersize=6)
    for r in linhas:
        eixos[0].annotate(f"{r['percentagem']}%\n{r['val_accuracy']:.1%}".replace(".", ","),
                          (r["imagens"], r["val_accuracy"]), xytext=(0, 8), textcoords="offset points",
                          ha="center", fontsize=8, color=TEXTO)
    eixos[0].set_ylim(0.88, 0.925)
    eixos[0].set_xlim(1300, 9700)
    eixos[0].set_title("(a) Accuracy de validação", loc="left")
    percentagem(eixos[0])
    eixos[1].bar(imagens, [r["total_s"] for r in linhas], width=1100, color=AZUL)
    eixos[1].set_title("(b) Tempo de treino (s)", loc="left")
    for eixo in eixos:
        eixo.set_xlabel("Imagens de treino")
        eixo.set_xticks(imagens)
        estilo(eixo)
    figura.tight_layout()
    figura.savefig(SAIDA / "fig_tamanho_treino.png", dpi=200)
    plt.close(figura)


def excel(referencia, historico, pesquisa, estudo, teste):
    livro = Workbook()
    folha = livro.active
    folha.title = "Resumo"
    folha.append(["Etapa", "Configuração", "Imagens de treino", "Accuracy de validação", "Accuracy de teste"])
    folha.append(["Tarefa 2 · referência", "lr 0,001 · dropout 0,3", referencia["treino"],
                  referencia["val_accuracy"], None])
    for metodo in ("PSO", "Random Search"):
        melhor = max((r for r in pesquisa["ensaios"] if r["metodo"] == metodo), key=lambda r: r["val_accuracy"])
        folha.append([f"Tarefa 3 · melhor {metodo}",
                      f"lr {melhor['learning_rate']:.5f} · dropout {melhor['dropout']:.3f}",
                      pesquisa["treino"], melhor["val_accuracy"], None])
    for r in estudo["experiencias"]:
        folha.append([f"Tarefa 4 · {r['percentagem']}% do treino", "configuração do PSO", r["imagens"],
                      r["val_accuracy"], None])
    folha.append(["Tarefa 5 · modelo final (teste)", f"{estudo['percentagem_escolhida']}% do treino",
                  88 * estudo["percentagem_escolhida"], None, teste["accuracy"]])
    for linha in folha.iter_rows(min_row=2, min_col=4, max_col=5):
        for celula in linha:
            celula.number_format = "0.00%"

    epocas = livro.create_sheet("T2 Épocas")
    epocas.append(["Época", "Accuracy treino", "Accuracy validação", "Loss treino", "Loss validação"])
    for h in historico:
        epocas.append([h["epoca"], h["accuracy"], h["val_accuracy"], h["loss"], h["val_loss"]])
    grafico = LineChart()
    grafico.title = "Tarefa 2: accuracy por época"
    grafico.add_data(Reference(epocas, min_col=2, max_col=3, min_row=1, max_row=epocas.max_row), titles_from_data=True)
    grafico.set_categories(Reference(epocas, min_col=1, min_row=2, max_row=epocas.max_row))
    epocas.add_chart(grafico, "G2")

    ensaios = livro.create_sheet("T3 Pesquisa")
    campos = ["metodo", "ensaio", "learning_rate", "dropout", "val_accuracy", "melhor_epoca", "objetivo", "segundos"]
    ensaios.append(campos + ["melhor até agora"])
    recorde = {}
    for r in pesquisa["ensaios"]:
        recorde[r["metodo"]] = max(recorde.get(r["metodo"], 0), r["val_accuracy"])
        ensaios.append([r[c] for c in campos] + [recorde[r["metodo"]]])
    n = pesquisa["orcamento_por_metodo"]
    for coluna, nome, celula in [(3, "Learning rate", "K2"), (4, "Dropout", "K20")]:
        disp = ScatterChart()
        disp.title = f"Accuracy de validação por {nome}"
        disp.x_axis.title, disp.y_axis.title = nome, "Accuracy de validação"
        if coluna == 3:
            disp.x_axis.scaling.logBase = 10
        for i, metodo in enumerate(("PSO", "Random Search")):
            inicio = 2 + i * n
            serie = Series(Reference(ensaios, min_col=5, min_row=inicio, max_row=inicio + n - 1),
                           Reference(ensaios, min_col=coluna, min_row=inicio, max_row=inicio + n - 1), title=metodo)
            serie.marker.symbol = ("circle", "triangle")[i]
            serie.graphicalProperties.line.noFill = True
            disp.series.append(serie)
        ensaios.add_chart(disp, celula)

    tamanho = livro.create_sheet("T4 Tamanho do treino")
    tamanho.append(["Treino (%)", "Imagens", "Accuracy validação", "Melhor época", "Épocas", "Tempo total (s)"])
    for r in estudo["experiencias"]:
        tamanho.append([r["percentagem"], r["imagens"], r["val_accuracy"], r["melhor_epoca"],
                        len(r["historico"]), r["total_s"]])
    for coluna, titulo, celula in [(3, "Accuracy de validação", "H2"), (6, "Tempo total de treino (s)", "H18")]:
        linha = LineChart()
        linha.title = titulo
        linha.x_axis.title = "Imagens de treino"
        linha.add_data(Reference(tamanho, min_col=coluna, min_row=1, max_row=5), titles_from_data=True)
        linha.set_categories(Reference(tamanho, min_col=2, min_row=2, max_row=5))
        tamanho.add_chart(linha, celula)

    final = livro.create_sheet("T5 Teste")
    final.append(["Métrica (média macro)", "Valor"])
    for nome, chave in [("Accuracy", "accuracy"), ("Precision", "precision_macro"), ("Recall", "recall_macro"),
                        ("Especificidade", "especificidade_macro"), ("F1-score", "f1_macro")]:
        final.append([nome, teste[chave]])
    final.append([])
    final.append(["Classe", "Imagens", "Precision", "Recall", "Especificidade", "F1-score"])
    for c in teste["por_classe"]:
        final.append([c["classe"], c["suporte"], c["precision"], c["recall"], c["especificidade"], c["f1"]])
    final.append([])
    nomes = [c["classe"] for c in teste["por_classe"]]
    final.append(["Real \\ Prevista", *nomes])
    for nome, linha in zip(nomes, teste["matriz"]):
        final.append([nome, *linha])
    imagem = ImagemExcel(str(R / "tarefa5" / "matriz_confusao.png"))
    imagem.width, imagem.height = 496, 416
    final.add_image(imagem, "I2")

    for aba in livro:
        for celula in aba[1]:
            aba.column_dimensions[celula.column_letter].width = 20
        for linha in aba.iter_rows():
            for celula in linha:
                if isinstance(celula.value, float) and 0 <= celula.value <= 1 and celula.number_format == "General":
                    celula.number_format = "0.00%" if "accuracy" in str(aba.cell(1, celula.column).value).lower() \
                        or aba.title in ("T5 Teste",) else "General"
    folha.column_dimensions["A"].width = 32
    folha.column_dimensions["B"].width = 30
    livro.save(R / "resultados_meta3.xlsx")


def principal():
    referencia = ler("tarefa2/resumo.json")
    with (R / "tarefa2" / "historico.csv").open(encoding="utf-8-sig") as ficheiro:
        historico = [{k: float(v) if k != "epoca" else int(v) for k, v in l.items()} for l in csv.DictReader(ficheiro)]
    pesquisa = ler("tarefa3/pesquisa.json")
    estudo = ler("tarefa4/estudo.json")
    teste = ler("tarefa5/teste.json")
    graficos(pesquisa, estudo, historico)
    excel(referencia, historico, pesquisa, estudo, teste)
    print("Excel: resultados/resultados_meta3.xlsx | Gráficos: resultados/graficos/")


if __name__ == "__main__":
    principal()
