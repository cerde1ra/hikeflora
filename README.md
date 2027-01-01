# HikeFlora

Classificação de fotografias de plantas em cinco espécies (gerânio, alfazema, papoila, trevo-branco e morangueiro), com redes neuronais. Projeto de Inteligência Computacional (Engenharia Informática, ISEC, 2026/27), em três metas.

**Aplicação online:** https://hikeflora.streamlit.app/

| Meta | O que foi feito | Accuracy no teste |
|---|---|---|
| [`meta1/`](meta1/) | CNN treinada de raiz (comparada com uma MLP) | 74,00 % |
| [`meta2/`](meta2/) | CNN com taxa de aprendizagem e dropout otimizados com PSO e GWO | 78,45 % |
| [`meta3/`](meta3/) | Transfer learning com MobileNetV2 e aplicação web (`meta3/app/`) | **90,82 %** |

Cada pasta tem o relatório em PDF e o código (`codigo/`).

## Correr a aplicação

```bash
cd meta3/app
pip install -r requirements.txt
streamlit run app.py
```

## Dados

As fotografias não estão no repositório. Vêm do [Pl@ntNet-300K](https://zenodo.org/records/10419064) (DOI 10.5281/zenodo.10419064), com os direitos de cada foto indicados nos metadados oficiais. O ficheiro `selecao_imagens.csv` lista as fotografias usadas e o `extrair_imagens.py` (Meta 1) cria as pastas do dataset.

## Autoria

Projeto de grupo de Rodrigo Cerdeira (2023141202) e Giancarlo Peixoto (2021135803). Docente: Carlos Pereira.

Na Meta III, as Tarefas 1 a 4 são do Giancarlo; a Tarefa 5, a aplicação web e o detetor de plantas desconhecidas são do Rodrigo. Foi usada IA (ChatGPT e Claude) como apoio.
