"""HikeFlora: aplicação web que identifica cinco espécies de plantas a partir de uma fotografia."""
import html
import json
from pathlib import Path

import numpy as np
import streamlit as st

from PIL import Image, ImageOps

PASTA = Path(__file__).resolve().parent
MODELO = PASTA / "hikeflora_modelo.keras"
CONFIG = json.loads((PASTA / "classes.json").read_text(encoding="utf-8"))
CLASSES = CONFIG["classes"]
NOMES = [c["nome"] for c in CLASSES]
TAMANHO = CONFIG["tamanho_entrada"]
LIMIAR = CONFIG["limiar_confianca"]
COMESTIVEL = {
    "sim": ("Comestível", "sim"),
    "parte": ("Só algumas partes, com cuidado", "parte"),
    "nao": ("Não comestível", "nao"),
}

st.set_page_config(page_title="HikeFlora", page_icon="🌿", layout="centered")

ESTILO = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600&display=swap');

:root {
  --papel: #F9F8F6;
  --tinta: #18181B;
  --tinta-suave: #52525B;
  --linha: #E4E2DD;
  --floresta: #2F4A3A;
  --floresta-claro: #E7EDE8;
  --ambar: #9A6A14;
  --ambar-claro: #F6EEDC;
  --terracota: #A3412B;
  --terracota-claro: #F5E4DF;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: var(--papel);
  color: var(--tinta);
}
/* Texto em DM Sans, sem tocar na fonte dos ícones do Streamlit. */
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,
.stApp td, .stApp th, .stApp h1, .stApp h2, .stApp h3, .stApp button p,
.stApp [data-testid="stMarkdownContainer"] {
  font-family: 'DM Sans', 'Helvetica Neue', Arial, sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 3.5rem; max-width: 760px; }

/* Cabeçalho editorial */
.stApp .hf-sobretitulo {
  font-size: 0.78rem; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--floresta); font-weight: 600; margin-bottom: 0.4rem;
}
.stApp .hf-titulo {
  font-family: 'Instrument Serif', 'Iowan Old Style', Georgia, 'Times New Roman', serif; font-weight: 400;
  font-size: 4.2rem; line-height: 0.95; letter-spacing: -0.01em; margin: 0 0 1.1rem 0;
}
.stApp .hf-lead { font-size: 1.12rem; line-height: 1.6; color: var(--tinta-suave); max-width: 34rem; margin-bottom: 0.6rem; }
.stApp .hf-especies { font-size: 0.92rem; color: var(--tinta-suave); margin-bottom: 2.6rem; }
.hf-especies em { font-style: normal; color: var(--tinta); }

/* Controlos */
[data-testid="stFileUploaderDropzone"] {
  background: #FFFFFF; border: 1px dashed #C9C6BF; border-radius: 4px;
}
[data-testid="stFileUploaderDropzone"] button,
.stButton > button {
  border-radius: 4px; border: 1px solid var(--tinta); background: transparent; color: var(--tinta);
}
.stButton > button:hover { background: var(--tinta); color: var(--papel); }
[data-testid="stCameraInput"] > div { border-radius: 4px; }
.stRadio [role="radiogroup"] label p { font-size: 0.95rem; }

/* Resultado */
.hf-regua { border: none; border-top: 1px solid var(--linha); margin: 3rem 0 2rem 0; }
.hf-nome-ficheiro { font-size: 0.8rem; color: var(--tinta-suave); margin-top: 0.35rem; word-break: break-all; }
.stApp .hf-rotulo {
  font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase;
  color: var(--tinta-suave); font-weight: 600; margin: 0 0 0.35rem 0;
}
.stApp .hf-especie {
  font-family: 'Instrument Serif', 'Iowan Old Style', Georgia, 'Times New Roman', serif; font-weight: 400; font-size: 2.6rem; line-height: 1.02; margin: 0;
}
.stApp .hf-especie.duvida { font-size: 2rem; }
.stApp .hf-cientifico { font-family: 'Instrument Serif', 'Iowan Old Style', Georgia, 'Times New Roman', serif; font-style: italic; font-size: 1.2rem; color: var(--tinta-suave); margin: 0.2rem 0 1.4rem 0; }
.stApp .hf-confianca { font-size: 0.95rem; margin-bottom: 1.3rem; }
.hf-confianca strong { font-size: 1.5rem; font-weight: 500; font-variant-numeric: tabular-nums; margin-right: 0.35rem; }
.hf-prob { display: grid; grid-template-columns: 1fr auto; column-gap: 0.75rem; align-items: baseline; margin-bottom: 0.55rem; }
.hf-prob span { font-size: 0.88rem; }
.hf-prob .valor { font-variant-numeric: tabular-nums; color: var(--tinta-suave); }
.hf-barra { grid-column: 1 / -1; height: 3px; background: var(--linha); margin-top: 0.25rem; }
.hf-barra > i { display: block; height: 3px; background: var(--tinta-suave); }
.hf-prob.melhor .hf-barra > i { background: var(--floresta); }
.hf-prob.melhor span { color: var(--tinta); font-weight: 600; }
.stApp .hf-nota { font-size: 0.9rem; color: var(--tinta-suave); line-height: 1.55; }

/* Ficha: coluna única, sem caixas */
.hf-ficha { margin-top: 2.2rem; }
.stApp .hf-ficha h3 {
  font-family: 'Instrument Serif', 'Iowan Old Style', Georgia, 'Times New Roman', serif; font-weight: 400; font-size: 1.9rem; margin: 0 0 0.3rem 0;
}
.stApp .hf-ficha .familia { font-size: 0.85rem; color: var(--tinta-suave); margin-bottom: 1.2rem; }
.stApp .hf-ficha .descricao { font-size: 1.08rem; line-height: 1.65; margin-bottom: 1.6rem; max-width: 36rem; }
.hf-campos { display: grid; grid-template-columns: 9.5rem 1fr; border-top: 1px solid var(--linha); }
.hf-campos dt, .hf-campos dd { padding: 0.9rem 0; border-bottom: 1px solid var(--linha); margin: 0; }
.hf-campos dt { font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; color: var(--tinta-suave); font-weight: 600; padding-top: 1.05rem; }
.hf-campos dd { font-size: 0.98rem; line-height: 1.6; }
.hf-estado { display: inline-block; font-weight: 600; padding: 0.1rem 0.5rem; border-left: 3px solid; margin-bottom: 0.3rem; }
.hf-estado.sim { color: var(--floresta); background: var(--floresta-claro); }
.hf-estado.parte { color: var(--ambar); background: var(--ambar-claro); }
.hf-estado.nao { color: var(--terracota); background: var(--terracota-claro); }
.stApp .hf-aviso { font-size: 0.85rem; color: var(--tinta-suave); margin-top: 0.4rem; line-height: 1.5; }

@media (max-width: 640px) {
  .stApp .hf-titulo { font-size: 3rem; }
  .hf-campos { grid-template-columns: 1fr; }
  .hf-campos dt { border-bottom: none; padding-bottom: 0; }
}
</style>
"""
st.markdown(ESTILO, unsafe_allow_html=True)


@st.cache_resource(show_spinner="A carregar o modelo...")
def carregar_modelo():
    from tensorflow import keras
    return keras.models.load_model(MODELO, compile=False)


@st.cache_resource
def carregar_referencia():
    """Fotografias de referência do detetor de plantas desconhecidas."""
    dados = np.load(PASTA / "referencia_detetor.npz")
    return (dados["referencia"].astype(np.float32), dados["rotulos"].astype(int),
            float(dados["limiar"]), int(dados["k"]))


def pct(valor):
    return f"{valor:.1%}".replace(".", ",")


def preparar(dados):
    """Mesmo pré-processamento do treino: RGB e 128 x 128."""
    import tensorflow as tf
    imagem = tf.io.decode_image(dados, channels=3, expand_animations=False)
    imagem = tf.image.resize(imagem, (TAMANHO, TAMANHO), method="bilinear")
    return tf.expand_dims(imagem, 0)


def sem_detalhe(imagem):
    # Rejeitar imagens uniformes ou cujos canais estão todos quase a preto.
    limites = imagem.getextrema()
    return all(minimo == maximo for minimo, maximo in limites) or max(maximo for _, maximo in limites) <= 8


def classificar(dados):
    """Devolve as probabilidades e se a fotografia se parece com alguma espécie conhecida."""
    modelo = carregar_modelo()
    vetor = modelo.get_layer("extrator_congelado")(preparar(dados), training=False).numpy()
    probs = modelo.get_layer("classificador")(vetor, training=False).numpy()[0]
    referencia, rotulos, limiar, k = carregar_referencia()
    vetor = vetor[0] / np.linalg.norm(vetor[0])
    semelhancas = referencia[rotulos == int(probs.argmax())] @ vetor
    conhecida = float(np.sort(semelhancas)[-k:].mean()) >= limiar
    return probs, conhecida


def probabilidades_html(probs, ordem):
    linhas = []
    for posicao, i in enumerate(ordem):
        classe = "hf-prob melhor" if posicao == 0 else "hf-prob"
        linhas.append(
            f'<div class="{classe}"><span>{NOMES[i]}</span><span class="valor">{pct(probs[i])}</span>'
            f'<div class="hf-barra"><i style="width:{probs[i] * 100:.1f}%"></i></div></div>')
    return "".join(linhas)


def mostrar_ficha(especie):
    """Ficha da planta: o que é, onde se encontra, quando floresce e se é comestível."""
    rotulo, tipo = COMESTIVEL[especie["comestivel"]]
    st.markdown(f"""
<div class="hf-ficha">
  <h3>Ficha de campo</h3>
  <div class="familia"><em>{especie['cientifico']}</em> · família {especie['familia']}</div>
  <p class="descricao">{especie['descricao']}</p>
  <dl class="hf-campos">
    <dt>Onde se encontra</dt><dd>{especie['onde']}</dd>
    <dt>Floração</dt><dd>{especie['floracao']}</dd>
    <dt>Comestível?</dt>
    <dd><span class="hf-estado {tipo}">{rotulo}</span><br>{especie['comestivel_texto']}
      <div class="hf-aviso">Nunca comas uma planta selvagem só com base nesta aplicação: a identificação pode
      estar errada (acerta em cerca de 9 em cada 10 fotografias de teste) e a app só conhece cinco espécies.
      Em caso de dúvida, não comas.</div></dd>
    <dt>Cuidados</dt><dd>{especie['cuidados']}</dd>
    <dt>Curiosidade</dt><dd>{especie['curiosidade']}</dd>
  </dl>
</div>""", unsafe_allow_html=True)


st.markdown(f"""
<div class="hf-sobretitulo">Guia de campo · cinco espécies</div>
<h1 class="hf-titulo">HikeFlora</h1>
<p class="hf-lead">Viste uma planta no caminho e ficaste curioso? Tira-lhe uma fotografia e fica a saber o que é,
onde costuma crescer, quando floresce e se tem alguma parte comestível.</p>
<p class="hf-especies">Por agora conheço {", ".join(f"<em>{n.lower()}</em>" for n in NOMES[:-1])}
e <em>{NOMES[-1].lower()}</em>.</p>
""", unsafe_allow_html=True)

if "historico" not in st.session_state:
    st.session_state.historico = {}

origem = st.radio("Como queres mostrar a planta?", ["Carregar fotografia", "Usar a câmara"], horizontal=True)
if origem == "Carregar fotografia":
    ficheiros = st.file_uploader("Escolhe uma ou mais fotografias (JPG ou PNG)", type=["jpg", "jpeg", "png"],
                                 accept_multiple_files=True)
else:
    foto = st.camera_input("Aponta para a flor ou para as folhas e tira a fotografia")
    ficheiros = [foto] if foto else []

for ficheiro in ficheiros:
    dados = ficheiro.getvalue()
    nome_ficheiro = getattr(ficheiro, "name", "Fotografia da câmara")
    try:
        imagem = ImageOps.exif_transpose(Image.open(ficheiro)).convert("RGB")
        if sem_detalhe(imagem):
            st.image(imagem, use_container_width=True)
            st.warning("Imagem uniforme ou demasiado escura. Tira outra fotografia da planta com mais luz.")
            continue
        probs, conhecida = classificar(dados)
    except Exception:
        st.error(f"Não consegui abrir {html.escape(nome_ficheiro)}. Experimenta outra fotografia.")
        continue
    ordem = np.argsort(probs)[::-1]
    melhor = int(ordem[0])
    reconhecida = conhecida and probs[melhor] >= LIMIAR

    st.markdown('<hr class="hf-regua">', unsafe_allow_html=True)
    if not conhecida:
        # Planta desconhecida: não se mostra espécie, probabilidades nem ficha.
        coluna_imagem, coluna_resultado = st.columns([6, 5], gap="large")
        with coluna_imagem:
            st.image(imagem, use_container_width=True)
            st.markdown(f'<div class="hf-nome-ficheiro">{html.escape(nome_ficheiro)}</div>', unsafe_allow_html=True)
        with coluna_resultado:
            st.markdown('<p class="hf-rotulo">Resultado</p><p class="hf-especie duvida">Não conheço esta planta</p>'
                        '<p class="hf-nota">Não se parece com nenhuma das cinco espécies que conheço. Pode ser outra '
                        'planta, ou a fotografia pode não mostrar bem a flor ou as folhas.</p>', unsafe_allow_html=True)
        identificador = getattr(ficheiro, "file_id", None) or nome_ficheiro
        st.session_state.historico[identificador] = (nome_ficheiro, "Desconhecida", None)
        continue

    coluna_imagem, coluna_resultado = st.columns([6, 5], gap="large")
    with coluna_imagem:
        st.image(imagem, use_container_width=True)
        st.markdown(f'<div class="hf-nome-ficheiro">{html.escape(nome_ficheiro)}</div>', unsafe_allow_html=True)
    with coluna_resultado:
        if reconhecida:
            st.subheader(NOMES[melhor])
            st.caption(CLASSES[melhor]["cientifico"])
        else:
            st.subheader("Identificação inconclusiva")
        st.caption("Pontuações relativas às cinco espécies. O modelo pressupõe que a fotografia mostra uma delas.")
        st.markdown(probabilidades_html(probs, ordem), unsafe_allow_html=True)

    if reconhecida:
        mostrar_ficha(CLASSES[melhor])
    else:
        st.markdown('<p class="hf-nota">Pode não ser nenhuma das cinco espécies que conheço, ou a planta não se vê '
                    'bem. Experimenta outra fotografia, mais perto da flor ou das folhas e com boa luz.</p>',
                    unsafe_allow_html=True)

    identificador = getattr(ficheiro, "file_id", None) or nome_ficheiro
    st.session_state.historico[identificador] = (
        nome_ficheiro, NOMES[melhor] if reconhecida else "Não reconhecida", float(probs[melhor]))

if st.session_state.historico:
    linhas = list(st.session_state.historico.values())
    st.markdown('<hr class="hf-regua">', unsafe_allow_html=True)
    with st.expander(f"Fotografias desta sessão ({len(linhas)})"):
        st.table({"Fotografia": [h[0] for h in linhas],
                  "Resultado": [h[1] for h in linhas],
                  "Confiança": ["—" if h[2] is None else pct(h[2]) for h in linhas]})
        if st.button("Limpar histórico"):
            st.session_state.historico = {}
            st.rerun()

with st.sidebar:
    st.header("Sobre o modelo")
    st.write(f"Base: **{CONFIG['base']}** (ImageNet, congelada) com uma camada densa de "
             f"{CONFIG['unidades_densas']} neurónios treinada para as cinco espécies.")
    st.write(f"Accuracy no conjunto de teste: **{CONFIG['accuracy_teste']}**.")
    st.write(f"Abaixo de {pct(LIMIAR)} de confiança, a planta é dada como não reconhecida e a ficha não é mostrada.")
    st.caption("Projeto de Inteligência Computacional, ISEC 2026/27.")
