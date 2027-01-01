"""Tarefa 1: verificar as fotografias e criar quatro listas equilibradas de treino."""
import csv
import hashlib
import io
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

PASTA = Path(__file__).resolve().parent
DATASET = PASTA.parent / "dataset"
SAIDA = PASTA / "resultados" / "tarefa1"
MANIFESTO = PASTA / "selecao_imagens.csv"
CLASSES = {"0008": "Gerânio", "0172": "Alfazema", "0200": "Papoila",
           "0225": "Trevo-branco", "0237": "Morangueiro"}
PARTICOES = {"train": 1760, "val": 220, "test": 220}
PERCENTAGENS = (25, 50, 75, 100)


def ler_csv(caminho):
    with caminho.open(encoding="utf-8-sig", newline="") as ficheiro:
        return list(csv.DictReader(ficheiro))


def guardar_csv(caminho, linhas):
    with caminho.open("w", encoding="utf-8-sig", newline="") as ficheiro:
        escritor = csv.DictWriter(ficheiro, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def verificar_fotografias(linhas, dataset):
    grupos = defaultdict(list)
    imagens = set()
    observacoes = {}
    conteudos = {}
    repeticoes = []
    pequenas = 0
    for linha in linhas:
        classe = f"{int(linha['species_id']):04d}"
        split = linha["split"]
        codigo = linha["PN_hash"]
        caminho = f"{split}/{classe}/{codigo}.jpg"
        if classe not in CLASSES or split not in PARTICOES:
            raise ValueError(f"Classe ou partição desconhecida: {caminho}")

        # Uma observação pode ter várias fotos, mas só pode pertencer a uma partição.
        obs = linha["PN_observation_id"]
        if codigo in imagens or not obs or (obs in observacoes and observacoes[obs] != split):
            raise ValueError(f"Imagem repetida ou observação inválida: {caminho}")
        imagens.add(codigo)
        observacoes[obs] = split

        dados = (dataset / caminho).read_bytes()
        with Image.open(io.BytesIO(dados)) as imagem:
            imagem.convert("RGB").load()
            if min(imagem.size) < 128:
                pequenas += 1

        # O hash dos bytes deteta fotos iguais mesmo com nomes diferentes.
        assinatura = hashlib.sha256(dados).digest()
        if assinatura in conteudos:
            anterior = conteudos[assinatura]
            if Path(anterior).parent != Path(caminho).parent:
                raise ValueError(f"Cópia entre classes ou partições: {anterior} e {caminho}")
            repeticoes.append(f"{anterior} e {caminho}")
        else:
            conteudos[assinatura] = caminho

        linha = dict(linha, caminho_relativo=caminho)
        grupos[split, classe].append(linha)

    for split, quantidade in PARTICOES.items():
        for classe in CLASSES:
            if len(grupos[split, classe]) != quantidade:
                raise ValueError(f"Contagem inesperada: {split}/{classe}")
    resumo = [f"Imagens abertas: {len(linhas)}", f"Conteúdos distintos: {len(conteudos)}",
              "Cópias exatas entre partições: 0", "Observações entre partições: 0",
              f"Imagens com lado menor inferior a 128 píxeis: {pequenas}",
              f"Repetições dentro da mesma classe e partição: {len(repeticoes)}", *repeticoes]
    return grupos, resumo


def preparar(dataset=DATASET):
    grupos, resumo = verificar_fotografias(ler_csv(MANIFESTO), dataset)
    SAIDA.mkdir(parents=True, exist_ok=True)
    # Baralhar uma vez por classe, tal como na Meta 2. Cada lista inclui a anterior.
    for indice, classe in enumerate(CLASSES):
        grupo = grupos["train", classe]
        grupo.sort(key=lambda linha: linha["caminho_relativo"])
        random.Random(42 + indice).shuffle(grupo)
    listas = {}
    for percentagem in PERCENTAGENS:
        quantidade = 1760 * percentagem // 100
        treino = []
        for classe in CLASSES:
            treino.extend(grupos["train", classe][:quantidade])
        listas[f"treino_{percentagem}"] = treino
    for nome, split in [("validacao", "val"), ("teste", "test")]:
        listas[nome] = [linha for classe in CLASSES for linha in grupos[split, classe]]
    contagens = []
    for nome, linhas in listas.items():
        guardar_csv(SAIDA / f"{nome}.csv", linhas)
        por_classe = Counter(f"{int(l['species_id']):04d}" for l in linhas)
        contagens.append({"lista": nome, **por_classe, "total": len(linhas)})
    guardar_csv(SAIDA / "contagens.csv", contagens)
    (SAIDA / "verificacao.txt").write_text("\n".join(resumo), encoding="utf-8")
    print("\n".join(resumo))


def testar():
    original = {l["PN_hash"]: l for l in ler_csv(MANIFESTO)}
    anterior = set()
    esperados = [(f"treino_{p}", "train", 1760*p//100) for p in PERCENTAGENS]
    esperados.extend([("validacao", "val", 220), ("teste", "test", 220)])
    for nome, split, n in esperados:
        linhas = ler_csv(SAIDA / f"{nome}.csv")
        ids = {l["PN_hash"] for l in linhas}
        contagens = Counter(f"{int(l['species_id']):04d}" for l in linhas)
        if len(ids) != len(linhas) or contagens != {c: n for c in CLASSES}:
            raise ValueError(f"Contagens incorretas: {nome}")
        for linha in linhas:
            ref = original[linha["PN_hash"]]
            if ref["split"] != split or any(linha[k] != ref[k] for k in ref):
                raise ValueError(f"Linha diferente do manifesto: {nome}")
            if linha["caminho_relativo"] != ref["image_path"].removeprefix("images/"):
                raise ValueError(f"Caminho incorreto: {nome}")
        if split == "train":
            if not anterior < ids:
                raise ValueError(f"Subconjuntos incompatíveis: {nome}")
            anterior = ids
        print(f"{nome}: {len(ids)} imagens, {n} por espécie")
    print("TAREFA 1 OK")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testar", action="store_true", help="Conferir apenas as listas guardadas")
    if not parser.parse_args().testar:
        preparar()
    testar()
