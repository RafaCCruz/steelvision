"""Painel de inspeção de superfície de chapas de aço com IA."""
import json
import os
import sys
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from synth import CLASSES, NOMES, SIZE, gerar
from model import DefectNet

st.set_page_config(page_title="SteelVision | Inspeção de superfície", page_icon="🔩", layout="wide")


@st.cache_resource
def carregar():
    net = DefectNet()
    net.load_state_dict(torch.load(os.path.join(AQUI, "artifacts", "model.pt"), map_location="cpu"))
    net.eval()
    return net, json.load(open(os.path.join(AQUI, "artifacts", "metrics.json")))


net, metrics = carregar()


def prever(img):
    x = torch.tensor(img)[None, None]
    with torch.no_grad():
        p = torch.softmax(net(x), 1)[0].numpy()
    k = int(p.argmax())
    return k, p, net.cam(x, k)


def heat(img, cam):
    g = (img * 255).astype(np.uint8)
    h = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    base = np.stack([g] * 3, -1)
    return cv2.addWeighted(base, 0.55, h, 0.45, 0)


def grande(a):
    return cv2.resize(a, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)


st.title("🔩 SteelVision")
st.caption("Inspeção automática de defeitos superficiais em chapas e bobinas de aço, com visão computacional.")
t1, t2, t3 = st.tabs(["🔍 Inspeção", "🏭 Linha de produção (simulada)", "📊 Desempenho do modelo"])

with t1:
    c0, c1, c2 = st.columns([1, 1, 1.2])
    with c0:
        modo = st.radio("Origem da imagem", ["Gerar amostra", "Enviar imagem"])
        img = None
        if modo == "Gerar amostra":
            cls = st.selectbox("Tipo de defeito a simular", CLASSES, format_func=NOMES.get)
            seed = st.number_input("Semente", 0, 9999, 7)
            img = gerar(cls, np.random.default_rng(int(seed)))
        else:
            f = st.file_uploader("Imagem da superfície", type=["png", "jpg", "jpeg", "bmp"])
            if f:
                a = np.array(Image.open(f).convert("L").resize((SIZE, SIZE)), np.float32) / 255
                img = a
    if img is not None:
        k, p, cam = prever(img)
        with c1:
            st.image(grande(img), caption="Superfície inspecionada", clamp=True)
        with c2:
            st.image(grande(heat(img, cam)), caption="Onde o modelo olhou (mapa CAM)")
        ok = CLASSES[k] == "sem_defeito"
        (st.success if ok else st.error)(
            f"{'APROVADA' if ok else 'REPROVADA / ENCAMINHAR PARA REVISÃO'}: {NOMES[CLASSES[k]]} "
            f"({p[k]*100:.1f}% de confiança)")
        if p[k] < 0.8:
            st.warning("Confiança baixa: recomenda-se inspeção humana.")
        st.bar_chart(pd.DataFrame({"Probabilidade": p}, index=[NOMES[c] for c in CLASSES]))

with t2:
    st.write("Simula um lote de chapas inspecionadas em três turnos, com o modelo classificando cada peça.")
    a, b, c = st.columns(3)
    n = a.slider("Chapas por turno", 50, 400, 150)
    taxa = b.slider("Taxa real de defeitos (%)", 1, 30, 10) / 100
    lim = c.slider("Alerta se defeitos no turno > (%)", 1, 30, 12) / 100
    if st.button("▶ Rodar simulação", type="primary"):
        rng = np.random.default_rng(42)
        linhas = []
        barra = st.progress(0.0)
        pesos = np.array([1 - taxa] + [taxa / 5] * 5)
        for ti, turno in enumerate(["Manhã", "Tarde", "Noite"]):
            tx = taxa * [0.8, 1.0, 1.6][ti]  # a noite tem mais defeitos (cenário didático)
            w = np.array([1 - tx] + [tx / 5] * 5)
            for i in range(n):
                real = int(rng.choice(6, p=w))
                k, p, _ = prever(gerar(CLASSES[real], rng))
                linhas.append({"turno": turno, "real": CLASSES[real], "previsto": CLASSES[k]})
            barra.progress((ti + 1) / 3)
        df = pd.DataFrame(linhas)
        df["defeito"] = df.previsto != "sem_defeito"
        resumo = df.groupby("turno", sort=False).defeito.mean().mul(100).round(1)
        cols = st.columns(3)
        for col, (t, v) in zip(cols, resumo.items()):
            col.metric(f"Turno {t}", f"{v}% com defeito", delta="ALERTA" if v / 100 > lim else "normal",
                       delta_color="inverse" if v / 100 > lim else "off")
        st.subheader("Defeitos por tipo e turno")
        d = df[df.defeito].groupby(["turno", "previsto"]).size().unstack(fill_value=0)
        st.bar_chart(d.reindex(["Manhã", "Tarde", "Noite"]))
        perdidas = int(df.defeito.sum())
        st.info(f"{perdidas} de {len(df)} chapas sinalizadas. Cada defeito detectado cedo evita que a peça "
                f"avance para etapas de maior custo agregado.")

with t3:
    st.metric("Acurácia no conjunto de teste", f"{metrics['acc_teste']*100:.1f}%")
    cm = pd.DataFrame(metrics["matriz_confusao"], index=[f"real: {NOMES[c]}" for c in CLASSES],
                      columns=[NOMES[c] for c in CLASSES])
    st.write("Matriz de confusão (linhas = real, colunas = previsto)")
    st.dataframe(cm, width="stretch")
    st.dataframe(pd.DataFrame({"Recall": metrics["recall"], "Precisão": metrics["precisao"]},
                              index=[NOMES[c] for c in CLASSES]).style.format("{:.1%}"))
    st.warning("**Transparência:** os dados desta demo são sintéticos, então a acurácia é um teto otimista. "
               "Com imagens reais de linha (iluminação, ruído, variações de material) é necessário retreinar "
               "e validar. O README mostra como usar o dataset público NEU.")
