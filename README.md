# 🔩 SteelVision: inspeção de superfície de aço com IA

Sistema de visão computacional que classifica defeitos superficiais em chapas e bobinas de aço
(trinca, inclusão, arranhão, carepa, mancha de oxidação) e apoia a decisão de qualidade em usinas siderúrgicas.

![Demonstração do painel: tira de aço sob um laser que detecta defeitos](docs/demo.gif)

## Problema
Em usinas, a inspeção superficial manual é lenta, subjetiva e varia entre turnos. Defeitos que passam
adiante geram retrabalho, rebaixamento de produto e reclamações de clientes.

## O que o projeto entrega
- **CNN em PyTorch** treinada para 6 classes (incluindo "sem defeito").
- **Mapas CAM**: mostram *onde* o modelo enxergou o defeito (explicabilidade para o inspetor).
- **Regra de confiança**: previsões abaixo de 80% vão para revisão humana.
- **Painel Streamlit** com inspeção unitária, simulação de linha por turno com alertas e métricas do modelo.
- **Movimento com controle:** fundo fluido, inclinação leve dos cartões e brilho que segue o mouse. O botão "Movimento" (canto superior direito) liga ou reduz os efeitos; ele começa na preferência de acessibilidade do sistema.

## Como rodar
```bash
pip install -r requirements.txt
python train.py          # treina e salva artifacts/
streamlit run app.py     # abre o painel
```

## Estrutura
| Arquivo | Função |
|---|---|
| `synth.py` | Gerador de superfícies sintéticas (textura de laminação + defeitos) |
| `model.py` | CNN com Global Average Pooling e geração de CAM |
| `train.py` | Treino, avaliação, matriz de confusão |
| `app.py` | Painel de controle |

## Limitações (importante)
Os dados são **sintéticos**, então a acurácia reportada é otimista. Para uso real é preciso retreinar com
imagens da própria linha e validar sob variação de iluminação e material.

## Próximos passos
- Trocar `synth.py` pelo dataset público **NEU Surface Defect** (6 classes de aço laminado a quente) ou por imagens reais da linha.
- Transfer learning (ResNet/EfficientNet) e augmentation realista.
- Integração com câmera em linha e registro de ocorrências em banco de dados.
- Calibração de confiança e monitoramento de drift.
