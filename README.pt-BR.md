# Predição de Produtividade Agrícola e Classificação de Desempenho em Municípios Brasileiros

Este repositório contém o projeto final da disciplina CET0621 - Aprendizado de Máquina na Análise de Dados da UNICAMP.

O objetivo é aplicar aprendizado de máquina supervisionado para:

- estimar produtividade municipal em kg/ha por regressão;
- classificar municípios em faixas de desempenho produtivo;
- comparar o comportamento das culturas de soja e milho em nível nacional.

## Visão geral

O projeto usa um Data Lakehouse portátil baseado em DuckDB e Apache Parquet para consolidar dados públicos de:

1. Produção Agrícola Municipal (PAM/IBGE)
2. Zoneamento Agrícola de Risco Climático (ZARC/MAPA)
3. Acompanhamento de Safra (CONAB)
4. Meteorologia histórica via Open-Meteo

## Metodologia

O fluxo segue a lógica KDD:

1. integração das fontes
2. tratamento e engenharia de atributos
3. modelagem supervisionada
4. validação e comparação de resultados

Foi implementada integração geoespacial com distância de Haversine para associar municípios às estações meteorológicas mais próximas.

## Resultados

Os modelos foram avaliados com validação cruzada 5-fold e GridSearchCV (`outputs/results/`):

- **Regressão (produtividade em kg/ha):** **Random Forest Regressor** obteve o melhor desempenho geral (**R² = 0,805**, MAE = 610 kg/ha, RMSE = 893 kg/ha), seguido por **XGBoost Regressor** (**R² = 0,794**, MAE = 626 kg/ha) e **MLP Regressor** (R² = 0,710).
- **Classificação multiclasse:** **MLP Classifier** apresentou a melhor acurácia (**69,2%**, F1-macro = 0,688), seguido por **Bagging MLP** (68,0%), **k-NN** (66,7%) e **Naive Bayes** (51,7%).

## Como executar

```bash
docker compose build
docker compose up -d
docker compose logs -f
```

Pré-requisitos:

- Docker e Docker Compose
- banco `cultivares.duckdb` gerado conforme o script de construção do dataset

## Artefatos

- Relatório científico: `docs/artigo_cientifico_agroharvest_ml.pdf`
- Banner: `docs/agroharvest_ml_banner.png`

## Autoria

O projeto foi desenvolvido como trabalho acadêmico em grupo, com implementação integral do código, modelagem do banco DuckDB, integração geoespacial, conteinerização e experimentos preditivos por Ciro Fraga de Souza.
