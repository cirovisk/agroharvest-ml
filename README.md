# AgroHarvest ML

Predição de produtividade agrícola e classificação de desempenho para municípios brasileiros.  
Selecione o idioma:

- [Português](./README.pt-BR.md)
- [English](./README.en.md)

## Destaques

- Modelagem supervisionada para regressão e classificação multiclasse
- Integração de dados públicos de agricultura, clima e safra
- Pipeline reproduzível com Docker e DuckDB
- Relatório científico completo em `docs/artigo_cientifico_agroharvest_ml.pdf`

## Stack

Python, DuckDB, Apache Parquet, scikit-learn, PySpark, Docker, Docker Compose e GitHub Actions.

## Estrutura

- `src/`: ETL, análise exploratória, pré-processamento, treino e avaliação
- `docs/`: artigo científico, banner e materiais de apoio
- `outputs/`: resultados de experimentos e artefatos gerados
