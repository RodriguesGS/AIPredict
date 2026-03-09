# AIPredict - Classificação de Status de Backup 🤖

Este projeto aplica aprendizado de máquina para classificar o status de backup de empresas com base em características operacionais e no histórico recente de backups.

O modelo prevê se uma empresa está em um dos seguintes estados:

- `regular`
- `alert`
- `critical`

Os dados são carregados a partir de uma planilha do Google Sheets em formato CSV, tratados com pipelines do Scikit-learn e classificados com o algoritmo `KNeighborsClassifier`.

---

## Objetivo do projeto

O objetivo principal deste projeto é estudar e aplicar classificação supervisionada com Scikit-learn em um cenário tabular próximo de um contexto real de monitoramento.

Este projeto aborda:

- carregamento de dados a partir de fonte externa
- limpeza e preparação de variáveis
- tratamento de colunas numéricas e categóricas
- construção de pipeline de pré-processamento
- treinamento de modelo de classificação
- avaliação do desempenho com métricas clássicas

Além do caráter de estudo, a base também pode servir como ponto de partida para sistemas de monitoramento preventivo e análise de risco operacional em backups.

---

## Visão geral do dataset

O dataset contém informações sobre o comportamento de backup das empresas, incluindo:

- perfil da empresa
- setor de atuação
- plataforma de backup
- criticidade dos dados
- volume de arquivos
- frequência recente de backups
- média histórica de intervalo entre backups
- indicadores recentes de sucesso

### Variável alvo

A coluna prevista pelo modelo é:

- `backup_status`

Classes possíveis:

- `regular`
- `alert`
- `critical`

### Variáveis utilizadas

#### Variáveis categóricas

- `company_status`
- `sector`
- `company_size`
- `backup_platform`
- `data_criticality`

#### Variáveis numéricas

- `total_files`
- `backups_last_30d`
- `backups_last_90d`
- `avg_gap_days_2y`
- `avg_gap_days_recent`
- `success_rate_30d`

---

## Tecnologias utilizadas

- Python
- Pandas
- Scikit-learn

Principais componentes do Scikit-learn usados no projeto:

- `train_test_split`
- `LabelEncoder`
- `OneHotEncoder`
- `StandardScaler`
- `SimpleImputer`
- `ColumnTransformer`
- `Pipeline`
- `KNeighborsClassifier`

---

## Estrutura do projeto

```bash
.
├── main.py                
├── pyproject.toml     
├── README.md          
└── src/
    ├── config.py        
    ├── data.py           
    ├── pipeline.py      
    └── evaluation.py   
```

---

## Fluxo do projeto

O pipeline do projeto segue as etapas abaixo:

1. Carregar o dataset a partir do Google Sheets
2. Converter colunas de data para o tipo `datetime`
3. Limpar e normalizar a variável alvo
4. Selecionar as features numéricas e categóricas
5. Dividir os dados em treino e teste
6. Aplicar pré-processamento:
   - preenchimento de valores ausentes
   - padronização de variáveis numéricas
   - one-hot encoding das variáveis categóricas
7. Treinar o classificador KNN
8. Gerar previsões
9. Avaliar o modelo

---

## Modelo utilizado

O classificador atual do projeto é:

```python
KNeighborsClassifier(n_neighbors=5, weights="distance")
```

## Métricas de avaliação

O modelo é avaliado com:

- Accuracy
- Confusion Matrix
- Classification Report

O relatório de classificação apresenta:

- **Precision**: das previsões feitas para uma classe, quantas estavam corretas
- **Recall**: dos exemplos reais de uma classe, quantos foram encontrados pelo modelo
- **F1-score**: equilíbrio entre precision e recall
- **Support**: quantidade de exemplos reais de cada classe

---

## Resultado atual

Resultado obtido na versão atual do projeto:

- **Accuracy:** aproximadamente `0.80`

### Interpretação

- O modelo teve melhor desempenho na classe `regular`
- O desempenho na classe `critical` foi satisfatório
- A classe `alert` foi a mais difícil de classificar, o que é esperado por ser uma classe intermediária

Esse comportamento é comum em problemas multiclasse em que uma das categorias representa uma zona de transição entre estados mais extremos.

---

## Como executar

### 1. Instale as dependências

```bash
pip install pandas scikit-learn
```

Se estiver usando `uv`:

```bash
uv sync
```

### 2. Execute o projeto

```bash
python main.py
```

Ou com `uv`:

```bash
uv run main.py
```

---

## Saída esperada no terminal

O script exibe no terminal:

- dimensões do dataset
- amostra inicial dos dados
- distribuição das classes
- tamanho dos conjuntos de treino e teste
- distribuição das classes em treino e teste
- matriz de confusão
- relatório de classificação
- amostra de previsões realizadas

Isso facilita o acompanhamento de todo o fluxo do modelo, desde a leitura dos dados até a avaliação final.
