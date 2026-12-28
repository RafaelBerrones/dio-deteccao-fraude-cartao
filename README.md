# Detecção de Fraude em Cartão de Crédito

Projeto prático de Machine Learning aplicado à detecção de fraudes em transações reais de cartão de crédito, com foco em **dados altamente desbalanceados** e **explicabilidade do modelo**.

## 1. O Problema e o Desbalanceamento

Na base utilizada (`creditcard.csv`), cerca de **99,83%** das transações são legítimas (`Class = 0`) e apenas **0,17%** são fraudes (`Class = 1`).

Por causa disso, a **acurácia engana**: um modelo ingênuo que classifica todas as transações como normais atinge mais de 99,8% de acurácia, mas não detecta nenhuma fraude. Por isso, a avaliação é direcionada para a classe de fraude (`1`):
- **Recall:** quantas fraudes reais o modelo conseguiu capturar (prioridade para reduzir prejuízo).
- **Precisão:** quantas das transações marcadas como fraude eram realmente fraude (controle de falsos alarmes).
- **F1-Score:** equilíbrio entre precisão e recall.
- **Curva Precision-Recall:** mais informativa que a curva ROC em cenários extremos de desbalanceamento.

## 2. Preparação dos Dados

- Leitura direta via URL oficial (`pd.read_csv`), sem versionar o CSV no repositório.
- Transformação logarítmica (`np.log1p`) na variável `Amount` para suavizar valores extremos.
- Divisão estratificada (`train_test_split(..., stratify=y)`) em 80% treino e 20% teste, preservando a proporção de fraudes.
- Padronização com `StandardScaler` ajustado apenas nos dados de treino (e encapsulado em `Pipeline` na etapa de ajuste).

## 3. Comparação entre Modelos

> Preencha os valores abaixo após executar o notebook no Google Colab (`Runtime -> Run all`).

| Modelo | Precisão (Fraude) | Recall (Fraude) | F1-Score (Fraude) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Regressão Logística (Baseline) | 0.8312 | 0.6531 | 0.7314 | 0.7386 |
| Random Forest (`class_weight='balanced'`) | 0.9605 | 0.7449 | 0.8391 | 0.8541 |
| XGBoost (`scale_pos_weight`) | 0.7387 | 0.8367 | 0.7847 | .8553 |

## 4. Limiar de Decisão e Explicabilidade (SHAP)

- **Limiar de decisão:** reduzido de `0.5` para `0.3` no melhor modelo encontrado pelo `GridSearchCV` (otimizado por `recall`), priorizando a captura de fraudes mesmo aceitando um leve aumento de falsos positivos.
- **SHAP:** utilizado para identificar quais componentes (`V1`–`V28` e `Amount_log`) mais contribuíram para empurrar a probabilidade de uma transação para fraude ou normal.

## 5. Diferenças em relação à aula da Expert

- Inclusão do `RandomForestClassifier` dentro do `Pipeline` com `GridSearchCV` focado em `recall`.
- Comparação direta entre os limiares `0.5` e `0.3` no mesmo bloco de avaliação.
- Tratamento compatível com versões recentes do `shap` para extração dos valores da classe positiva (`Class = 1`).

## Como Executar

1. Abra o arquivo [`deteccao_fraude_cartao.ipynb`](deteccao_fraude_cartao.ipynb) no **Google Colab**.
2. Execute todas as células (**Ambiente de execução -> Executar tudo**).
3. Salve o notebook com as saídas (tabelas e gráficos) e atualize a tabela de métricas acima.
