# Detecção de Fraudes em Cartões de Crédito com Python

## 1. Sobre o projeto

Este projeto tem como objetivo desenvolver modelos de Machine Learning para identificar transações fraudulentas em cartões de crédito.

O principal desafio do problema é o **desbalanceamento das classes**: a grande maioria das transações é legítima, enquanto uma pequena parcela representa fraudes.

Nesse cenário, a acurácia, isoladamente, não é uma boa métrica de avaliação. Um modelo poderia classificar praticamente todas as transações como legítimas e ainda apresentar uma acurácia muito alta, mas falhar justamente na identificação das fraudes.

Por isso, a avaliação priorizou as métricas da classe positiva (fraude):

- **Precision:** entre as transações identificadas como fraude, quantas realmente eram fraudes.
- **Recall:** entre todas as fraudes existentes, quantas foram identificadas pelo modelo.
- **F1-score:** equilíbrio entre Precision e Recall.

## 2. Base de dados

Foi utilizado o dataset **Credit Card Fraud Detection**, disponibilizado no Kaggle e hospedado no Google Cloud.

A base contém:
- 284.807 transações;
- 31 colunas;
- 284.315 transações legítimas;
- 492 transações fraudulentas.

A variável `Class` representa o resultado da transação:
- `0`: transação legítima;
- `1`: transação fraudulenta.

As variáveis `V1` a `V28` são resultado de uma transformação PCA aplicada aos dados originais.

## 3. Preparação dos dados

As seguintes etapas foram realizadas:

1. Análise exploratória para verificar dimensões, tipos de dados, valores ausentes e distribuição das classes.
2. Aplicação da transformação logarítmica na variável `Amount`, utilizando `np.log1p`, para reduzir a assimetria dos valores.
3. Separação das variáveis preditoras (`X`) e da variável-alvo (`y`).
4. Divisão dos dados em treino e teste, utilizando 70% para treinamento e 30% para teste.
5. Utilização de `stratify=y` na divisão, preservando a proporção de fraudes e transações legítimas nos dois conjuntos.

O conjunto de teste foi mantido com a distribuição original das classes, permitindo avaliar os modelos em um cenário próximo ao problema real.

## 4. Modelos desenvolvidos

Foram utilizados dois algoritmos:

- **Regressão Logística:** utilizada como modelo inicial para comparação.
- **XGBoost:** modelo baseado em árvores de decisão, com o parâmetro `scale_pos_weight=10` para atribuir maior peso à classe minoritária durante o treinamento.

### Resultados da classe fraude

| Modelo | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Regressão Logística | 0,87 | 0,66 | 0,75 |
| XGBoost (threshold 0,5) | 0,94 | 0,78 | 0,85 |
| XGBoost (threshold 0,3) | 0,91 | 0,79 | 0,84 |
| XGBoost com undersampling | 0,04 | 0,90 | 0,08 |

O XGBoost apresentou o melhor equilíbrio entre Precision e Recall, alcançando F1-score de 0,85 com threshold de 0,5.

## 5. Ajuste do threshold de decisão

Por padrão, modelos de classificação utilizam o threshold de 0,5 para definir a classe prevista.

Neste projeto, também foi avaliado o threshold de 0,3 para verificar o impacto da redução do limite de decisão na identificação de fraudes.

A comparação apresentou os seguintes resultados:

- **Threshold 0,5:** Precision de 0,94, Recall de 0,78 e F1-score de 0,85.
- **Threshold 0,3:** Precision de 0,91, Recall de 0,79 e F1-score de 0,84.

A redução do threshold aumentou ligeiramente o Recall, mas também reduziu a Precision e o F1-score.

Dessa forma, foi escolhido o **threshold de 0,5**, por apresentar o melhor equilíbrio entre a identificação de fraudes e a redução de falsos positivos.

## 6. Teste com undersampling

Também foi realizado um teste utilizando undersampling, técnica que reduz a quantidade de exemplos da classe majoritária para equilibrar as classes no conjunto de treinamento.

Nesse teste, a quantidade de transações legítimas foi reduzida para ficar igual à quantidade de fraudes.

O undersampling foi aplicado somente aos dados de treinamento. O conjunto de teste permaneceu com sua distribuição original.

Resultados da classe fraude:

- Precision: 0,04
- Recall: 0,90
- F1-score: 0,08

Apesar de identificar uma parcela maior das fraudes, o modelo apresentou Precision muito baixa, indicando uma quantidade elevada de falsos positivos.

Esse resultado demonstra que o balanceamento das classes, por si só, não garante um bom desempenho do modelo.

## 7. Importância das variáveis e análise SHAP

Inicialmente, foi utilizada a importância das variáveis disponibilizada pelo XGBoost (`feature_importances_`) para identificar quais atributos tiveram maior relevância no modelo.

Também foi aplicada a técnica SHAP (SHapley Additive exPlanations), que permite compreender como cada variável contribui para as previsões do modelo.

Foram utilizados dois gráficos:

- **SHAP Bar Plot:** apresenta as variáveis com maior impacto médio nas previsões.
- **SHAP Beeswarm Plot:** mostra como os valores das variáveis influenciam as previsões, indicando se contribuem para aumentar ou reduzir a saída do modelo.

**Principais variáveis identificadas:** [Preencher após analisar os gráficos SHAP.]

## 8. Conclusão

O projeto demonstrou a importância de considerar o desbalanceamento das classes na construção e avaliação de modelos de detecção de fraudes.

Embora a acurácia seja uma métrica comum em problemas de classificação, ela não representa adequadamente o desempenho quando a classe de interesse é muito minoritária.

Entre os modelos avaliados, o XGBoost com threshold de 0,5 apresentou o melhor equilíbrio entre Precision, Recall e F1-score para a classe fraude.

O teste com undersampling também mostrou que aumentar o Recall pode resultar em um número elevado de falsos positivos, reforçando a importância de avaliar diferentes métricas antes de escolher o modelo final.

## 9. Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- SHAP
- Google Colab
