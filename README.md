# Give Me Some Credit: previsão de inadimplência

Trabalho de **Consolidação do Conteúdo** da disciplina *Reconhecimento de Padrões*
(Mestrado Profissional em Computação Aplicada, Ifes Campus Serra).

Desafio do Kaggle: [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit).
Objetivo: prever a probabilidade de um tomador de crédito sofrer atraso grave (90 dias ou mais) em 2 anos.

**Notebook:** [`give_me_some_credit.ipynb`](give_me_some_credit.ipynb)

## Resultado

| Modelo | AUC-ROC (teste) | AUC-PR | Precisão | Recall | F1 |
|---|---|---|---|---|---|
| Gradient Boosting | **0,865** | 0,406 | 0,402 | 0,525 | 0,455 |
| Random Forest | 0,864 | 0,398 | 0,426 | 0,474 | 0,449 |
| Regressão Logística | 0,856 | 0,367 | 0,378 | 0,530 | 0,441 |
| Árvore de Decisão | 0,852 | 0,356 | 0,375 | 0,514 | 0,434 |
| Dummy (piso) | 0,500 | 0,067 | 0 | 0 | 0 |

A base é desbalanceada (6,7% de inadimplentes), por isso a métrica principal é a AUC-ROC e não a acurácia.

### Além do modelo único (seção 7 do notebook)

| Pergunta | Resultado |
|---|---|
| Ensembles de modelos ajudam? | Empilhamento 0,8654 e votação 0,8647 na validação cruzada, contra 0,8655 do Gradient Boosting: **empate**. As previsões dos modelos têm correlação de 0,93 a 0,98 |
| Mais dados ajudariam? | Não: a curva de aprendizado achata depois de ~25 mil clientes |
| Ponto de corte por custo | Com calote 2×, 5× e 10× mais caro, o mesmo modelo acha 41%, 57% e 70% dos calotes |
| A nota é uma probabilidade? | Não: média de 0,33 contra 6,7% reais. A calibração isotônica leva a 0,069 (Brier de 0,146 para 0,049) sem mudar a AUC |
| Perfis de clientes (KMeans) | k = 2 pela silhueta: um grupo de 7% dos clientes com 34,6% de inadimplência. Como feature, não melhora o modelo |

**Apresentação:** [`apresentacao/apresentacao.html`](apresentacao/apresentacao.html), 20 slides com notas de fala (tecla N).

## Técnicas usadas

`Pipeline` com limpeza e engenharia de features, imputação e padronização dentro da validação cruzada (sem vazamento),
`GridSearchCV` com `StratifiedKFold` (5 dobras), Árvore de Decisão, Random Forest e Gradient Boosting,
escolha de limiar por previsões fora da amostra, curvas ROC e Precisão × Recall, matriz de confusão e importância por permutação.
Na seção 7: votação suave e empilhamento (*stacking*), curva de aprendizado, limiar por custo, calibração (`CalibratedClassifierCV`),
dependência parcial e KMeans (silhueta, cotovelo e distâncias aos centros como feature dentro do `Pipeline`).

## Como reproduzir

```bash
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Baixe `cs-training.csv` em <https://www.kaggle.com/c/GiveMeSomeCredit/data> (exige login e aceite das regras da competição).
2. Salve em `data/cs-training.csv` (a pasta `data/` não é versionada, porque os dados pertencem ao Kaggle).
3. Abra o notebook e rode **Run All**. A semente fixa (`SEED = 42`) reproduz os resultados. Leva cerca de 5 minutos.
