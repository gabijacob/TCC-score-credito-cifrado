# Credit Scoring com Criptografia Homomórfica

## Sobre o projeto

Este repositório contém a implementação desenvolvida como parte do meu Trabalho de Conclusão de Curso (TCC) em Engenharia de Computação na Universidade Estadual de Campinas (Unicamp).

O trabalho investiga a aplicação de **Criptografia Completamente Homomórfica (CCH)** em modelos de *credit scoring*, permitindo realizar inferências diretamente sobre dados cifrados, sem a necessidade de decifrá-los durante o processamento.

Para avaliar essa abordagem, foram implementados e comparados dois modelos de aprendizado de máquina, **Árvore de Decisão** e **Regressão Logística**, utilizando as bibliotecas [Concrete-ML](https://github.com/zama-ai/concrete-ml) e [Scikit-learn](https://scikit-learn.org/). Os experimentos analisam tanto o desempenho preditivo quanto o custo computacional da execução em diferentes cenários, incluindo a inferência homomórfica.

O objetivo é investigar o equilíbrio entre a preservação da privacidade dos dados, a qualidade das previsões e a eficiência computacional, avaliando a viabilidade dessa abordagem em aplicações de análise de crédito.

## Como executar o projeto

### 1. Requisitos

- Python 3.12
- pip
- Dataset `database.xls`

As dependências do projeto estão listadas no arquivo `requirements.txt`.

### 2. Instalação

**macOS (MacBook)**

Para facilitar a instalação, execute o script na raiz do projeto:

```bash
bash setup.sh
```

O script cria o ambiente virtual `.venv-concrete` e instala automaticamente todas as dependências especificadas em `requirements.txt`.

Em seguida, ative o ambiente:

```bash
source .venv-concrete/bin/activate
```

**Outros sistemas operacionais**

A instalação deve ser realizada manualmente, seguindo as instruções específicas do sistema operacional. Utilize o arquivo `requirements.txt` para instalar as dependências:

```bash
python -m pip install -r requirements.txt
```

Recomenda-se criar e ativar um ambiente virtual antes de instalar as dependências.

### 3. Executar os experimentos

Com o ambiente virtual ativado, execute:

**Árvore de Decisão:**

```bash
python decision-tree/src.py
```

**Regressão Logística:**

```bash
python logistic-regression/src.py
```

### 4. Encerrar o ambiente

Após executar os experimentos:

```bash
deactivate
```

**Observação:** O dataset `database.xls` deve estar nos caminhos esperados pelos scripts. Portanto, não altere sua localização após clonar o repositório.