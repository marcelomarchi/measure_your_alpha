# alpha-calibration

Framework de calibração empírica da **função de produção da engenharia de software aumentada por IA**. Estima, a partir de dados de repositórios do GitHub, a elasticidade do trabalho (α) e a curva de saturação da produção (Ymax, Km) de equipes de desenvolvimento — permitindo comparar, com números, times **com** e **sem** IA.

Este é o material suplementar do artigo *A Nova Economia da Engenharia de Software: Uma Função de Produção Aumentada por IA* (Marcelo Tadeu Marchi, Vericode Tecnologia LTDA).

---

## A ideia em uma frase

Existe um número — **α**, a elasticidade do trabalho — que mede quanto do esforço adicional se converte em produção real à medida que uma equipe cresce. Este código estima esse número (e o teto de produção associado) a partir de dados que sua organização já gera, minerando pull requests do GitHub.

## O que o código estima

A partir de observações `(L, Y)` — tamanho de equipe e produção validada por período — o framework ajusta **dois modelos complementares**:

| Modelo | Forma | O que fornece | Quando usar |
|--------|-------|---------------|-------------|
| Cobb-Douglas | `Y = C · L^α` | elasticidade **α** (log-log) | comparabilidade com a literatura; regime sem teto |
| Saturação | `Y = Ymax · L / (Km + L)` | **teto** (Ymax) e **meia-saturação** (Km) | leitura gerencial; regime com teto |

Os dois se conectam pela elasticidade local `α_local(L) = Km / (Km + L)`. A concordância ou divergência entre eles é, ela própria, diagnóstica: se convergem, um expoente constante descreve bem a faixa observada; se divergem, há um teto de produção material, e Cobb-Douglas sozinho seria enganoso.

## Definições operacionais (importante)

O rigor do resultado depende de três definições:

- **L (trabalho):** número de *autores distintos ativos* por período — não o headcount nominal. Contas de bot/agente de IA são **excluídas** de L (elas compõem o multiplicador de eficiência, não a força de trabalho).
- **Y (produção):** *throughput validado* — pull requests mergeados na branch principal, subtraídos os revertidos em janela curta, ponderados por complexidade. **Nunca** a contagem bruta de PRs (que é o que infla enganosamente com IA).
- **Variação de L:** α só é estimável comparando equipes de **tamanhos diferentes** (ou a mesma organização ao longo do tempo). Um único time fornece um ponto, não uma curva.

## Instalação

```bash
git clone https://github.com/<seu-usuario>/alpha-calibration.git
cd alpha-calibration
pip install -r requirements.txt
```

Requer Python 3.9+.

## Uso

### Modo demonstração (sem token — dados sintéticos)

Roda o pipeline ponta a ponta com dados sintéticos, para validar a instalação e ver o formato da saída:

```bash
python calibrar_curva.py
```

O modo demo gera um painel sintético com parâmetros conhecidos, ajusta os dois modelos, e verifica se os parâmetros verdadeiros são recuperados dentro do intervalo de confiança — uma validação de que o pipeline está correto.

### Modo real (com dados do GitHub)

```bash
export GITHUB_TOKEN=ghp_xxxxxxxxxxxx
python calibrar_curva.py --orgs sua-org,outra-org --since 2025-01-01
```

O token precisa de permissão de leitura de repositórios. O script extrai pull requests, agrega em observações `(L, Y)` por equipe-período, e estima os parâmetros.

## Validação por Monte Carlo

O script `prototipo_montecarlo.py` caracteriza as propriedades dos estimadores por simulação (5.000 réplicas em dois regimes geradores). Demonstra que cada estimador é não-enviesado e bem-calibrado no regime que o gera, e que a existência de um teto de produção é **decidível pelos dados** — não uma premissa.

```bash
python prototipo_montecarlo.py
```

## Interpretação prática

- **α mais alto** (mais perto de 1) → a organização absorve crescimento bem; mais recursos fluem para entrega. O sistema escala.
- **α mais baixo** → o crescimento se perde em atrito (coordenação, filas de revisão, dependências). Adicionar recursos rende cada vez menos.
- **Km maior** → a saturação é adiada; a equipe sustenta ganhos por uma faixa maior de tamanhos antes de achatar.
- **Saturação prática** (95% do teto) ocorre em `L ≈ 19 · Km`.

Comparar α (e Km) entre coortes **com** e **sem** IA transforma a pergunta "a IA melhorou minha engenharia?" de percepção em medição.

## Ressalvas

- A produção `Y` minerada de repositórios captura a **fase de criação** de código (cerca de 8% do fluxo de valor de ponta a ponta, segundo a telemetria de value streams de Kersten). Ela é cega às fases de ideação (a montante) e release (a jusante). Um ganho de α reflete a produtividade da *fábrica de código*, não necessariamente o throughput de negócio de ponta a ponta.
- As curvas de saturação com valores específicos (55%, etc.) usadas em ilustrações do artigo são **modelo ilustrativo**, não medição. Valores empíricos de α, Ymax e Km dependem de calibração com dados reais — que é o propósito deste código.

## Estrutura do repositório

```
alpha-calibration/
├── calibrar_curva.py        # framework principal (extração, painel, estimadores, diagnóstico)
├── prototipo_montecarlo.py  # validação Monte Carlo dos estimadores
├── requirements.txt
├── LICENSE
└── README.md
```

## Citação

Se usar este código em trabalho acadêmico, cite o artigo associado:

> Marchi, M. T. *A Nova Economia da Engenharia de Software: Uma Função de Produção Aumentada por IA*. Vericode Tecnologia LTDA, 2026.

## Licença

MIT — veja [LICENSE](LICENSE).
