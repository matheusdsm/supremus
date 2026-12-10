# 🏆 Tier List de Algoritmos — KOF 98 (RL & ML em Lua)

Esta classificação avalia os **23 algoritmos** implementados no script considerando o cenário real de execução no emulador (FBNeo): **36 estados discretos** (ou 5 *features* contínuas), **ações discretas**, **60 FPS** e **rounds curtos**.

> **Critérios de avaliação:** velocidade de convergência em poucas partidas, estabilidade contra recompensas ruidosas, capacidade de atribuir crédito a sequências de golpes e adequação ao formato enxuto em Lua.

---

## 🟣 Tier S — Meta Absoluto (Melhores para este Script)

Algoritmos que extraem o máximo do formato tabular e convergem rápido com alta estabilidade.

* **`SARSA_L` (SARSA($\lambda$))** — **O melhor para jogos de luta.** Os *Eligibility Traces* propagam a recompensa de um golpe conectado para as ações anteriores (ex: andar/pular antes de bater), resolvendo o atraso de recompensa melhor que qualquer método de 1 passo.
* **`DOUBLE_Q` (Double Q-Learning)** — Corrige o viés de superestimação do Q-Learning clássico com custo computacional quase zero. Muito consistente em espaços pequenos.
* **`DYNA_Q` (Dyna-Q)** — Aprende um modelo das transições e faz 5 passos extras de planejamento a cada ação real. Aprende drasticamente mais rápido por partida que métodos puramente *model-free*.
* **`EXP_SARSA` (Expected SARSA)** — Elimina a variância da escolha aleatória da próxima ação usando o valor esperado sob a política $\epsilon$-greedy. Mais estável que SARSA e Q-Learning.
* **`SAC` (Soft Actor-Critic Discreto)** — Combina críticos gêmeos (`min(Q, QT)`) com máxima entropia, mantendo exploração inteligente sem ficar preso em um único golpe repetitivo.

---

## 🔵 Tier A — Muito Fortes e Confiáveis

Excelente desempenho geral, com pequenas desvantagens frente ao Tier S.

* **`Q_LEARNING`** — O clássico imbatível em simplicidade. Converge rápido nos 36 estados, perdendo apenas para `DOUBLE_Q` em estabilidade.
* **`DQN` (Tabular c/ Replay & Target)** — O *Experience Replay* reaproveita transições boas e a tabela alvo (`QT`) evita oscilações bruscas nos valores Q.
* **`PPO`** — O melhor entre os métodos puramente *policy-gradient* aqui. O *clipping* em $[0{,}8;\ 1{,}2]$ com bônus de entropia impede atualizações destrutivas.
* **`UCB`** — Substitui a exploração cega do $\epsilon$-greedy por exploração guiada por incerteza, testando golpes pouco usados nos estados certos.
* **`A3C` (A2C Multi-step)** — Com *rollouts* de 4 passos e regularização de entropia, equilibra bem velocidade de aprendizado e variedade de golpes.

---

## 🟢 Tier B — Bons, mas com Limitações Práticas

Funcionam bem, porém sofrem com maior variância, lentidão ou sobrecarga para o ganho entregue.

* **`SARSA`** — Sólido e seguro (*on-policy*), mas tem mais variância que o `EXP_SARSA` e aprende mais devagar que `SARSA_L`.
* **`TRPO`** — A checagem de divergência KL com *backtracking* garante atualizações super seguras, mas o passo conservador faz o agente demorar mais para se adaptar.
* **`TD3`** — Críticos gêmeos e atualização atrasada ajudam muito na estabilidade, mas sua natureza determinística brilha mais em ações contínuas do que em botões discretos.
* **`TD_LEARNING`** — Funciona bem como avaliador de estados $V(s)$, mas a adaptação híbrida para escolher ações em $Q(s,a)$ fica atrás de algoritmos dedicados a controle.
* **`MLP` (Rede Neural)** — Generaliza entre distâncias e vidas contínuas sem depender dos 36 estados fixos, mas uma rede `5 → 6 → 10` online sem *batching* demora mais para estabilizar do que uma tabela Q.

---

## 🟡 Tier C — Situacionais / Convergência Lenta

Tendem a precisar de muito mais rounds ou sofrem com a dinâmica de recompensas do KOF.

* **`DDPG`** — Sem os críticos gêmeos do `TD3`, sofre mais com superestimação em ações discretas.
* **`MONTE_CARLO`** — Mesmo com *bootstrapping* no truncamento de 20 passos, esperar sequências longas gera alta variância em trocas rápidas de golpes.
* **`REINFORCE`** — Clássico e didático, mas atualizar só ao fim da trajetória com gradiente de política puro tem variância alta demais para aprender rápido em tempo real.
* **`LOGREG` (Regressão Logística)** — Modelo linear simples demais para capturar relações não-lineares de combate (como distância + altura + vida simultaneamente).
* **`KMEANS`** — Interessante por criar estados dinamicamente com 4 centróides, mas 4 *clusters* perdem granularidade de vida comparado aos 36 estados fixos.

---

## 🔴 Tier D — Mais Didáticos que Práticos neste Script

Ótimos para estudo e comparação, mas estruturalmente limitados no ambiente de 20 linhas.

* **`MCTS`** — Sem acesso a *savestates* rápidos para simular o jogo real, depende do modelo tabular `MOD` (que é determinístico e incompleto), limitando a qualidade da árvore de busca.
* **`ES` (Estratégias Evolutivas)** — Perturbar pesos aleatoriamente sem gradiente funciona bem em paralelo com centenas de agentes, mas com 1 agente em tempo real converge muito devagar.
* **`KNN`** — Como só armazena experiências com recompensa positiva ($r > 0$), pode repetir golpes que deram certo por sorte uma vez e ignorar punições severas.

---

## 📊 Resumo Rápido

| Tier | Algoritmos | Indicação de Uso |
| :---: | :--- | :--- |
| **S** | `SARSA_L`, `DOUBLE_Q`, `DYNA_Q`, `EXP_SARSA`, `SAC` | Melhor desempenho real em treino e luta |
| **A** | `Q_LEARNING`, `DQN`, `PPO`, `UCB`, `A3C` | Alternativas fortes e muito estáveis |
| **B** | `SARSA`, `TRPO`, `TD3`, `TD_LEARNING`, `MLP` | Bons resultados com treino mais longo |
| **C** | `DDPG`, `MONTE_CARLO`, `REINFORCE`, `LOGREG`, `KMEANS` | Experimentos e comparação de paradigmas |
| **D** | `MCTS`, `ES`, `KNN` | Fins didáticos e demonstração conceitual |