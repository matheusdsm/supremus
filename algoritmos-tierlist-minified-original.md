# Tier List — Algoritmos de RL no Script KOF '98 AI

Avaliação técnica baseada na arquitetura tabular do script (`supremus.lua`), considerando espaço de estados discreto, recompensas ruidosas por janela de frames e necessidade de *mix-ups* em jogos de luta.

| Tier | Algoritmo | Família | Velocidade de Adaptação | Estabilidade | Variedade (Mix-ups) | Desempenho Prático no Script |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **S** | **Expected SARSA** | Valor (On-policy) | Alta | Alta | Média | Converge rápido em tabela pequena e lida melhor que o Q-Learning com o ruído do atraso humano e da exploração (`epsilon`), ponderando o risco médio das próximas ações. |
| **S** | **PPO** | Política (Actor-Critic) | Média-Alta | Muito Alta | Alta | Melhor escolha geral para luta: a política *softmax* garante *mix-ups* naturais e o *clip* (`0.20`) impede que um combo alto tomado destrua o aprendizado acumulado. |
| **S** | **Q-Learning** | Valor (Off-policy) | Muito Alta | Média | Média | Mais agressivo e rápido para descobrir a punição ótima em cada distância/HP, embora possa oscilar mais quando o oponente muda de padrão bruscamente. |
| **A** | **A3C** | Política + Entropia | Média-Alta | Alta | Muito Alta | O termo de entropia impede o bot de viciar em um único golpe seguro, mantendo a ofensiva variada; perde apenas um pouco de estabilidade para o PPO por não ter *clip*. |
| **A** | **DQN** | Valor + Replay | Baixa-Média | Muito Alta | Média | O *Experience Replay* e a `Q_TARGET` filtram bem frames ruidosos, mas o *buffer* de 200 transições deixa a adaptação lenta contra humanos que mudam de ritmo no meio do round. |
| **A** | **DDPG** | Actor-Critic + Polyak | Média | Muito Alta | Alta | Adaptado para ações discretas com *Target Critic* suave (`tau = 0.05`), entrega atualizações de valor muito estáveis, mesmo sendo uma arquitetura originalmente pensada para controle contínuo. |
| **B** | **TRPO** | Política (KL-limit) | Baixa | Muito Alta | Alta | Muito estável graças ao limite de passo via `kl_trpo_max`, porém conservador demais na forma tabular — demora mais rounds para explorar novas respostas. |
| **B** | **TD_LEARNING** | TD(0) Híbrido | Média | Alta | Média | Usa `V(s)` para suavizar `Q(s,a)`, mas fica no meio-termo sem entregar a otimalidade *off-policy* do Q-Learning nem a aleatoriedade estratégica dos métodos de política. |
| **C** | **REINFORCE** | Política (PG básico) | Média | Baixa | Baixa | Sem *clip* nem bônus de entropia, sofre com alta variância e tende a travar cedo em uma única ação que deu sorte nas primeiras trocas. |
| **C** | **MONTE_CARLO** | Episódico / Horizonte | Muito Baixa | Baixa | Média | Esperar o fim do round ou 20 ações (`horizonte_mc`) gera atribuição de crédito ruim: um golpe certo no início acaba punido se o bot tomar um especial 15 ações depois. |

---

## Recomendações de Uso no Emulador

* **Treino Self-Play (IA vs IA):** Use **PPO** ou **A3C**. Como ambos atualizam uma distribuição de probabilidade (*softmax*), evitam que P1 e P2 fiquem presos repetindo o mesmo golpe infinitamente.
* **Sparring contra Humano (Adaptação Rápida):** Use **Expected SARSA** ou **Q-Learning**. Eles identificam falhas repetitivas do jogador (como pular demais ou apertar botões no wakeup) em poucos rounds.
* **Sessões Longas sem Oscilação:** Use **DQN** ou **DDPG** quando quiser que o bot mantenha uma memória mais consolidada sem esquecer o que aprendeu após uma sequência ruim.