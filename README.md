# Supremus — Human Adaptive Sparring & Self-Play RL para KOF '98

Bot de **Reinforcement Learning (RL)** em Lua desenvolvido para o emulador **FinalBurn Neo (FBNeo)**, focado em criar um oponente adaptativo com tempo de reação e comportamento humanos para *The King of Fighters '98* (MVS/AES), além de contar com um modo autônomo de treinamento via **Self-Play**[cite: 1].

---

## Principais Funcionalidades

* **Percepção e Reflexos Humanos:** Simula janela de atraso de reação (configurável para níveis *casual*, *realista* ou *torneio*), taxa de erro humano e defesa reativa probabilística. Desativado automaticamente no modo de treinamento[cite: 1].
* **Perfilamento Dinâmico do Oponente:** Monitora continuamente as tendências do Player 1 (frequência de saltos, ataques, avanços e recuos) em janela móvel para compor a representação de estado[cite: 1].
* **10 Algoritmos de RL Tabular/Política Integrados:** Alternáveis em tempo real sem reiniciar o emulador:
  * **Baseados em Valor:** `Q_LEARNING`, `SARSA` (Expected SARSA), `DQN` (com *Experience Replay* e *Target Table*), `MONTE_CARLO` e `TD_LEARNING` (TD(0))[cite: 1].
  * **Policy Gradient / Actor-Critic:** `PPO` (padrão, com *clipping* e mini-épocas), `REINFORCE`, `TRPO` (com limite de passo KL), `A3C` (com regularização de entropia) e `DDPG` (com *Polyak averaging* no *Target Critic*)[cite: 1].
* **Modo Treino (Self-Play Automatizado):** Assume o controle de ambos os jogadores (P1 e P2), salva um *savestate* inicial e reinicia automaticamente o round sempre que ocorre um KO[cite: 1].
* **Persistência e Telemetria:** Salva a memória aprendida (`Q`, `V`, `POLICY` e perfil do oponente) em arquivo texto e registra um log detalhado (`TSV`) de cada atualização de peso/política[cite: 1].
* **HUD e Scanner de RAM:** Interface na tela exibindo HP real, distância, contexto, ação atual, taxa de exploração ($\epsilon$) e última recompensa, além de diagnóstico rápido de endereços de memória para ROM hacks[cite: 1].

---

## Arquitetura do Espaço de Estados e Ações

### Representação de Estado (`chave_estado`)
O estado atual é discretizado e concatenado no formato `contexto:hp1:hp2:tendencia_salto:tendencia_ataque:tendencia_avanco`[cite: 1]:
* **Contexto espacial:** `perto` ($< 72\text{px}$), `medio`, `longe` ($> 155\text{px}$) ou `aereo`[cite: 1].
* **Faixas de HP:** `alto` ($\ge 70$), `medio` ($\ge 35$) ou `baixo` ($< 35$)[cite: 1].
* **Tendências do P1:** `baixa` ($\le 0.25$), `media` ou `alta` ($\ge 0.55$)[cite: 1].

### Espaço de Ações por Contexto
As ações executam sequências de direcionais e botões orientadas automaticamente conforme o lado da tela em que o personagem se encontra[cite: 1]:
* **Perto:** `chute_baixo`, `soco_forte`, `agachar`, `recuar`, `pulinho`, `rolar`, `esperar`[cite: 1].
* **Médio:** `andar`, `recuar`, `pulinho`, `correr`, `esperar`, `agachar`, `meia_lua`, `rolar`[cite: 1].
* **Longe:** `andar`, `correr`, `esperar`, `recuar`, `meia_lua`, `pulo`[cite: 1].
* **Aéreo:** `defender_pe`, `soco_forte`, `meia_lua`, `rolar`, `recuar`[cite: 1].

---

## Mapa de Memória (RAM KOF '98 MVS/AES)

| Endereço / Offset | Descrição | Observação |
| :--- | :--- | :--- |
| `0x108100` / `0x108300` | Base RAM Player 1 / Player 2 | Ponteiros principais[cite: 1] |
| `+0x18` / `+0x20` | Coordenadas `X` / `Y` | Leitura *signed word*[cite: 1] |
| `+0x139` | Dano recebido (`0x108239` / `0x108439`) | `0` = HP cheio, `103` = morto, `255` (`0xFF`) = KO[cite: 1] |
| `+0x13E` | Medidor de *Stun* | `0x10823E` / `0x10843E`[cite: 1] |
| `+0x143` | Barra de *Power* (Especial) | Valores de `0` a `128`[cite: 1] |

---

## Como Usar

1. Abra o **FinalBurn Neo (FBNeo)** e carregue a ROM de *The King of Fighters '98* (`kof98`)[cite: 1].
2. No menu do emulador, acesse **Game > Lua Scripting > New Lua Script Window...**[cite: 1]
3. Selecione o arquivo `supremus.lua` e clique em **Run**[cite: 1].
4. O bot assumirá o controle do **Player 2** automaticamente (ideal para jogar no modo *1P vs 2P* ou *Practice*)[cite: 1].

### Atalhos de Teclado (Hotkeys Lua)

| Tecla | Função |
| :---: | :--- |
| **`1`** | Liga / Desliga o bot[cite: 1] |
| **`2`** | Reseta a Q-table, Política, Valor de Estado e Perfil[cite: 1] |
| **`3`** | Salva o aprendizado manualmente em disco[cite: 1] |
| **`4`** | Alterna ciclicamente entre os 10 algoritmos de RL[cite: 1] |
| **`5`** | Liga / Desliga o **Modo Treino** (salva *Slot 1* e inicia *Self-Play* com auto-reset no KO)[cite: 1] |
| **`6`** | Executa o Scanner de RAM de HP no console Lua (diagnóstico para ROM hacks)[cite: 1] |

---

## Configuração e Arquivos Gerados

Todos os hiperparâmetros (`reacao_min`, `reacao_max`, `alpha`, `gamma`, `epsilon`, `clip_ppo`, recompensas e penalidades) podem ser ajustados diretamente na tabela `CFG` no topo do script `supremus.lua`[cite: 1].

Durante a execução, o script gera dois arquivos no diretório raiz do emulador[cite: 1]:
* `kof98_ai_v4_memory.txt`: Armazena o cabeçalho de versão (`KOF98_AI_V4`), estatísticas de perfil do oponente e os pesos das tabelas `Q`, `V` e `P`[cite: 1].
* `kof98_ai_q_updates.txt`: Log tabulado (`UPDATE`, `FRAME`, `ALGORITMO`, `TIPO`, `ESTADO`, `ACAO`, `REWARD`, `ANTIGO`, `NOVO`, `DELTA`) para análise de convergência[cite: 1].
