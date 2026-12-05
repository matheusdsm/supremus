-- KOF98_AI_FBNEO.lua
-- supremus
-- Human Adaptive Sparring & Self-Play RL para FBNeo
--
-- Hotkeys Lua:
--   1 = Liga / Desliga bot
--   2 = Reseta Q-table, Policy e perfil
--   3 = Salva aprendizado manualmente
--   4 = Alterna o algoritmo de aprendizado
--   5 = Liga / Desliga Modo Treino (Self-Play + Auto-Load Slot 1 no KO)
--   6 = Scanner de RAM (ajuda a achar HP se usar ROM Hack)

local CFG = {
    -- Percepcao humana (desativada automaticamente no Modo Treino)
    reacao_min = 10, -- casual: 16, realista: 13, torneio: 10
    reacao_max = 18, -- casual: 28, realista: 22, torneio: 18
    chance_erro = 0.05, -- casual: 0.15, realista: 0.09, torneio: 0.05
    chance_defesa = 0.68, -- casual: 0.45, realista: 0.58, torneio: 0.68
    chance_manter_defesa = 0.88, -- casual: 0.65, realista: 0.78, torneio: 0.88
    -- Distancias e fisica
    perto = 72,
    longe = 155,
    altura_pulo = 8,
    -- Algoritmo inicial: Q_LEARNING, SARSA, DQN, REINFORCE, TRPO,
    -- PPO, A3C, DDPG, MONTE_CARLO ou TD_LEARNING
    algoritmo = "PPO",
    -- Hiperparametros RL
    alpha = 0.15,
    gamma = 0.85,
    epsilon = 0.18,
    epsilon_min = 0.04,
    epsilon_decay = 0.9995,
    recompensa_ataque = 1.2,
    penalidade_dano = 1.0,
    recompensa_defesa = 0.25,
    penalidade_inacao = -0.02,
    recompensa_max = 35,
    temperatura = 0.65,
    clip_ppo = 0.20,
    kl_trpo_max = 0.015,
    horizonte_mc = 20,
    lambda_critic = 0.12,
    limite_valor_rl = 500, -- evita NaN/inf em updates longos (ex: TRPO/A3C)
    -- Avaliacao e persistencia
    janela_aval = 12,
    janela_perfil = 180,
    persistencia = "kof98_ai_v4_memory.txt",
    arquivo_q_updates = "kof98_ai_q_updates.txt",
    salvar_a_cada = 30,
    flush_q_updates = 1, -- 1 = grava na hora; aumente (ex: 20) se usar fast-forward
    logar_apenas_q = false, -- true = grava apenas updates de Q; false = grava Q e POLICY
    limpar_log_no_reset = false,
    slot_treino = 1,
    mostrar_hud = true
}

-- Enderecos RAM KOF '98 (MVS/AES padrao no FBNeo)
-- Nota: No KOF 98, 0x139 armazena o DANO recebido (0 = cheio, 103 = morto).
-- 0x13E e o medidor de Stun (tontura).
local P1, P2 = 0x108100, 0x108300
local OFF_X = 0x18
local OFF_Y = 0x20
local OFF_DANO = 0x139 -- 0x108239 (P1) e 0x108439 (P2)
local OFF_STUN = 0x13E -- 0x10823E (P1) e 0x10843E (P2)
local OFF_POWER = 0x143 -- Barra de especial (0 a 128)
local HP_MAX = 103

local BOTAO = {
    A = "Button A",
    B = "Button B",
    C = "Button C",
    D = "Button D"
}

local ligado = true
local modo_treino = false
local frame = 0
local atraso = math.random(CFG.reacao_min, CFG.reacao_max)
local historico = {}
local ultimo_ataque_p1 = false
local ultimo_aereo_p1 = false

-- Estado de execucao P2 (IA Principal)
local fila = {}
local passo = nil
local restante = 0
local acao_atual = "esperar"
local contexto_atual = "medio"
local defendendo = false
local atacou_na_janela = false

-- Estado de execucao P1 (usado apenas no Modo Treino Self-Play)
local fila_p1 = {}
local passo_p1 = nil
local restante_p1 = 0

-- Estruturas RL
local Q = {}
local V = {}
local POLICY = {}
local trajetoria = {}
local perfil = {
    saltos = 0,
    ataques = 0,
    avancos = 0,
    recuos = 0,
    observacoes = 0,
    salto = 0.20,
    ataque = 0.35,
    avanco = 0.30,
    recuo = 0.20
}

local pendente = nil
local total_aprendizados = 0
local epsilon_atual = CFG.epsilon
local ultimo_reward = 0
local ultimo_status = "pronto"
local ultimo_save = "nao salvo"
local ultimo_tempo_ko = 0

-- Log separado de Q/Policy updates
local buffer_q_updates = {}
local log_header_verificado = false
local total_q_updates = 0

math.randomseed(os.time())

local function clamp(v, lo, hi)
    if v < lo then
        return lo
    end
    if v > hi then
        return hi
    end
    return v
end

local function sanitizar_numero(v, fallback)
    if type(v) ~= "number" or v ~= v or v == math.huge or v == -math.huge then
        return fallback or 0
    end
    return clamp(v, -CFG.limite_valor_rl, CFG.limite_valor_rl)
end

local function garantir_acao_na_lista(lista, acao)
    for _, ac in ipairs(lista) do
        if ac == acao then
            return lista
        end
    end
    local copia = {}
    for i = 1, #lista do
        copia[i] = lista[i]
    end
    copia[#copia + 1] = acao
    return copia
end

local function safe_read_word(addr)
    local ok, value =
        pcall(
        function()
            return memory.readwordsigned(addr)
        end
    )
    if ok and type(value) == "number" then
        return value
    end
    return 0
end

local function safe_read_byte(addr)
    local ok, value =
        pcall(
        function()
            return memory.readbyte(addr)
        end
    )
    if ok and type(value) == "number" then
        return value
    end
    return 0
end

-- Converte o byte de dano (0..103) em vida real (103..0)
local function ler_hp_real(base_addr)
    local dano = safe_read_byte(base_addr + OFF_DANO)
    if dano == 255 then
        return 0
    end -- 0xFF indica KO no KOF98
    return clamp(HP_MAX - dano, 0, HP_MAX)
end

local function observar()
    local j = {}
    local ok, result =
        pcall(
        function()
            return joypad.get()
        end
    )
    if ok and type(result) == "table" then
        j = result
    end

    local apertou_p1 = false
    for _, nome in pairs(BOTAO) do
        if j["P1 " .. nome] then
            apertou_p1 = true
            break
        end
    end

    return {
        x1 = safe_read_word(P1 + OFF_X),
        y1 = safe_read_word(P1 + OFF_Y),
        x2 = safe_read_word(P2 + OFF_X),
        y2 = safe_read_word(P2 + OFF_Y),
        hp1 = ler_hp_real(P1),
        hp2 = ler_hp_real(P2),
        pow2 = safe_read_byte(P2 + OFF_POWER),
        apertou_botao = apertou_p1
    }
end

local function distancia(o)
    return math.abs(o.x1 - o.x2)
end

local function contexto(o)
    local d = distancia(o)
    if (math.abs(o.y1) > CFG.altura_pulo or math.abs(o.y2) > CFG.altura_pulo) and d < CFG.longe + 40 then
        return "aereo"
    elseif d < CFG.perto then
        return "perto"
    elseif d > CFG.longe then
        return "longe"
    end
    return "medio"
end

local function faixa_hp(hp)
    if hp >= 70 then
        return "alto"
    end
    if hp >= 35 then
        return "medio"
    end
    return "baixo"
end

local function faixa_tendencia(v)
    if v >= 0.55 then
        return "alta"
    end
    if v <= 0.25 then
        return "baixa"
    end
    return "media"
end

local function chave_estado(o)
    return table.concat(
        {
            contexto(o),
            faixa_hp(o.hp1),
            faixa_hp(o.hp2),
            faixa_tendencia(perfil.salto),
            faixa_tendencia(perfil.ataque),
            faixa_tendencia(perfil.avanco)
        },
        ":"
    )
end

local function atualizar_perfil(o, anterior)
    local d = distancia(o)
    local delta = anterior and (d - anterior) or 0
    perfil.observacoes = perfil.observacoes + 1

    local no_ar = math.abs(o.y1) > CFG.altura_pulo
    if no_ar then
        perfil.saltos = perfil.saltos + 1
    end
    if o.apertou_botao then
        perfil.ataques = perfil.ataques + 1
    end
    if delta < -2 then
        perfil.avancos = perfil.avancos + 1
    end
    if delta > 2 then
        perfil.recuos = perfil.recuos + 1
    end

    local n = math.min(perfil.observacoes, CFG.janela_perfil)
    local peso = 1 / n
    perfil.salto = perfil.salto * (1 - peso) + (no_ar and 1 or 0) * peso
    perfil.ataque = perfil.ataque * (1 - peso) + (o.apertou_botao and 1 or 0) * peso
    perfil.avanco = perfil.avanco * (1 - peso) + (delta < -2 and 1 or 0) * peso
    perfil.recuo = perfil.recuo * (1 - peso) + (delta > 2 and 1 or 0) * peso
end

local function qvalue(s, a)
    if s == nil or a == nil then
        return 0
    end
    if not Q[s] then
        Q[s] = {}
    end
    if Q[s][a] == nil then
        Q[s][a] = 0
    end
    return Q[s][a]
end

local function set_qvalue(s, a, v)
    if s == nil or a == nil then
        return 0
    end
    if not Q[s] then
        Q[s] = {}
    end
    local limpo = sanitizar_numero(v, 0)
    Q[s][a] = limpo
    return limpo
end

local function politica_value(s, a)
    if s == nil or a == nil then
        return 0
    end
    if not POLICY[s] then
        POLICY[s] = {}
    end
    if POLICY[s][a] == nil then
        POLICY[s][a] = 0
    end
    return POLICY[s][a]
end

local function set_politica_value(s, a, v)
    if s == nil or a == nil then
        return 0
    end
    if not POLICY[s] then
        POLICY[s] = {}
    end
    local limpo = sanitizar_numero(v, 0)
    POLICY[s][a] = limpo
    return limpo
end

local function valor_estado(s)
    if s == nil then
        return 0
    end
    if V[s] == nil then
        V[s] = 0
    end
    return V[s]
end

local function set_valor_estado(s, v)
    if s == nil then
        return 0
    end
    local limpo = sanitizar_numero(v, 0)
    V[s] = limpo
    return limpo
end

local function usa_politica()
    local a = CFG.algoritmo
    return a == "REINFORCE" or a == "TRPO" or a == "PPO" or a == "A3C" or a == "DDPG"
end

local function probabilidade(s, a, lista)
    if not lista or #lista == 0 then
        return 1
    end
    local temp = math.max(0.05, CFG.temperatura)
    local maxv = -math.huge
    for _, nome in ipairs(lista) do
        maxv = math.max(maxv, politica_value(s, nome) / temp)
    end
    local soma = 0
    for _, nome in ipairs(lista) do
        soma = soma + math.exp(clamp(politica_value(s, nome) / temp - maxv, -40, 40))
    end
    if soma <= 0 or soma ~= soma then
        return 1 / #lista
    end
    return math.exp(clamp(politica_value(s, a) / temp - maxv, -40, 40)) / soma
end

local function escolher_proxima(s, lista)
    if usa_politica() then
        local r, acumulado = math.random(), 0
        for _, a in ipairs(lista) do
            local p = probabilidade(s, a, lista)
            acumulado = acumulado + p
            if r <= acumulado then
                return a, p
            end
        end
        local ult = lista[#lista]
        return ult, probabilidade(s, ult, lista)
    end

    if math.random() < epsilon_atual then
        local escolhida = lista[math.random(#lista)]
        return escolhida, 1 / #lista
    end

    local melhor, candidatos = -math.huge, {}
    for _, a in ipairs(lista) do
        local v = qvalue(s, a)
        if v > melhor then
            melhor, candidatos = v, {a}
        elseif v == melhor then
            candidatos[#candidatos + 1] = a
        end
    end
    if #candidatos == 0 then
        candidatos = lista
    end
    return candidatos[math.random(#candidatos)], 1 / #candidatos
end

local function flush_q_updates_log(forcar)
    if #buffer_q_updates == 0 then
        return
    end
    if not forcar and #buffer_q_updates < CFG.flush_q_updates then
        return
    end

    if not log_header_verificado then
        local check = io.open(CFG.arquivo_q_updates, "r")
        local precisa_header = true
        if check then
            local primeira = check:read("*l")
            check:close()
            if primeira and #primeira > 0 then
                precisa_header = false
            end
        end
        if precisa_header then
            local fh = io.open(CFG.arquivo_q_updates, "w")
            if fh then
                fh:write("UPDATE\tFRAME\tALGORITMO\tTIPO\tESTADO\tACAO\tREWARD\tANTIGO\tNOVO\tDELTA\n")
                fh:close()
            end
        end
        log_header_verificado = true
    end

    local f = io.open(CFG.arquivo_q_updates, "a")
    if not f then
        return
    end
    for i = 1, #buffer_q_updates do
        f:write(buffer_q_updates[i])
    end
    f:close()
    buffer_q_updates = {}
end

local function registrar_q_update(tipo, s, a, reward, antigo, novo)
    if CFG.logar_apenas_q and tipo ~= "Q" then
        return
    end
    total_q_updates = total_q_updates + 1
    local delta = novo - antigo
    buffer_q_updates[#buffer_q_updates + 1] =
        string.format(
        "%d\t%d\t%s\t%s\t%s\t%s\t%.6f\t%.6f\t%.6f\t%.6f\n",
        total_q_updates,
        frame,
        CFG.algoritmo,
        tipo,
        tostring(s),
        tostring(a),
        reward,
        antigo,
        novo,
        delta
    )
    flush_q_updates_log(false)
end

local function atualizar_mc()
    local G = 0
    for i = #trajetoria, 1, -1 do
        local t = trajetoria[i]
        G = t.reward + CFG.gamma * G
        local antigo = qvalue(t.estado, t.acao)
        local novo = set_qvalue(t.estado, t.acao, antigo + CFG.alpha * (G - antigo))
        registrar_q_update("Q", t.estado, t.acao, t.reward, antigo, novo)
    end
    trajetoria = {}
end

local acoes_para

-- Estruturas auxiliares para DQN (Replay + Q_TARGET) e DDPG (Target Critic suave)
local Q_TARGET = {}
local V_TARGET = {}
local dqn_replay = {}
local dqn_steps = 0

local function qtarget_value(s, a)
    if s == nil or a == nil or not Q_TARGET[s] then
        return 0
    end
    return Q_TARGET[s][a] or 0
end

local function sincronizar_q_target()
    Q_TARGET = {}
    for st, acoes in pairs(Q) do
        Q_TARGET[st] = {}
        for ac, val in pairs(acoes) do
            Q_TARGET[st][ac] = val
        end
    end
end

local function vtarget_value(s)
    if s == nil then
        return 0
    end
    if V_TARGET[s] == nil then
        V_TARGET[s] = valor_estado(s)
    end
    return V_TARGET[s]
end

local function set_vtarget_value(s, v)
    if s == nil then
        return 0
    end
    local limpo = sanitizar_numero(v, 0)
    V_TARGET[s] = limpo
    return limpo
end

-- Atualiza os logits softmax de todas as acoes disponiveis no estado s.
-- Inclui o fator 1/temperatura para casar com probabilidade().
local function atualizar_politica_softmax(s, a, lista_acoes, passo, decay, beta_entropia, alpha_entropia)
    if not lista_acoes or #lista_acoes == 0 then
        return politica_value(s, a)
    end

    local inv_temp = 1 / math.max(0.05, CFG.temperatura)
    local probs = {}
    local entropia = 0

    for _, ac in ipairs(lista_acoes) do
        local p_ac = math.max(1e-6, probabilidade(s, ac, lista_acoes))
        probs[ac] = p_ac
        if beta_entropia and beta_entropia ~= 0 then
            entropia = entropia - p_ac * math.log(p_ac)
        end
    end

    if probs[a] == nil then
        return politica_value(s, a)
    end

    for _, ac in ipairs(lista_acoes) do
        local p_ac = probs[ac]
        local grad_pg = ((ac == a) and (1 - p_ac) or (-p_ac)) * inv_temp
        local delta = passo * grad_pg

        if beta_entropia and beta_entropia ~= 0 then
            local grad_h = -p_ac * (math.log(p_ac) + entropia) * inv_temp
            delta = delta + (alpha_entropia or 1) * beta_entropia * grad_h
        end

        local atual = politica_value(s, ac)
        set_politica_value(s, ac, atual * decay + delta)
    end

    return politica_value(s, a)
end

local function atualizar_aprendizado(pend, reward, proximo, lista_prox, terminal)
    if not pend or not pend.estado or not pend.acao then
        return
    end
    local s, a = pend.estado, pend.acao
    local antigo = qvalue(s, a)
    local max_futuro = 0

    if not terminal and lista_prox and #lista_prox > 0 then
        max_futuro = -math.huge
        for _, ac in ipairs(lista_prox) do
            max_futuro = math.max(max_futuro, qvalue(proximo, ac))
        end
    end

    local modo = CFG.algoritmo
    if modo == "Q_LEARNING" then
        -- Q-Learning classico off-policy (sem piso artificial em 0)
        local alvo = reward + CFG.gamma * max_futuro
        local novo = set_qvalue(s, a, antigo + CFG.alpha * (alvo - antigo))
        registrar_q_update("Q", s, a, reward, antigo, novo)
    elseif modo == "DQN" then
        -- DQN tabular: Experience Replay + Target Table (sincronizada a cada 15 updates)
        dqn_replay[#dqn_replay + 1] = {
            s = s,
            a = a,
            r = reward,
            prox = proximo,
            lista = lista_prox,
            term = terminal and true or false
        }
        if #dqn_replay > 200 then
            table.remove(dqn_replay, 1)
        end

        local max_target = 0
        if not terminal and lista_prox and #lista_prox > 0 then
            max_target = -math.huge
            for _, ac in ipairs(lista_prox) do
                max_target = math.max(max_target, qtarget_value(proximo, ac))
            end
        end
        local alvo = reward + CFG.gamma * max_target
        local novo = set_qvalue(s, a, antigo + CFG.alpha * (alvo - antigo))
        registrar_q_update("Q", s, a, reward, antigo, novo)

        -- Mini-batch replay (4 transicoes aleatorias do historico)
        local amostras = math.min(4, #dqn_replay)
        for _ = 1, amostras do
            local exp = dqn_replay[math.random(#dqn_replay)]
            local max_t = 0
            if not exp.term and exp.lista and #exp.lista > 0 then
                max_t = -math.huge
                for _, ac in ipairs(exp.lista) do
                    max_t = math.max(max_t, qtarget_value(exp.prox, ac))
                end
            end
            local q_old = qvalue(exp.s, exp.a)
            local alvo_exp = exp.r + CFG.gamma * max_t
            set_qvalue(exp.s, exp.a, q_old + (CFG.alpha * 0.5) * (alvo_exp - q_old))
        end

        dqn_steps = dqn_steps + 1
        if dqn_steps % 15 == 0 then
            sincronizar_q_target()
        end
    elseif modo == "SARSA" then
        -- Expected SARSA: media ponderada das acoes futuras conforme epsilon_atual
        local esperado = 0
        if not terminal and lista_prox and #lista_prox > 0 then
            local n = #lista_prox
            local peso_expl = epsilon_atual / n
            local melhores = 0
            for _, ac in ipairs(lista_prox) do
                if qvalue(proximo, ac) == max_futuro then
                    melhores = melhores + 1
                end
            end
            local peso_greedy = (1 - epsilon_atual) / math.max(1, melhores)
            for _, ac in ipairs(lista_prox) do
                local v_ac = qvalue(proximo, ac)
                local prob_ac = peso_expl + ((v_ac == max_futuro) and peso_greedy or 0)
                esperado = esperado + prob_ac * v_ac
            end
        end
        local alvo = reward + CFG.gamma * esperado
        local novo = set_qvalue(s, a, antigo + CFG.alpha * (alvo - antigo))
        registrar_q_update("Q", s, a, reward, antigo, novo)
    elseif modo == "TD_LEARNING" then
        -- TD(0) guiado pelo valor de estado V(s) (salva v_prox antes de alterar V[s])
        local v_s = valor_estado(s)
        local v_prox = terminal and 0 or valor_estado(proximo)
        local alvo_v = reward + CFG.gamma * v_prox
        set_valor_estado(s, v_s + CFG.alpha * (alvo_v - v_s))
        local novo = set_qvalue(s, a, antigo + CFG.alpha * (alvo_v - antigo))
        registrar_q_update("Q", s, a, reward, antigo, novo)
    elseif modo == "MONTE_CARLO" then
        -- Monte Carlo por episodio/horizonte
        trajetoria[#trajetoria + 1] = {estado = s, acao = a, reward = reward}
        if terminal or #trajetoria >= CFG.horizonte_mc then
            atualizar_mc()
        end
    elseif modo == "REINFORCE" then
        -- Policy Gradient online (Actor-Critic TD(0)) com gradiente softmax completo
        local baseline = valor_estado(s)
        local v_prox = terminal and 0 or valor_estado(proximo)
        local vantagem = reward + CFG.gamma * v_prox - baseline
        local p_antigo = politica_value(s, a)

        local p_novo = atualizar_politica_softmax(
            s, a, pend.lista_acoes, CFG.alpha * vantagem, 0.999
        )

        set_valor_estado(s, baseline + CFG.lambda_critic * vantagem)
        registrar_q_update("POLICY", s, a, reward, p_antigo, p_novo)
    elseif modo == "PPO" then
        -- PPO tabular: interrompe o passo quando o ratio cruza o clip na direcao da vantagem
        local p_old = math.max(1e-6, pend.prob_old or 0.1)
        local v_s = valor_estado(s)
        local v_prox = terminal and 0 or valor_estado(proximo)
        local advantage = reward + CFG.gamma * v_prox - v_s
        local p_antigo = politica_value(s, a)
        local p_novo = p_antigo

        for _ = 1, 3 do
            local p_new = math.max(1e-6, probabilidade(s, a, pend.lista_acoes))
            local ratio = p_new / p_old

            local excedeu_cima = (advantage > 0 and ratio >= 1 + CFG.clip_ppo)
            local excedeu_baixo = (advantage < 0 and ratio <= 1 - CFG.clip_ppo)
            if excedeu_cima or excedeu_baixo then
                break
            end

            p_novo = atualizar_politica_softmax(
                s, a, pend.lista_acoes, (CFG.alpha * 0.5) * ratio * advantage, 0.9995
            )
        end

        set_valor_estado(s, v_s + CFG.lambda_critic * advantage)
        registrar_q_update("POLICY", s, a, reward, p_antigo, p_novo)
    elseif modo == "TRPO" then
        -- Aproximacao tabular com passo limitado por kl_trpo_max (sem divisao extra por p)
        local v_s = valor_estado(s)
        local v_prox = terminal and 0 or valor_estado(proximo)
        local vantagem = reward + CFG.gamma * v_prox - v_s
        local passo_kl = math.min(CFG.alpha, math.sqrt(CFG.kl_trpo_max) / (1 + math.abs(vantagem)))
        local p_antigo = politica_value(s, a)

        local p_novo = atualizar_politica_softmax(
            s, a, pend.lista_acoes, passo_kl * vantagem, 0.999
        )

        set_valor_estado(s, v_s + CFG.lambda_critic * vantagem)
        registrar_q_update("POLICY", s, a, reward, p_antigo, p_novo)
    elseif modo == "A3C" then
        -- Actor-Critic com gradiente exato de regularizacao de entropia (mantem mix-ups vivos)
        local v_s = valor_estado(s)
        local v_prox = terminal and 0 or valor_estado(proximo)
        local vantagem = reward + CFG.gamma * v_prox - v_s
        local p_antigo = politica_value(s, a)

        local p_novo = atualizar_politica_softmax(
            s, a, pend.lista_acoes, CFG.alpha * vantagem, 0.999, 0.01, CFG.alpha
        )

        set_valor_estado(s, v_s + CFG.lambda_critic * vantagem)
        registrar_q_update("POLICY", s, a, reward, p_antigo, p_novo)
    elseif modo == "DDPG" then
        -- Actor-Critic discreto com Target Critic via Polyak averaging (tau = 0.05)
        local tau = 0.05
        local v_s = valor_estado(s)
        local v_prox_t = terminal and 0 or vtarget_value(proximo)
        local alvo_v = reward + CFG.gamma * v_prox_t
        local vantagem = alvo_v - v_s
        local p_antigo = politica_value(s, a)

        local p_novo = atualizar_politica_softmax(
            s, a, pend.lista_acoes, CFG.alpha * vantagem, 0.999
        )

        local v_novo = set_valor_estado(s, v_s + CFG.lambda_critic * vantagem)
        set_vtarget_value(s, (1 - tau) * vtarget_value(s) + tau * v_novo)
        registrar_q_update("POLICY", s, a, reward, p_antigo, p_novo)
    end
end

acoes_para = function(ctx)
    if ctx == "perto" then
        return {"chute_baixo", "soco_forte", "agachar", "recuar", "pulinho", "rolar", "esperar"}
    elseif ctx == "longe" then
        return {"andar", "correr", "esperar", "recuar", "meia_lua", "pulo"}
    elseif ctx == "aereo" then
        return {"defender_pe", "soco_forte", "meia_lua", "rolar", "recuar"}
    end
    return {"andar", "recuar", "pulinho", "correr", "esperar", "agachar", "meia_lua", "rolar"}
end

local function P(d, b, n)
    return {d = d or {}, b = b or {}, n = n}
end

local function construir_acao(nome)
    if nome == "andar" then
        return {P({"F"}, {}, math.random(8, 18))}
    elseif nome == "recuar" then
        return {P({"T"}, {}, math.random(8, 16))}
    elseif nome == "esperar" then
        return {P({}, {}, math.random(6, 12))}
    elseif nome == "agachar" or nome == "defesa" then
        return {P({"Dn", "T"}, {}, math.random(10, 18))}
    elseif nome == "defender_pe" then
        return {P({"T"}, {}, math.random(12, 20))}
    elseif nome == "correr" then
        return {P({"F"}, {}, 3), P({}, {}, 3), P({"F"}, {}, math.random(8, 16))}
    elseif nome == "pulinho" then
        return {P({"U", "F"}, {}, 2), P({}, {}, 10), P({}, {"D"}, 2), P({}, {}, 10)}
    elseif nome == "pulo" then
        return {P({"U", "F"}, {}, 8), P({}, {}, 14), P({}, {"C"}, 2), P({}, {}, 16)}
    elseif nome == "chute_baixo" then
        return {P({"Dn"}, {}, 2), P({"Dn"}, {"B"}, 3), P({"Dn"}, {}, 7)}
    elseif nome == "soco_forte" then
        return {P({}, {"C"}, 3), P({}, {}, math.random(10, 16))}
    elseif nome == "rolar" then
        return {P({"F"}, {"A", "B"}, 3), P({}, {}, 16)}
    elseif nome == "meia_lua" then
        return {P({"Dn"}, {}, 2), P({"Dn", "F"}, {}, 2), P({"F"}, {}, 2), P({"F"}, {"A"}, 3), P({}, {}, 16)}
    end
    return {P({}, {}, 8)}
end

local function duracao(seq)
    local n = 0
    for _, item in ipairs(seq) do
        n = n + item.n
    end
    return n
end

local function salvar()
    local f, err = io.open(CFG.persistencia, "w")
    if not f then
        ultimo_save = "erro: " .. tostring(err)
        return false
    end
    f:write("KOF98_AI_V4\n")
    f:write(
        string.format(
            "PROFILE\t%.6f\t%.6f\t%.6f\t%.6f\t%d\n",
            perfil.salto,
            perfil.ataque,
            perfil.avanco,
            perfil.recuo,
            perfil.observacoes
        )
    )
    for s, actions in pairs(Q) do
        for a, v in pairs(actions) do
            f:write(string.format("Q\t%s\t%s\t%.6f\n", s, a, v))
        end
    end
    for s, v in pairs(V) do
        f:write(string.format("V\t%s\t%.6f\n", s, v))
    end
    for s, actions in pairs(POLICY) do
        for a, v in pairs(actions) do
            f:write(string.format("P\t%s\t%s\t%.6f\n", s, a, v))
        end
    end
    f:close()
    flush_q_updates_log(true)
    ultimo_save = "salvo"
    return true
end

local function carregar()
    local f = io.open(CFG.persistencia, "r")
    if not f then
        ultimo_save = "memoria nova"
        return
    end
    local primeira = f:read("*l")
    if primeira ~= "KOF98_AI_V4" and primeira ~= "KOF98_AI_V2" then
        f:close()
        ultimo_save = "arquivo invalido"
        return
    end
    for linha in f:lines() do
        local tag = linha:match("^([^\t]+)")
        if tag == "PROFILE" then
            local s, a, av, r, n =
                linha:match("^PROFILE\t([%+%-%.%deE]+)\t([%+%-%.%deE]+)\t([%+%-%.%deE]+)\t([%+%-%.%deE]+)\t(%d+)$")
            if s then
                perfil.salto = tonumber(s) or perfil.salto
                perfil.ataque = tonumber(a) or perfil.ataque
                perfil.avanco = tonumber(av) or perfil.avanco
                perfil.recuo = tonumber(r) or perfil.recuo
                perfil.observacoes = tonumber(n) or perfil.observacoes
            end
        elseif tag == "Q" then
            local s, a, v = linha:match("^Q\t([^\t]+)\t([^\t]+)\t([%+%-%.%deE]+)$")
            if s and a and v then
                set_qvalue(s, a, tonumber(v) or 0)
            end
        elseif tag == "V" then
            local s, v = linha:match("^V\t([^\t]+)\t([%+%-%.%deE]+)$")
            if s and v then
                set_valor_estado(s, tonumber(v) or 0)
            end
        elseif tag == "P" then
            local s, a, v = linha:match("^P\t([^\t]+)\t([^\t]+)\t([%+%-%.%deE]+)$")
            if s and a and v then
                set_politica_value(s, a, tonumber(v) or 0)
            end
        end
    end
    f:close()
    sincronizar_q_target()
    ultimo_save = "carregado"
end

local function resetar_aprendizado()
    Q, V, POLICY, trajetoria = {}, {}, {}, {}
    Q_TARGET, V_TARGET, dqn_replay, dqn_steps = {}, {}, {}, 0
    perfil = {
        saltos = 0,
        ataques = 0,
        avancos = 0,
        recuos = 0,
        observacoes = 0,
        salto = 0.20,
        ataque = 0.35,
        avanco = 0.30,
        recuo = 0.20
    }
    epsilon_atual = CFG.epsilon
    total_aprendizados = 0
    ultimo_status = "resetado"
    if CFG.limpar_log_no_reset then
        buffer_q_updates = {}
        total_q_updates = 0
        local fh = io.open(CFG.arquivo_q_updates, "w")
        if fh then
            fh:write("UPDATE\tFRAME\tALGORITMO\tTIPO\tESTADO\tACAO\tREWARD\tANTIGO\tNOVO\tDELTA\n")
            fh:close()
        end
        log_header_verificado = true
    else
        flush_q_updates_log(true)
        local f = io.open(CFG.arquivo_q_updates, "a")
        if f then
            f:write(string.format("# RESET frame=%d\n", frame))
            f:close()
        end
    end
    salvar()
end

local function aplicar_recompensa(o)
    if not pendente then
        return
    end
    -- Verifica se o round ainda esta ativo (HP nao resetou para cima)
    if o.hp1 <= pendente.hp1 and o.hp2 <= pendente.hp2 then
        local dano_causado = pendente.hp1 - o.hp1
        local dano_sofrido = pendente.hp2 - o.hp2
        local reward = dano_causado * CFG.recompensa_ataque - dano_sofrido * CFG.penalidade_dano
        -- Recompensa por defesa bem-sucedida
        if pendente.foi_defesa and dano_sofrido == 0 and atacou_na_janela then
            reward = reward + CFG.recompensa_defesa
        elseif dano_causado == 0 and dano_sofrido == 0 then
            reward = reward + CFG.penalidade_inacao
        end
        reward = clamp(reward, -CFG.recompensa_max, CFG.recompensa_max)
        local proximo = chave_estado(o)
        local lista_prox = acoes_para(contexto(o))
        local terminal = (o.hp1 <= 0 or o.hp2 <= 0)
        atualizar_aprendizado(pendente, reward, proximo, lista_prox, terminal)
        ultimo_reward = reward
        total_aprendizados = total_aprendizados + 1
        epsilon_atual = math.max(CFG.epsilon_min, epsilon_atual * CFG.epsilon_decay)
        ultimo_status = string.format("%s -> %+.2f", pendente.acao, reward)
        if total_aprendizados % CFG.salvar_a_cada == 0 then
            salvar()
        end
    else
        if CFG.algoritmo == "MONTE_CARLO" and #trajetoria > 0 then
            atualizar_mc()
        end
        ultimo_status = "round reiniciado"
    end
    pendente = nil
    atacou_na_janela = false
end

local function iniciar_defesa(o, aereo, minf, maxf)
    local nome_def = aereo and "defender_pe" or "agachar"
    local dur = math.random(minf, maxf)
    local direcao = aereo and {"T"} or ((math.random() < 0.80) and {"Dn", "T"} or {"T"})
    defendendo = true
    acao_atual = nome_def
    fila = {P(direcao, {}, dur)}
    passo = nil
    restante = 0
    -- Corrige o bug da V3: substitui o pendente antigo para nao corromper a Q-table
    local ctx = contexto(o)
    local s = chave_estado(o)
    local lista = garantir_acao_na_lista(acoes_para(ctx), nome_def)
    pendente = {
        estado = s,
        acao = nome_def,
        lista_acoes = lista,
        prob_old = probabilidade(s, nome_def, lista),
        hp1 = o.hp1,
        hp2 = o.hp2,
        foi_defesa = true,
        avaliar_em = frame + dur + CFG.janela_aval
    }
end

local function decidir(o)
    contexto_atual = contexto(o)
    atraso = modo_treino and 0 or math.random(CFG.reacao_min, CFG.reacao_max)
    local s = chave_estado(o)
    local lista = acoes_para(contexto_atual)
    if not modo_treino and math.random() < CFG.chance_erro then
        local lista_err = garantir_acao_na_lista(lista, "esperar")
        politica_value(s, "esperar")
        return "esperar", construir_acao("esperar"), s, lista_err, probabilidade(s, "esperar", lista_err)
    end
    local nome, prob = escolher_proxima(s, lista)
    return nome, construir_acao(nome), s, lista, prob
end

local function aplicar_controle(player_prefix, o, p_passo)
    local frente, tras = "Right", "Left"
    if player_prefix == "P2 " and o.x1 < o.x2 then
        frente, tras = "Left", "Right"
    elseif player_prefix == "P1 " and o.x2 < o.x1 then
        frente, tras = "Left", "Right"
    end
    local mapa = {F = frente, T = tras, U = "Up", Dn = "Down"}
    local saida = {}
    for _, nome in ipairs({"Up", "Down", "Left", "Right"}) do
        saida[player_prefix .. nome] = false
    end
    for _, nome in pairs(BOTAO) do
        saida[player_prefix .. nome] = false
    end
    if p_passo then
        for _, d in ipairs(p_passo.d) do
            saida[player_prefix .. mapa[d]] = true
        end
        for _, b in ipairs(p_passo.b) do
            saida[player_prefix .. BOTAO[b]] = true
        end
    end
    joypad.set(saida)
end

local function executar_passo_p2(o)
    if restante <= 0 then
        if #fila == 0 then
            passo = nil
            return false
        end
        passo = table.remove(fila, 1)
        restante = passo.n
    end
    aplicar_controle("P2 ", o, passo)
    restante = restante - 1
    return true
end

-- Sparring partner automatico para P1 no Modo Treino
local function executar_selfplay_p1(o)
    if restante_p1 <= 0 then
        if #fila_p1 == 0 then
            local o_espelho = {
                x1 = o.x2,
                y1 = o.y2,
                x2 = o.x1,
                y2 = o.y1,
                hp1 = o.hp2,
                hp2 = o.hp1,
                apertou_botao = false
            }
            local lista = acoes_para(contexto(o_espelho))
            local acao_p1 = escolher_proxima(chave_estado(o_espelho), lista)
            fila_p1 = construir_acao(acao_p1)
        end
        passo_p1 = table.remove(fila_p1, 1)
        restante_p1 = passo_p1.n
    end
    aplicar_controle("P1 ", o, passo_p1)
    restante_p1 = restante_p1 - 1
end

local function reiniciar_runtime()
    historico = {}
    frame = 0
    ultimo_tempo_ko = 0
    ultimo_ataque_p1 = false
    ultimo_aereo_p1 = false
    fila, passo, restante = {}, nil, 0
    fila_p1, passo_p1, restante_p1 = {}, nil, 0
    pendente = nil
    defendendo = false
    atacou_na_janela = false
    aplicar_controle("P2 ", {x1 = 0, x2 = 100}, nil)
end

local function tick()
    if not ligado then
        return
    end
    frame = frame + 1
    local atual = observar()
    -- Auto-Reset no Modo Treino quando alguem chega a 0 de HP
    if modo_treino and (atual.hp1 <= 0 or atual.hp2 <= 0) then
        if frame - ultimo_tempo_ko > 30 then
            ultimo_tempo_ko = frame
            if pendente then
                aplicar_recompensa(atual)
            end
            salvar()
            pcall(
                function()
                    savestate.load(CFG.slot_treino)
                end
            )
            return
        end
    end
    if modo_treino then
        executar_selfplay_p1(atual)
    end
    local anterior = historico[frame - 1]
    atualizar_perfil(atual, anterior and distancia(anterior) or nil)
    historico[frame] = atual
    historico[frame - CFG.reacao_max - 5] = nil
    local alvo = math.max(1, frame - atraso)
    local percebido = historico[alvo] or atual
    local p1_aereo = math.abs(percebido.y1) > CFG.altura_pulo
    local novo_ataque = percebido.apertou_botao and not ultimo_ataque_p1
    local novo_pulo = p1_aereo and not ultimo_aereo_p1
    ultimo_ataque_p1 = percebido.apertou_botao
    ultimo_aereo_p1 = p1_aereo
    if percebido.apertou_botao then
        atacou_na_janela = true
    end
    -- Defesa reativa (apenas quando nao esta executando golpe ofensivo)
    local pode_interromper =
        (acao_atual == "andar" or acao_atual == "esperar" or acao_atual == "recuar" or acao_atual == "agachar" or
        defendendo)
    if novo_ataque and distancia(percebido) < CFG.longe and pode_interromper then
        if defendendo then
            if math.random() < CFG.chance_manter_defesa then
                iniciar_defesa(atual, p1_aereo, 12, 18)
            end
        elseif math.random() < CFG.chance_defesa then
            iniciar_defesa(atual, p1_aereo, 14, 22)
        end
    elseif novo_pulo and distancia(percebido) < CFG.longe + 30 and pode_interromper and not defendendo then
        fila, passo, restante = {}, nil, 0
        pendente = nil
    end
    if pendente and frame >= pendente.avaliar_em then
        aplicar_recompensa(atual)
    end
    if pendente then
        if not executar_passo_p2(percebido) then
            aplicar_controle("P2 ", percebido, nil)
        end
        return
    end
    if not passo and #fila == 0 then
        defendendo = false
        local nome, seq, s, lista, prob = decidir(percebido)
        acao_atual = nome
        fila = seq
        pendente = {
            estado = s,
            acao = nome,
            lista_acoes = lista,
            prob_old = prob,
            hp1 = atual.hp1,
            hp2 = atual.hp2,
            foi_defesa = (nome == "agachar" or nome == "defender_pe"),
            avaliar_em = frame + duracao(seq) + CFG.janela_aval
        }
    end
    executar_passo_p2(percebido)
end

-- Scanner para diagnosticar enderecos de HP caso use ROM hack
local function escanear_ram_hp()
    print("=== SCANNER DE HP KOF 98 ===")
    print(
        string.format(
            "Padrao (0x108239 / 0x108439): Dano P1=%d (HP=%d) | Dano P2=%d (HP=%d)",
            safe_read_byte(0x108239),
            ler_hp_real(P1),
            safe_read_byte(0x108439),
            ler_hp_real(P2)
        )
    )
    print(
        string.format(
            "Antigo V1 (0x10823E / 0x10843E - Stun): P1=%d | P2=%d",
            safe_read_byte(0x10823E),
            safe_read_byte(0x10843E)
        )
    )
    ultimo_status = "scan impresso no console Lua"
end

carregar()

input.registerhotkey(
    1,
    function()
        ligado = not ligado
        reiniciar_runtime()
        ultimo_status = ligado and "BOT ON" or "BOT OFF"
    end
)

input.registerhotkey(
    2,
    function()
        resetar_aprendizado()
    end
)

input.registerhotkey(
    3,
    function()
        salvar()
    end
)

local ORDEM_ALGORITMOS = {
    "PPO",
    "Q_LEARNING",
    "SARSA",
    "DQN",
    "REINFORCE",
    "TRPO",
    "A3C",
    "DDPG",
    "MONTE_CARLO",
    "TD_LEARNING"
}

input.registerhotkey(
    4,
    function()
        local atual = 1
        for i, nome in ipairs(ORDEM_ALGORITMOS) do
            if nome == CFG.algoritmo then
                atual = i
                break
            end
        end
        CFG.algoritmo = ORDEM_ALGORITMOS[(atual % #ORDEM_ALGORITMOS) + 1]
        reiniciar_runtime()
        ultimo_status = "algo: " .. CFG.algoritmo
    end
)

input.registerhotkey(
    5,
    function()
        modo_treino = not modo_treino
        reiniciar_runtime()
        if modo_treino then
            pcall(
                function()
                    savestate.save(CFG.slot_treino)
                end
            )
            ultimo_status = "TREINO ON (Slot 1 salvo)"
        else
            ultimo_status = "TREINO OFF (Modo Humano)"
        end
    end
)

input.registerhotkey(
    6,
    function()
        escanear_ram_hp()
    end
)

savestate.registerload(
    function()
        reiniciar_runtime()
        ultimo_status = "savestate carregado"
    end
)

pcall(
    function()
        if emu.registerexit then
            emu.registerexit(
                function()
                    flush_q_updates_log(true)
                end
            )
        end
    end
)

emu.registerbefore(tick)

if CFG.mostrar_hud then
    gui.register(
        function()
            local obs = observar()
            gui.text(
                8,
                24,
                string.format(
                    "KOF98 AI V4 | %s | %s %s",
                    ligado and "ON" or "OFF",
                    CFG.algoritmo,
                    modo_treino and "[TREINO]" or ""
                )
            )
            gui.text(8, 36, string.format("HP P1:%d | HP P2:%d | DIST:%d", obs.hp1, obs.hp2, distancia(obs)))
            gui.text(8, 48, string.format("CTX:%s | ACAO:%s | EPS:%.3f", contexto_atual, acao_atual, epsilon_atual))
            gui.text(
                8,
                60,
                string.format("UPDATES:%d | LAST REW:%+.2f | %s", total_aprendizados, ultimo_reward, ultimo_save)
            )
            gui.text(8, 72, "STATUS: " .. tostring(ultimo_status))
            gui.text(8, 84, "Keys: 1:Bot 2:Reset 3:Save 4:Algo 5:Treino 6:ScanHP")
        end
    )
end

print("KOF98 AI V4 carregada! HP corrigido para offset 0x139.")
