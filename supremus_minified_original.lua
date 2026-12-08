-- KOF98_AI_60.lua - 10 Algoritmos RL + Self-Play (FBNeo)
local P1, P2, OX, OY, OD, HP_MAX = 0x108100, 0x108300, 0x18, 0x20, 0x139, 103
local B, ALGOS = {A="Button A",B="Button B",C="Button C",D="Button D"}, {"PPO","Q_LEARNING","SARSA","DQN","REINFORCE","TRPO","A3C","DDPG","MONTE_CARLO","TD_LEARNING"}
local Q, V, POL, QT, VT, rep, traj, algo_i = {}, {}, {}, {}, {}, {}, {}, 1
local on, treino, frame, eps, last_r, ups, ko_f, dqn_s = true, false, 0, 0.18, 0, 0, 0, 0
local f2, p2, r2, f1, p1, r1, pend, act = {}, nil, 0, {}, nil, 0, nil, "esperar"
math.randomseed(os.time())
local function clamp(v, lo, hi) return v < lo and lo or (v > hi and hi or v) end
local function rw(a) local ok, v = pcall(memory.readwordsigned, a) return ok and v or 0 end
local function rb(a) local ok, v = pcall(memory.readbyte, a) return ok and v or 0 end
local function hp(b) local d = rb(b + OD) return d == 255 and 0 or clamp(HP_MAX - d, 0, HP_MAX) end
local function obs() return {x1=rw(P1+OX), y1=rw(P1+OY), x2=rw(P2+OX), y2=rw(P2+OY), hp1=hp(P1), hp2=hp(P2)} end
local function ctx(o) local d=math.abs(o.x1-o.x2); if (math.abs(o.y1)>8 or math.abs(o.y2)>8) and d<195 then return "aereo" end; return d<72 and "perto" or (d>155 and "longe" or "medio") end
local function state(o) local f=function(h) return h>=70 and "A" or (h>=35 and "M" or "B") end; return ctx(o)..":"..f(o.hp1)..":"..f(o.hp2) end
local AC = {perto={"chute","soco","agachar","recuar","pulinho","rolar"}, longe={"andar","correr","esperar","recuar","magia"}, aereo={"recuar","soco","magia","rolar"}, medio={"andar","recuar","pulinho","correr","agachar","magia","rolar"}}
local function P(d,b,n) return {d=d,b=b,n=n} end
local SEQ = {andar={P({"F"},{},12)}, recuar={P({"T"},{},12)}, agachar={P({"Dn","T"},{},14)}, esperar={P({},{},8)}, correr={P({"F"},{},3),P({},{},3),P({"F"},{},12)}, pulinho={P({"U","F"},{},2),P({},{},10),P({},{"D"},2),P({},{},10)}, chute={P({"Dn"},{},2),P({"Dn"},{"B"},3),P({"Dn"},{},7)}, soco={P({},{"C"},3),P({},{},12)}, rolar={P({"F"},{"A","B"},3),P({},{},15)}, magia={P({"Dn"},{},2),P({"Dn","F"},{},2),P({"F"},{"A"},3),P({},{},14)}}
local function build(n) local t={} for i,v in ipairs(SEQ[n] or SEQ.esperar) do t[i]=v end return t end
local function get2(T,s,a) T[s]=T[s] or {}; T[s][a]=T[s][a] or 0; return T[s][a] end
local function set2(T,s,a,v) T[s]=T[s] or {}; T[s][a]=clamp(v,-500,500); return T[s][a] end
local function is_pol(m) return m=="REINFORCE" or m=="TRPO" or m=="PPO" or m=="A3C" or m=="DDPG" end
local function prob(s, a, list)
    local mx, sum = -math.huge, 0; for _, k in ipairs(list) do mx = math.max(mx, get2(POL,s,k)/0.65) end
    for _, k in ipairs(list) do sum = sum + math.exp(clamp(get2(POL,s,k)/0.65 - mx, -40, 40)) end
    return sum > 0 and (math.exp(clamp(get2(POL,s,a)/0.65 - mx, -40, 40)) / sum) or (1/#list)
end
local function choose(s, list)
    if is_pol(ALGOS[algo_i]) then local r, acc = math.random(), 0; for _, a in ipairs(list) do local p=prob(s,a,list); acc=acc+p; if r<=acc then return a, p end end; return list[#list], prob(s,list[#list],list) end
    if math.random() < eps then return list[math.random(#list)], 1/#list end
    local best, c = -math.huge, {}; for _, a in ipairs(list) do local v=get2(Q,s,a); if v>best then best,c=v,{a} elseif v==best then c[#c+1]=a end end; return c[math.random(#c)], 1/#c
end
local function upd_sm(s, a, list, step, dec, beta)
    local pr, ent, inv = {}, 0, 1/0.65; for _, k in ipairs(list) do local p=math.max(1e-6,prob(s,k,list)); pr[k]=p; if beta then ent=ent-p*math.log(p) end end
    for _, k in ipairs(list) do set2(POL, s, k, get2(POL,s,k)*dec + step*((k==a and 1-pr[k] or -pr[k])*inv) + (beta and (0.15*beta*(-pr[k]*(math.log(pr[k])+ent)*inv)) or 0)) end
end
local function learn(o)
    if not pend or o.hp1 > pend.hp1 or o.hp2 > pend.hp2 then pend = nil; return end
    local r, s, a, ns, list, term, m = clamp((pend.hp1-o.hp1)*1.2-(pend.hp2-o.hp2),-35,35), pend.s, pend.a, state(o), AC[ctx(o)], (o.hp1<=0 or o.hp2<=0), ALGOS[algo_i]
    local q0, mf = get2(Q,s,a), term and 0 or -math.huge; if not term then for _, k in ipairs(list) do mf = math.max(mf, get2(Q,ns,k)) end end
    if m == "Q_LEARNING" then set2(Q, s, a, q0 + 0.15 * (r + 0.85 * mf - q0))
    elseif m == "SARSA" then local exp, bn = 0, 0; if not term then for _, k in ipairs(list) do if get2(Q,ns,k)==mf then bn=bn+1 end end; for _, k in ipairs(list) do local v=get2(Q,ns,k); exp=exp+(eps/#list+(v==mf and (1-eps)/bn or 0))*v end end; set2(Q,s,a,q0+0.15*(r+0.85*exp-q0))
    elseif m == "DQN" then rep[#rep+1]={s=s,a=a,r=r,ns=ns,l=list,t=term}; if #rep>200 then table.remove(rep,1) end; local mt=term and 0 or -math.huge; if not term then for _,k in ipairs(list) do mt=math.max(mt,get2(QT,ns,k)) end end; set2(Q,s,a,q0+0.15*(r+0.85*mt-q0))
        for _=1, math.min(4,#rep) do local e=rep[math.random(#rep)]; local em=e.t and 0 or -math.huge; if not e.t then for _,k in ipairs(e.l) do em=math.max(em,get2(QT,e.ns,k)) end end; local eq=get2(Q,e.s,e.a); set2(Q,e.s,e.a,eq+0.075*(e.r+0.85*em-eq)) end
        dqn_s = dqn_s + 1; if dqn_s % 15 == 0 then QT = {}; for st, acs in pairs(Q) do QT[st]={}; for ac, val in pairs(acs) do QT[st][ac]=val end end end
    elseif m == "TD_LEARNING" then local vs, vp = V[s] or 0, term and 0 or (V[ns] or 0); local tv = r + 0.85 * vp; V[s] = clamp(vs + 0.15*(tv-vs),-500,500); set2(Q,s,a,q0+0.15*(tv-q0))
    elseif m == "MONTE_CARLO" then traj[#traj+1]={s=s,a=a,r=r}; if term or #traj>=20 then local G=0; for i=#traj,1,-1 do local t=traj[i]; G=t.r+0.85*G; local oq=get2(Q,t.s,t.a); set2(Q,t.s,t.a,oq+0.15*(G-oq)) end; traj={} end
    elseif is_pol(m) then local vs, vp = V[s] or 0, term and 0 or (m=="DDPG" and (VT[ns] or V[ns] or 0) or (V[ns] or 0)); local adv = r + 0.85 * vp - vs
        if m == "PPO" then for _=1,3 do local rat=math.max(1e-6,prob(s,a,pend.l))/math.max(1e-6,pend.p); if (adv>0 and rat>=1.2) or (adv<0 and rat<=0.8) then break end; upd_sm(s,a,pend.l,0.075*rat*adv,0.9995) end
        elseif m == "TRPO" then upd_sm(s, a, pend.l, math.min(0.15, math.sqrt(0.015)/(1+math.abs(adv))) * adv, 0.999)
        elseif m == "A3C" then upd_sm(s, a, pend.l, 0.15 * adv, 0.999, 0.01) else upd_sm(s, a, pend.l, 0.15 * adv, 0.999) end
        V[s] = clamp(vs + 0.12 * adv, -500, 500); if m == "DDPG" then VT[s] = 0.95*(VT[s] or vs) + 0.05*V[s] end end
    last_r, ups, eps, pend = r, ups + 1, math.max(0.04, eps * 0.9995), nil
end
local function pad(pref, o, p) local f, t = "Right", "Left"; if (pref=="P2 " and o.x1<o.x2) or (pref=="P1 " and o.x2<o.x1) then f,t="Left","Right" end; local m, out = {F=f,T=t,U="Up",Dn="Down"}, {}; for _,k in ipairs({"Up","Down","Left","Right"}) do out[pref..k]=false end; for _,k in pairs(B) do out[pref..k]=false end; if p then for _,d in ipairs(p.d) do out[pref..m[d]]=true end; for _,b in ipairs(p.b) do out[pref..B[b]]=true end end; joypad.set(out) end
emu.registerbefore(function() if not on then return end; frame = frame + 1; local o = obs(); if treino and (o.hp1<=0 or o.hp2<=0) and frame-ko_f>30 then ko_f=frame; learn(o); pcall(savestate.load,1); return end
    if treino then if r1<=0 then if #f1==0 then local eo={x1=o.x2,y1=o.y2,x2=o.x1,y2=o.y1,hp1=o.hp2,hp2=o.hp1}; f1=build((choose(state(eo),AC[ctx(eo)]))) end; p1=table.remove(f1,1); r1=p1.n end; pad("P1 ",o,p1); r1=r1-1 end
    if pend and frame >= pend.fim then learn(o) end; if r2<=0 then if #f2==0 then local s,l=state(o),AC[ctx(o)]; local a,pr=choose(s,l); act=a; f2=build(a); local dur=0; for _,it in ipairs(f2) do dur=dur+it.n end; pend={s=s,a=a,l=l,p=pr,hp1=o.hp1,hp2=o.hp2,fim=frame+dur+12} end; p2=table.remove(f2,1); r2=p2.n end; pad("P2 ",o,p2); r2=r2-1 end)
input.registerhotkey(1, function() on = not on end);
input.registerhotkey(2, function() algo_i = (algo_i % #ALGOS) + 1; pend = nil end); input.registerhotkey(4, function() treino = not treino; if treino then pcall(savestate.save, 1) end end)
input.registerhotkey(3, function() Q,V,POL,QT,VT,rep,traj,ups,eps={},{},{},{},{},{},{},0,0.18 end)
gui.register(function() local o=obs(); gui.text(8,24,string.format("KOF98 60L | %s | %s %s | HP:%d/%d | %s | R:%+.1f | U:%d",on and "ON" or "OFF",ALGOS[algo_i],treino and "[T]" or "",o.hp1,o.hp2,act,last_r,ups)) end)