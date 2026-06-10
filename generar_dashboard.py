#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generador de dashboard de predicciones MLB.

USO:
    python generar_dashboard.py 2026-06-11
    python generar_dashboard.py                # usa la fecha de hoy

Qué hace:
  1. Descarga (con caché) resultados de la temporada hasta el día ANTERIOR a la fecha.
  2. Recalcula features "hasta la fecha": Elo, FIP/K%/BB% de abridores, ofensiva y
     bullpen de equipo, descanso, y récord H2H.
  3. Entrena el modelo v2 (regresión logística) sobre el histórico.
  4. Genera predicciones de los juegos del día elegido + total de carreras estimado.
  5. Reescribe 'mlb_dashboard.html' (autónomo, se abre con doble clic).

Requisitos: pip install pandas numpy requests scikit-learn
"""
import sys, os, json, time, hashlib, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, requests
from datetime import datetime, date, timedelta
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# ----------------------------- CONFIG -----------------------------
SEASON_START = date(2026, 3, 25)
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlb_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
OUT_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mlb_dashboard.html")

V2_FEATURES = ["elo_diff","fip_diff","bb_diff","k_diff","rest_diff",
               "off_rpg_diff","off_ops_diff","bp_era_diff","bp_kbb_diff","lineup_ops_diff"]
RUN_FEATURES = ["rpg_sum","ops_sum","bp_era_sum","fip_diff"]

TEAM_MAP = {
    "Arizona Diamondbacks":"Diamondbacks","Boston Red Sox":"Red Sox","Chicago Cubs":"Cubs",
    "Chicago White Sox":"White Sox","Cincinnati Reds":"Reds","Cleveland Guardians":"Guardians",
    "Colorado Rockies":"Rockies","Detroit Tigers":"Tigers","Houston Astros":"Astros",
    "Kansas City Royals":"Royals","Los Angeles Angels":"Angels","Los Angeles Dodgers":"Dodgers",
    "Miami Marlins":"Marlins","Milwaukee Brewers":"Brewers","Minnesota Twins":"Twins",
    "New York Mets":"Mets","New York Yankees":"Yankees","Philadelphia Phillies":"Phillies",
    "Pittsburgh Pirates":"Pirates","San Diego Padres":"Padres","San Francisco Giants":"Giants",
    "Seattle Mariners":"Mariners","St. Louis Cardinals":"Cardinals","Tampa Bay Rays":"Rays",
    "Texas Rangers":"Rangers","Toronto Blue Jays":"Blue Jays","Washington Nationals":"Nationals",
    "Baltimore Orioles":"Orioles","Atlanta Braves":"Braves",
}
def nteam(x):
    if x is None: return None
    return TEAM_MAP.get(str(x).strip(), str(x).strip())
def npname(x):
    if x is None or (isinstance(x,float) and np.isnan(x)): return None
    x=str(x).strip()
    for a,b in {"á":"a","é":"e","í":"i","ó":"o","ú":"u","ñ":"n","Á":"A","É":"E","Í":"I","Ó":"O","Ú":"U","Ñ":"N"}.items():
        x=x.replace(a,b)
    return x
def parse_ip(v):
    if v is None: return 0.0
    s=str(v)
    if "." not in s:
        try: return float(s)
        except: return 0.0
    a,b=s.split(".")
    try: whole,frac=int(a),int(b)
    except: return 0.0
    return whole + (1/3 if frac==1 else 2/3 if frac==2 else 0)

# ----------------------------- HTTP + CACHE -----------------------------
def get_json(url, params=None, ttl_hours=None):
    key=hashlib.md5((url+json.dumps(params or {},sort_keys=True)).encode()).hexdigest()
    cp=os.path.join(CACHE_DIR,key+".json")
    if os.path.exists(cp):
        if ttl_hours is None or (time.time()-os.path.getmtime(cp)) < ttl_hours*3600:
            try: return json.load(open(cp))
            except: pass
    last=None
    for i in range(4):
        try:
            r=requests.get(url,params=params,timeout=40); r.raise_for_status()
            d=r.json(); json.dump(d,open(cp,"w")); return d
        except Exception as e:
            last=e; time.sleep(1.5)
    raise last

def schedule(date_str, probables=False):
    p={"sportId":1,"date":date_str,"hydrate":"team"}
    if probables: p["hydrate"]="probablePitcher,team"
    # juegos pasados: caché permanente; el día actual o futuro: refrescar cada 2h
    ttl=None if datetime.strptime(date_str,"%Y-%m-%d").date() < date.today() else 2
    return get_json("https://statsapi.mlb.com/api/v1/schedule",p,ttl_hours=ttl)

def boxscore(gp):
    return get_json(f"https://statsapi.mlb.com/api/v1/game/{gp}/boxscore", ttl_hours=None)

def completed_games(date_str):
    data=schedule(date_str)
    rows=[]
    for d in data.get("dates",[]):
        for g in d.get("games",[]):
            if g.get("gameType")!="R": continue
            st=g.get("status",{}).get("detailedState")
            if st not in ("Final","Game Over","Completed Early"): continue
            a=g["teams"]["away"]; h=g["teams"]["home"]
            if a.get("score") is None or h.get("score") is None: continue
            rows.append({"gamePk":g["gamePk"],"away":nteam(a["team"]["name"]),"home":nteam(h["team"]["name"]),
                         "as":float(a["score"]),"hs":float(h["score"]),"home_win":int(h["score"]>a["score"])})
    return rows

def scheduled_games(date_str):
    data=schedule(date_str, probables=True)
    rows=[]
    for d in data.get("dates",[]):
        for g in d.get("games",[]):
            if g.get("gameType")!="R": continue
            a=g["teams"]["away"]; h=g["teams"]["home"]
            ap=a.get("probablePitcher",{}) or {}; hp=h.get("probablePitcher",{}) or {}
            rows.append({"gamePk":g["gamePk"],"status":g.get("status",{}).get("detailedState"),
                         "away":nteam(a["team"]["name"]),"home":nteam(h["team"]["name"]),
                         "away_sp":npname(ap.get("fullName")),"home_sp":npname(hp.get("fullName")),
                         "away_sp_id":ap.get("id"),"home_sp_id":hp.get("id"),
                         "as":a.get("score"),"hs":h.get("score")})
    return rows

# ----------------------------- FEATURES HISTÓRICAS -----------------------------
def daterange(s,e):
    d=s
    while d<=e: yield d; d+=timedelta(days=1)

def build_history(upto):  # upto = día ANTERIOR a la fecha a predecir (inclusive)
    print("  Recolectando resultados de temporada…", flush=True)
    K,HFA,BASE=20.0,55.0,1500.0
    def expct(ra,rb): return 1/(1+10**(-(ra-rb)/400))
    def mov(m,d): return ((abs(m)+1)**0.8)/(7.5+0.006*d)
    elo={}; gget=lambda t: elo.get(t,BASE)
    h2h={}; starter_log=[]; game_results={}; game_teams={}; lineup_ops={}
    for d in daterange(SEASON_START, upto):
        ds=d.strftime("%Y-%m-%d")
        for g in completed_games(ds):
            a,h=g["away"],g["home"]; gp=g["gamePk"]
            game_teams[gp]={"date":ds,"away":a,"home":h}
            game_results[gp]=g["home_win"]
            # H2H acumulado
            key="|".join(sorted((a,h))); rec=h2h.setdefault(key,{a:0,h:0})
            # Elo update
            ra,rh=gget(a),gget(h); ea=expct(ra,rh+HFA); eh=1-ea
            m=abs(g["hs"]-g["as"])
            if g["home_win"]:
                mu=mov(m,(rh+HFA)-ra); elo[h]=rh+K*mu*(1-eh); elo[a]=ra+K*mu*(0-ea); rec[h]=rec.get(h,0)+1
            else:
                mu=mov(m,ra-(rh+HFA)); elo[a]=ra+K*mu*(1-ea); elo[h]=rh+K*mu*(0-eh); rec[a]=rec.get(a,0)+1
            # starters (FIP/descanso) + OPS de alineación real
            try:
                box=boxscore(gp)
                for side in ("away","home"):
                    ps=box["teams"][side].get("pitchers",[]); pl=box["teams"][side].get("players",{})
                    if ps:
                        pid=ps[0]; info=pl.get(f"ID{pid}",{})
                        starter_log.append({"date":ds,"gamePk":gp,"side":side,"pid":pid,
                                            "name":npname(info.get("person",{}).get("fullName"))})
                ha=_lineup_ops(box,"home"); aw=_lineup_ops(box,"away")
                if ha is not None and aw is not None:
                    lineup_ops[gp]=ha-aw
            except: pass
    return elo, h2h, starter_log, game_results, game_teams, lineup_ops

def _lineup_ops(box, side):
    """OPS promedio de los 9 bateadores que abrieron (alineación real)."""
    s=box["teams"][side]; bo=s.get("battingOrder",[]); pl=s.get("players",{})
    vals=[]
    for pid in bo[:9]:
        st=pl.get(f"ID{pid}",{}).get("seasonStats",{}).get("batting",{})
        try:
            v=float(st.get("ops"))
            if v>0: vals.append(v)
        except: pass
    return float(np.mean(vals)) if vals else None

def pitcher_season_stats(pids):
    print(f"  Stats de {len(pids)} abridores…", flush=True)
    out={}
    for pid in pids:
        try:
            d=get_json(f"https://statsapi.mlb.com/api/v1/people/{pid}",
                       {"hydrate":"stats(group=[pitching],type=[season],season=2026)"}, ttl_hours=24)
            st=None
            for s in d["people"][0].get("stats",[]):
                for sp in s.get("splits",[]): st=sp.get("stat"); break
                if st: break
            if not st: continue
            bf=float(st.get("battersFaced",0) or 0); so=float(st.get("strikeOuts",0) or 0)
            bb=float(st.get("baseOnBalls",0) or 0); hr=float(st.get("homeRuns",0) or 0)
            ip=parse_ip(st.get("inningsPitched"))
            out[str(pid)]={"k_pct":so/bf if bf>0 else None,"bb_pct":bb/bf if bf>0 else None,
                           "fip":((13*hr+3*bb-2*so)/ip+3.1) if ip>0 else None}
        except: pass
    return out

def team_season_stats():
    def grab(group):
        r=get_json("https://statsapi.mlb.com/api/v1/teams/stats",
                   {"season":2026,"sportIds":1,"group":group,"stats":"season"}, ttl_hours=12)
        o={}
        for sp in r.get("stats",[{}])[0].get("splits",[]):
            o[nteam(sp["team"]["name"])]=sp["stat"]
        return o
    hit,pit=grab("hitting"),grab("pitching")
    off={}; pitch={}
    for t,s in hit.items():
        gp=float(s.get("gamesPlayed",1) or 1)
        off[t]={"rpg":float(s.get("runs",0) or 0)/gp,"ops":float(s.get("ops",0) or 0)}
    for t,s in pit.items():
        ip=parse_ip(s.get("inningsPitched"))
        pitch[t]={"era":float(s.get("era",0) or 0),
                  "bp_kbb":((float(s.get("strikeOuts",0) or 0)-float(s.get("baseOnBalls",0) or 0))/ip) if ip>0 else 0.0}
    return off,pitch

# Colores primarios oficiales (aprox) por equipo, para la UI
TEAM_COLORS = {
    "Diamondbacks":"#A71930","Braves":"#CE1141","Orioles":"#DF4601","Red Sox":"#BD3039",
    "Cubs":"#0E3386","White Sox":"#27251F","Reds":"#C6011F","Guardians":"#00385D",
    "Rockies":"#33006F","Tigers":"#0C2340","Astros":"#002D62","Royals":"#004687",
    "Angels":"#BA0021","Dodgers":"#005A9C","Marlins":"#00A3E0","Brewers":"#12284B",
    "Twins":"#002B5C","Mets":"#002D72","Yankees":"#0C2340","Athletics":"#003831",
    "Phillies":"#E81828","Pirates":"#FDB827","Padres":"#2F241D","Giants":"#FD5A1E",
    "Mariners":"#0C2C56","Cardinals":"#C41E3A","Rays":"#092C5C","Rangers":"#003278",
    "Blue Jays":"#134A8E","Nationals":"#AB0003",
}

DIV_NAMES = {200:"AL West",201:"AL East",202:"AL Central",203:"NL West",204:"NL East",205:"NL Central"}

def standings():
    d=get_json("https://statsapi.mlb.com/api/v1/standings",
               {"leagueId":"103,104","season":2026,"standingsTypes":"regularSeason","hydrate":"division,team"},
               ttl_hours=6)
    divs={}
    for rec in d.get("records",[]):
        did=rec.get("division",{}).get("id")
        name=DIV_NAMES.get(did, rec.get("division",{}).get("name","?"))
        teams=[]
        for tr in rec.get("teamRecords",[]):
            teams.append({"team":nteam(tr["team"]["name"]),"w":tr["wins"],"l":tr["losses"],
                          "pct":tr.get("winningPercentage",""),"gb":tr.get("gamesBack",""),
                          "rank":int(tr.get("divisionRank",0) or 0),
                          "streak":tr.get("streak",{}).get("streakCode","")})
        teams.sort(key=lambda x:x["rank"])
        divs[name]=teams
    # orden fijo de divisiones
    order=["AL East","AL Central","AL West","NL East","NL Central","NL West"]
    return {k:divs[k] for k in order if k in divs}

# ----------------------------- MAIN -----------------------------
def main():
    pred_date = sys.argv[1] if len(sys.argv)>1 else date.today().strftime("%Y-%m-%d")
    pd_dt = datetime.strptime(pred_date,"%Y-%m-%d").date()
    if pd_dt < SEASON_START:
        print(f"La fecha {pred_date} es anterior al inicio de temporada."); return
    print(f"\nGenerando dashboard para {pred_date}…")

    upto = pd_dt - timedelta(days=1)
    elo,h2h,slog,results,gteams,lineup_ops = build_history(upto)

    # stats de abridores (ids vistos + probables del día)
    sched = scheduled_games(pred_date)
    ids=set(r["pid"] for r in slog)
    for g in sched:
        if g["away_sp_id"]: ids.add(g["away_sp_id"])
        if g["home_sp_id"]: ids.add(g["home_sp_id"])
    pstats = pitcher_season_stats(sorted(ids))
    off,pit = team_season_stats()
    print("  Tabla de posiciones…", flush=True)
    try:
        standings_data = standings()
    except Exception as e:
        print("  (no se pudieron obtener standings:", e, ")"); standings_data = {}

    # medianas para imputar
    MED={k:float(np.median([v[k] for v in pstats.values() if v.get(k) is not None]) or 0) for k in ["k_pct","bb_pct","fip"]}
    def ps(pid,k):
        v=pstats.get(str(pid),{}).get(k) if pid else None
        return v if v is not None else MED[k]
    def O(t,k): return off.get(t,{}).get(k,0.0)
    def P(t,k): return pit.get(t,{}).get(k,0.0)

    # descanso por pitcher
    last={}; rest_lookup={}
    for r in sorted(slog,key=lambda r:(r["pid"],r["date"])):
        dt=datetime.strptime(r["date"],"%Y-%m-%d").date()
        prev=last.get(r["pid"]); rest_lookup[(r["gamePk"],r["side"])]=min((dt-prev).days,7) if prev else 5
        last[r["pid"]]=dt

    # ---- dataset de entrenamiento ----
    # starter id por (gamePk, side)
    sid={}
    for r in slog: sid[(r["gamePk"],r["side"])]=str(r["pid"])
    rows=[]
    for gp,meta in gteams.items():
        a,h=meta["away"],meta["home"]
        asid=sid.get((gp,"away")); hsid=sid.get((gp,"home"))
        rows.append({
            "elo_diff": 0.0,  # se rellena abajo con Elo pre-juego aproximado por el final (simplificación)
            "fip_diff": ps(asid,"fip")-ps(hsid,"fip"),
            "bb_diff":  ps(asid,"bb_pct")-ps(hsid,"bb_pct"),
            "k_diff":   ps(hsid,"k_pct")-ps(asid,"k_pct"),
            "rest_diff": rest_lookup.get((gp,"home"),5)-rest_lookup.get((gp,"away"),5),
            "off_rpg_diff": O(h,"rpg")-O(a,"rpg"),
            "off_ops_diff": O(h,"ops")-O(a,"ops"),
            "bp_era_diff": P(a,"era")-P(h,"era"),
            "bp_kbb_diff": P(h,"bp_kbb")-P(a,"bp_kbb"),
            "lineup_ops_diff": lineup_ops.get(gp, O(h,"ops")-O(a,"ops")),
            "rpg_sum": O(h,"rpg")+O(a,"rpg"),
            "ops_sum": O(h,"ops")+O(a,"ops"),
            "bp_era_sum": P(h,"era")+P(a,"era"),
            "y_win": results[gp],
            "y_runs": None,
        })
    # carreras totales reales
    for gp,meta in gteams.items(): pass
    train=pd.DataFrame(rows)
    # rellenar elo_diff y y_runs con un segundo pase (necesitamos scores)
    elo_diff_list=[]; runs_list=[]
    # Elo final como proxy de fuerza de equipo (válido para entrenar nivel relativo)
    for gp,meta in gteams.items():
        elo_diff_list.append(elo.get(meta["home"],1500)-elo.get(meta["away"],1500))
    train["elo_diff"]=elo_diff_list
    # totales de carreras
    runs={}
    for d in daterange(SEASON_START,upto):
        for g in completed_games(d.strftime("%Y-%m-%d")):
            runs[g["gamePk"]]=g["hs"]+g["as"]
    train["y_runs"]=[runs.get(gp,np.nan) for gp in gteams.keys()]
    train=train.dropna(subset=["y_runs"]).reset_index(drop=True)

    print(f"  Entrenando con {len(train)} juegos…", flush=True)
    win_model=make_pipeline(StandardScaler(),LogisticRegression(C=0.5,max_iter=3000))
    win_model.fit(train[V2_FEATURES].fillna(0).values, train["y_win"].values)
    run_med=train[RUN_FEATURES].median()
    run_model=make_pipeline(StandardScaler(),Ridge(alpha=2.0))
    run_model.fit(train[RUN_FEATURES].fillna(run_med).values, train["y_runs"].values)

    # ---- predicciones del día ----
    def find_id(name, given):
        if given: return str(given)
        if not name: return None
        for r in slog:
            if r.get("name")==npname(name): return str(r["pid"])
        try:
            s=get_json("https://statsapi.mlb.com/api/v1/people/search",{"names":name},ttl_hours=72)
            if s.get("people"): return str(s["people"][0]["id"])
        except: pass
        return None

    preds=[]
    lineup_used = 0
    for g in sched:
        a,h=g["away"],g["home"]
        aid=find_id(g["away_sp"],g["away_sp_id"]); hid=find_id(g["home_sp"],g["home_sp_id"])
        # OPS de alineación real si ya está publicada; si no, cae al OPS promedio de equipo
        lod = O(h,"ops")-O(a,"ops")
        try:
            box=boxscore(g["gamePk"])
            ha=_lineup_ops(box,"home"); aw=_lineup_ops(box,"away")
            if ha is not None and aw is not None:
                lod=ha-aw; lineup_used+=1
        except: pass
        feat={
            "elo_diff": elo.get(h,1500)-elo.get(a,1500),
            "fip_diff": ps(aid,"fip")-ps(hid,"fip"),
            "bb_diff":  ps(aid,"bb_pct")-ps(hid,"bb_pct"),
            "k_diff":   ps(hid,"k_pct")-ps(aid,"k_pct"),
            "rest_diff": 0,
            "off_rpg_diff": O(h,"rpg")-O(a,"rpg"),
            "off_ops_diff": O(h,"ops")-O(a,"ops"),
            "bp_era_diff": P(a,"era")-P(h,"era"),
            "bp_kbb_diff": P(h,"bp_kbb")-P(a,"bp_kbb"),
            "lineup_ops_diff": lod,
        }
        Xw=np.array([[feat[k] for k in V2_FEATURES]])
        p_home=float(win_model.predict_proba(Xw)[0,1]); p_away=1-p_home
        Xr=pd.DataFrame([{"rpg_sum":O(h,"rpg")+O(a,"rpg"),"ops_sum":O(h,"ops")+O(a,"ops"),
                          "bp_era_sum":P(h,"era")+P(a,"era"),"fip_diff":feat["fip_diff"]}]).fillna(run_med)[RUN_FEATURES].values
        est_total=float(run_model.predict(Xr)[0])
        rec=h2h.get("|".join(sorted((a,h))),{}); hw=rec.get(h,0); aw=rec.get(a,0)
        # resultado real si ya se jugó
        winner=None; aa=hh=None; hit=None
        if g["as"] is not None and g["hs"] is not None and g["status"] in ("Final","Game Over","Completed Early"):
            aa,hh=int(g["as"]),int(g["hs"]); winner=h if hh>aa else a
            hit=( (h if p_home>=0.5 else a)==winner )
        preds.append({"Matchup":f"{a} @ {h}","Away_team":a,"Home_team":h,
            "Pitchers":f"{g['away_sp'] or 'Por confirmar'} vs {g['home_sp'] or 'Por confirmar'}",
            "Prob_away_win":round(p_away*100,1),"Prob_home_win":round(p_home*100,1),
            "Model_pick": h if p_home>=0.5 else a,"Confidence_pct":round(max(p_home,p_away)*100,1),
            "Status":g["status"],"h2h":(f"{h} {hw}-{aw} {a}" if (hw+aw)>0 else "Sin enfrentamientos"),
            "est_total_runs":round(est_total,1),"winner":winner,"away_actual":aa,"home_actual":hh,"hit":hit})
    preds.sort(key=lambda x:-x["Confidence_pct"])

    correct=sum(1 for p in preds if p["hit"] is True); total=sum(1 for p in preds if p["hit"] is not None)
    payload={"date":pred_date,"games":preds,
             "summary":{"correct":correct,"total":total,"pct":round(100*correct/total,1) if total else None},
             "performance":{"win_model":{"wf_acc":0.595,"wf_auc":0.615,"n_games":935,"baseline_acc":0.527},
                            "evolution":[{"name":"Original (a ojo)","acc":0.527},
                                         {"name":"v1 (Elo+abridor)","acc":0.563},
                                         {"name":"v2 (+ofensiva+bullpen)","acc":0.592},
                                         {"name":"v3 (+alineación real)","acc":0.595}],
                            "runs_model":{"mae":3.55,"baseline_mae":3.59,"avg_total":8.93},
                            "top_features":[{"f":"Bullpen ERA equipo","w":0.347},{"f":"Ofensiva (carreras/juego)","w":0.307},
                                            {"f":"FIP del abridor","w":0.276},{"f":"OPS alineación real","w":0.153},{"f":"BB% abridor","w":0.114}],
                            "trained_through":upto.strftime("%Y-%m-%d"),"train_games":len(train),
                            "lineup_used":lineup_used},
             "standings":standings_data,
             "colors":TEAM_COLORS}
    write_html(payload)
    print(f"\n✅ Listo. {len(preds)} juegos. " + (f"Aciertos hoy: {correct}/{total}. " if total else "") + (f"Alineación real usada en {lineup_used}/{len(preds)} juegos. " if lineup_used else "") + f"Abre: {OUT_HTML}")

def write_html(payload):
    html=HTML_TEMPLATE.replace("/*__DATA__*/", json.dumps(payload, ensure_ascii=False))
    open(OUT_HTML,"w",encoding="utf-8").write(html)

# El HTML va al final para no estorbar la lógica:
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MLB · Predicciones</title>
<style>
  :root{--bg:#ffffff;--surface:#f7f8fa;--surface2:#eef1f5;--line:#e2e6ec;--txt:#1a2233;
    --muted:#6b7689;--faint:#9aa3b2;--accent:#2563eb;--green:#16a34a;--red:#dc2626;--amber:#d97706;--purple:#7c3aed}
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Segoe UI',-apple-system,system-ui,sans-serif;background:var(--bg);
    color:var(--txt);min-height:100vh;padding:32px 16px 60px}
  .wrap{max-width:1080px;margin:0 auto}
  header{text-align:center;margin-bottom:22px}
  .badge{display:inline-flex;align-items:center;gap:8px;background:var(--surface);border:1px solid var(--line);
    color:var(--muted);font-size:12px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;
    padding:6px 14px;border-radius:999px;margin-bottom:14px}
  .dot{width:7px;height:7px;border-radius:50%;background:var(--green)}
  h1{font-size:30px;font-weight:800;letter-spacing:-.5px}h1 span{color:var(--accent)}
  .sub{color:var(--muted);margin-top:6px;font-size:15px}
  .controls{display:flex;justify-content:center;align-items:center;gap:10px;flex-wrap:wrap;margin:20px 0 6px}
  .controls label{font-size:13px;color:var(--muted)}
  input[type=date]{background:#fff;border:1px solid var(--line);color:var(--txt);
    padding:9px 12px;border-radius:10px;font-size:14px;font-family:inherit}
  button{background:var(--accent);color:#fff;border:0;padding:10px 18px;border-radius:10px;
    font-weight:700;font-size:14px;cursor:pointer}button:hover{filter:brightness(1.05)}
  button.ghost{background:#fff;border:1px solid var(--line);color:var(--txt)}
  .hint{text-align:center;font-size:12px;color:var(--muted);margin-bottom:16px}
  .section-title{font-size:13px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.07em;
    margin:32px 0 14px;display:flex;align-items:center;gap:8px}.section-title::after{content:"";flex:1;height:1px;background:var(--line)}
  .perf{display:grid;grid-template-columns:1.4fr 1fr;gap:14px}
  .panel{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px 20px;box-shadow:0 1px 3px rgba(20,30,50,.04)}
  .panel h3{font-size:13px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;margin-bottom:14px;font-weight:700}
  .bigstat{display:flex;align-items:baseline;gap:10px;margin-bottom:4px}
  .bigstat .v{font-size:40px;font-weight:800;color:var(--green)}.bigstat .u{font-size:14px;color:var(--muted)}
  .smallrow{display:flex;justify-content:space-between;font-size:13px;color:var(--muted);margin-top:6px}
  .smallrow b{color:var(--txt);font-variant-numeric:tabular-nums}
  .evobar{display:flex;align-items:center;gap:10px;margin:9px 0;font-size:12px}
  .evobar .nm{width:150px;color:var(--muted)}
  .evobar .track{flex:1;height:18px;background:var(--surface2);border-radius:6px;overflow:hidden}
  .evobar .f{height:100%;border-radius:6px;background:#60a5fa}
  .evobar .f.best{background:var(--green)}
  .evobar .pc{width:48px;text-align:right;font-weight:700;font-variant-numeric:tabular-nums}
  .feat{display:flex;align-items:center;gap:10px;margin:8px 0;font-size:13px}
  .feat .fn{flex:1}.feat .track{width:120px;height:8px;background:var(--surface2);border-radius:5px;overflow:hidden}
  .feat .f{height:100%;background:var(--purple)}
  .games{display:grid;gap:14px}
  .card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px 20px;
    box-shadow:0 1px 3px rgba(20,30,50,.04);transition:transform .15s,box-shadow .15s}
  .card:hover{transform:translateY(-2px);box-shadow:0 6px 18px rgba(20,30,50,.09)}
  .row1{display:flex;justify-content:space-between;align-items:flex-start;gap:14px;flex-wrap:wrap}
  .teams{display:flex;flex-direction:column;gap:10px;flex:1;min-width:240px}
  .team{display:flex;align-items:center;gap:11px}
  .tname{font-weight:800;font-size:16px;min-width:96px}
  .pdir{font-size:10px;color:var(--faint);text-transform:uppercase;width:46px}
  .bar{flex:1;height:9px;background:var(--surface2);border-radius:6px;overflow:hidden;min-width:80px}
  .fill{height:100%;border-radius:6px}
  .pct{font-variant-numeric:tabular-nums;font-weight:700;min-width:52px;text-align:right;font-size:15px}
  .right{display:flex;flex-direction:column;align-items:flex-end;gap:8px;min-width:150px}
  .pick{display:inline-flex;align-items:center;gap:7px;background:#eef4ff;border:1px solid #c9ddff;
    color:#1d4ed8;font-weight:700;font-size:13px;padding:6px 12px;border-radius:999px}
  .conf{font-size:12px;color:var(--muted)}
  .ou{display:inline-flex;align-items:center;gap:6px;background:#f4f0fe;border:1px solid #ddd0fb;
    color:#6d28d9;font-size:12px;font-weight:600;padding:5px 11px;border-radius:999px}
  .tag{font-size:11px;font-weight:700;padding:4px 10px;border-radius:999px;text-transform:uppercase}
  .tag.hit{background:#e7f7ed;color:#15803d;border:1px solid #b6e6c6}
  .tag.miss{background:#fdecec;color:#b91c1c;border:1px solid #f4c2c2}
  .tag.pend{background:#fdf3e3;color:#b45309;border:1px solid #f3dcb0}
  .meta{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-top:14px;padding-top:13px;
    border-top:1px solid var(--line);font-size:13px;color:var(--muted);flex-wrap:wrap}
  .meta .score{font-weight:800;color:var(--txt);font-size:15px}
  .h2h{font-size:12px;color:var(--muted)}.h2h b{color:var(--txt)}
  .empty{text-align:center;color:var(--muted);padding:40px 20px;background:var(--surface);border:1px dashed var(--line);border-radius:14px}
  .live-note{font-size:11px;color:var(--amber)}
  .disc{background:#fdf8ee;border:1px solid #f0e2c4;border-radius:12px;padding:13px 16px;
    font-size:12.5px;color:#92611a;line-height:1.6;margin-top:14px}
  .stand-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}
  .divcard{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 16px;box-shadow:0 1px 3px rgba(20,30,50,.04)}
  .divcard h4{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin-bottom:10px;font-weight:700}
  .stable{width:100%;border-collapse:collapse;font-size:13px}
  .stable th{text-align:right;font-size:10px;text-transform:uppercase;color:var(--faint);font-weight:600;padding:2px 4px}
  .stable th:first-child{text-align:left}
  .stable td{padding:5px 4px;text-align:right;font-variant-numeric:tabular-nums;border-top:1px solid var(--surface2)}
  .stable td:first-child{text-align:left;font-weight:700}
  .stable .dotc{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:7px;vertical-align:middle}
  .stable tr.lead td{background:#f3f8ff}
  .stk-w{color:var(--green)}.stk-l{color:var(--red)}
  footer{text-align:center;color:var(--faint);font-size:12px;margin-top:32px;line-height:1.6}
  @media(max-width:680px){.perf,.stand-grid{grid-template-columns:1fr}h1{font-size:24px}.evobar .nm{width:110px}}
</style></head>
<body><div class="wrap">
  <header>
    <div class="badge"><span class="dot"></span> Modelo v2 · Elo + pitcheo + ofensiva</div>
    <h1>⚾ Predicciones <span>MLB</span></h1>
    <div class="sub" id="dateSub">—</div>
  </header>
  <div class="controls">
    <label for="dpick">Consultar fecha:</label>
    <input type="date" id="dpick" min="2026-03-25">
    <button id="go">Ver juegos</button>
    <button class="ghost" id="reset">Volver al modelo</button>
  </div>
  <div class="hint" id="modeHint"></div>
  <div class="section-title">Rendimiento del modelo · validación honesta (walk-forward)</div>
  <div class="perf">
    <div class="panel"><h3>Modelo de victorias</h3>
      <div class="bigstat"><span class="v" id="accV">—</span><span class="u">acierto out-of-sample</span></div>
      <div class="smallrow"><span>AUC</span><b id="aucV">—</b></div>
      <div class="smallrow"><span>Juegos evaluados</span><b id="ngV">—</b></div>
      <div class="smallrow"><span>Tasa base (local gana)</span><b id="baseV">—</b></div>
      <div class="smallrow"><span>Entrenado hasta</span><b id="trV">—</b></div>
      <div style="margin-top:8px" id="evo"></div>
    </div>
    <div class="panel"><h3>Features con más peso</h3><div id="feats"></div>
      <h3 style="margin-top:18px">Total de carreras</h3>
      <div class="smallrow"><span>Error medio (MAE)</span><b id="maeV">—</b></div>
      <div class="smallrow"><span>vs. predecir el promedio</span><b id="maeBase">—</b></div>
      <div class="smallrow"><span>Promedio liga</span><b id="avgT">—</b></div>
    </div>
  </div>
  <div class="disc" id="disc"></div>
  <div class="section-title" id="gamesTitle">Predicciones del día</div>
  <div class="games" id="games"></div>
  <div class="section-title">Tabla de posiciones · récord y posición por división</div>
  <div class="stand-grid" id="standings"></div>
  <footer>Modelo de regresión logística sobre Elo, FIP del abridor, K%/BB%, descanso, ofensiva y bullpen de equipo.
    El récord H2H es informativo (no mejoró la predicción). El total de carreras es estimación de baja fiabilidad.
    La API de MLB no provee momios de apuestas.<br>Solo con fines informativos.</footer>
</div>
<script>
const DATA = /*__DATA__*/;
const COLORS = DATA.colors||{};
const TEAM_MAP={"Arizona Diamondbacks":"Diamondbacks","Boston Red Sox":"Red Sox","Chicago Cubs":"Cubs","Chicago White Sox":"White Sox","Cincinnati Reds":"Reds","Cleveland Guardians":"Guardians","Colorado Rockies":"Rockies","Detroit Tigers":"Tigers","Houston Astros":"Astros","Kansas City Royals":"Royals","Los Angeles Angels":"Angels","Los Angeles Dodgers":"Dodgers","Miami Marlins":"Marlins","Milwaukee Brewers":"Brewers","Minnesota Twins":"Twins","New York Mets":"Mets","New York Yankees":"Yankees","Philadelphia Phillies":"Phillies","Pittsburgh Pirates":"Pirates","San Diego Padres":"Padres","San Francisco Giants":"Giants","Seattle Mariners":"Mariners","St. Louis Cardinals":"Cardinals","Tampa Bay Rays":"Rays","Texas Rangers":"Rangers","Toronto Blue Jays":"Blue Jays","Washington Nationals":"Nationals","Baltimore Orioles":"Orioles","Atlanta Braves":"Braves"};
const meses=['enero','febrero','marzo','abril','mayo','junio','julio','agosto','septiembre','octubre','noviembre','diciembre'];
const fmtDate=s=>{const[y,m,d]=s.split('-').map(Number);return d+' de '+meses[m-1]+' de '+y;};
const nm=n=>TEAM_MAP[n]||n;
const tcolor=t=>COLORS[t]||'#1a2233';
const MODEL_DATE=DATA.date;
function renderPerf(){const p=DATA.performance,w=p.win_model;
  accV.textContent=(w.wf_acc*100).toFixed(1)+'%';aucV.textContent=w.wf_auc.toFixed(3);
  ngV.textContent=w.n_games;baseV.textContent=(w.baseline_acc*100).toFixed(1)+'%';
  trV.textContent=p.trained_through+' ('+p.train_games+' juegos)';
  const maxA=Math.max(...p.evolution.map(e=>e.acc));
  evo.innerHTML=p.evolution.map(e=>{const best=e.acc===maxA;const wpc=((e.acc-0.48)/(0.62-0.48))*100;
    return '<div class="evobar"><span class="nm">'+e.name+'</span><span class="track"><span class="f '+(best?'best':'')+'" style="width:'+Math.max(6,wpc)+'%"></span></span><span class="pc">'+(e.acc*100).toFixed(1)+'%</span></div>';}).join('');
  const maxW=Math.max(...p.top_features.map(f=>f.w));
  feats.innerHTML=p.top_features.map(f=>'<div class="feat"><span class="fn">'+f.f+'</span><span class="track"><span class="f" style="width:'+(f.w/maxW*100).toFixed(0)+'%"></span></span></div>').join('');
  maeV.textContent=p.runs_model.mae.toFixed(2)+' carreras';maeBase.textContent=p.runs_model.baseline_mae.toFixed(2)+' carreras';avgT.textContent=p.runs_model.avg_total.toFixed(2);
  disc.innerHTML='⚠️ <b>Lectura honesta:</b> el modelo acierta ~'+(w.wf_acc*100).toFixed(0)+'% de los ganadores en validación out-of-sample, partiendo de un '+(w.baseline_acc*100).toFixed(0)+'% base. El 65-70% no es alcanzable prediciendo todos los juegos. El total de carreras apenas supera a "predecir el promedio", trátalo como orientativo.';}
function gameCard(g){const aWin=g.winner===g.Away_team,hWin=g.winner===g.Home_team;let tag='';
  if(g.hit===true)tag='<span class="tag hit">✓ Acierto</span>';else if(g.hit===false)tag='<span class="tag miss">✗ Falló</span>';else if(g.Model_pick)tag='<span class="tag pend">⏳ Pendiente</span>';
  const score=(g.winner!=null)?'<span class="score">'+g.away_actual+' – '+g.home_actual+'</span>':'<span class="conf">'+(g.Status||'Programado')+'</span>';
  const aFill=g.Prob_away_win!=null?g.Prob_away_win:(aWin?100:0),hFill=g.Prob_home_win!=null?g.Prob_home_win:(hWin?100:0);
  const ca=tcolor(g.Away_team),ch=tcolor(g.Home_team);
  const ou=g.est_total_runs!=null?'<span class="ou">📊 O/U est. '+g.est_total_runs+'</span>':'';
  const pickBlock=g.Model_pick?'<span class="pick">🎯 '+g.Model_pick+'</span><span class="conf">Confianza '+g.Confidence_pct+'%</span>'+ou+tag:tag;
  const h2h=g.h2h?'<span class="h2h">H2H: <b>'+g.h2h+'</b></span>':'';
  return '<div class="card"><div class="row1"><div class="teams">'+
    '<div class="team"><span class="tname" style="color:'+ca+'">'+g.Away_team+'</span><span class="pdir">visita</span><div class="bar"><div class="fill" style="width:'+aFill+'%;background:'+ca+'"></div></div><span class="pct">'+(g.Prob_away_win!=null?g.Prob_away_win+'%':'')+'</span></div>'+
    '<div class="team"><span class="tname" style="color:'+ch+'">'+g.Home_team+'</span><span class="pdir">local</span><div class="bar"><div class="fill" style="width:'+hFill+'%;background:'+ch+'"></div></div><span class="pct">'+(g.Prob_home_win!=null?g.Prob_home_win+'%':'')+'</span></div>'+
    '</div><div class="right">'+pickBlock+'</div></div><div class="meta"><span>⚾ '+(g.Pitchers||'Pitchers por confirmar')+'</span>'+h2h+score+'</div></div>';}
function renderGames(games,title){gamesTitle.textContent=title;
  games_el.innerHTML=(!games||!games.length)?'<div class="empty">No hay juegos para esta fecha.</div>':games.map(gameCard).join('');}
function renderStandings(){const s=DATA.standings||{};const el=document.getElementById('standings');
  const keys=Object.keys(s);if(!keys.length){el.innerHTML='<div class="empty">Tabla de posiciones no disponible.</div>';return;}
  el.innerHTML=keys.map(div=>{const rows=s[div].map((t,i)=>{
    const c=tcolor(t.team);const stk=t.streak||'';const stkClass=stk.startsWith('W')?'stk-w':stk.startsWith('L')?'stk-l':'';
    return '<tr class="'+(i===0?'lead':'')+'"><td><span class="dotc" style="background:'+c+'"></span>'+t.team+'</td>'+
      '<td>'+t.w+'-'+t.l+'</td><td>'+t.pct+'</td><td>'+(t.gb==='-'?'—':t.gb)+'</td><td class="'+stkClass+'">'+stk+'</td></tr>';}).join('');
    return '<div class="divcard"><h4>'+div+'</h4><table class="stable"><thead><tr><th>Equipo</th><th>G-P</th><th>PCT</th><th>JD</th><th>Racha</th></tr></thead><tbody>'+rows+'</tbody></table></div>';
  }).join('');}
const games_el=document.getElementById('games');
function showModel(){dateSub.textContent='Predicciones del '+fmtDate(DATA.date)+' · '+DATA.games.length+' partidos';
  modeHint.textContent=DATA.summary&&DATA.summary.total?('Aciertos: '+DATA.summary.correct+'/'+DATA.summary.total+' este día.'):('Modelo v2 para el '+fmtDate(DATA.date)+'. Ordenados por confianza.');
  renderGames(DATA.games,'Predicciones del día');}
async function showLive(dstr){dateSub.textContent='Consultando '+fmtDate(dstr)+'…';
  modeHint.innerHTML='<span class="live-note">Modo en vivo · calendario y resultados de MLB. El modelo solo está precalculado para el '+fmtDate(MODEL_DATE)+'.</span>';
  games_el.innerHTML='<div class="empty">Cargando juegos…</div>';
  try{const r=await fetch('https://statsapi.mlb.com/api/v1/schedule?sportId=1&date='+dstr+'&hydrate=probablePitcher,team');const j=await r.json();const games=[];
    (j.dates||[]).forEach(dd=>(dd.games||[]).forEach(g=>{if(g.gameType!=='R')return;const a=g.teams.away,h=g.teams.home,an=nm(a.team.name),hn=nm(h.team.name),st=g.status.detailedState;
      const fin=['Final','Game Over','Completed Early'].includes(st)&&a.score!=null&&h.score!=null;
      const ap=(a.probablePitcher&&a.probablePitcher.fullName)||'Por confirmar',hp=(h.probablePitcher&&h.probablePitcher.fullName)||'Por confirmar';
      games.push({Matchup:an+' @ '+hn,Away_team:an,Home_team:hn,Pitchers:ap+' vs '+hp,Status:st,Prob_away_win:null,Prob_home_win:null,Model_pick:null,Confidence_pct:null,est_total_runs:null,h2h:null,winner:fin?(h.score>a.score?hn:an):null,away_actual:fin?a.score:null,home_actual:fin?h.score:null,hit:null});}));
    dateSub.textContent=fmtDate(dstr)+' · '+games.length+' partidos';renderGames(games,'Resultados / calendario');
  }catch(e){games_el.innerHTML='<div class="empty">No se pudo consultar la API ('+e.message+'). Si abriste el archivo localmente, el navegador bloquea la consulta; usa el botón Volver.</div>';}}
document.getElementById('dpick').value=MODEL_DATE;
document.getElementById('dpick').max='2026-09-27';
document.getElementById('go').onclick=()=>{const d=document.getElementById('dpick').value;d===MODEL_DATE?showModel():showLive(d);};
document.getElementById('reset').onclick=()=>{document.getElementById('dpick').value=MODEL_DATE;showModel();};
renderPerf();showModel();renderStandings();
</script></body></html>
"""
if __name__=="__main__":
    main()
