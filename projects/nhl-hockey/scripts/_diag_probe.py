import urllib.request, urllib.parse, urllib.error, json
B="https://api.nhle.com/stats/rest/en"
def q(s): return urllib.parse.quote(s)
def S(*ps): return json.dumps([{"property":p,"direction":d} for p,d in ps],separators=(",",":"))
D='gameDate<="2025-12-10 23:59:59" and gameDate>="2025-12-01"'
D2='gameDate<="2025-12-10" and gameDate>="2025-12-01"'
D3='gameTypeId=2 and gameDate<="2025-12-10 23:59:59" and gameDate>="2025-12-01"'
SEAS='gameTypeId=2 and seasonId<=20252026 and seasonId>=20252026'
s_pts=S(("points","DESC"),("gamesPlayed","ASC"),("playerId","ASC"))
s_pts2=S(("points","DESC"),("goals","DESC"),("assists","DESC"),("playerId","ASC"))
s_pid=S(("playerId","ASC"))
s_toi=S(("timeOnIce","DESC"),("playerId","ASC"))
s_g=S(("wins","DESC"),("savePct","DESC"),("playerId","ASC"))
fe='gamesPlayed>=1'
def u(rep,sort,exp,limit=50,fact=fe,game="true"):
    x=f"{B}/{rep}?isAggregate=false&isGame={game}&sort={q(sort)}&start=0&limit={limit}"
    if fact: x+=f"&factCayenneExp={q(fact)}"
    return x+f"&cayenneExp={q(exp)}"
V={
 "pts_D": u("skater/summary",s_pts,D),
 "pts2_D": u("skater/summary",s_pts2,D),
 "pid_D": u("skater/summary",s_pid,D),
 "pts_D2": u("skater/summary",s_pts,D2),
 "pts_D3": u("skater/summary",s_pts,D3),
 "pts_D_nofact": u("skater/summary",s_pts,D,fact=None),
 "pts_D_lim100": u("skater/summary",s_pts,D,limit=100),
 "pts_D_lim-1": u("skater/summary",s_pts,D,limit=-1),
 "pts_D_lim1000": u("skater/summary",s_pts,D,limit=1000),
 "pts_SEAS_game": u("skater/summary",s_pts,SEAS),
 "pts_SEAS_agg": u("skater/summary",s_pts,SEAS,game="false"),
 "toi_D": u("skater/timeonice",s_toi,D),
 "toi_D_pts": u("skater/timeonice",s_pts,D),
 "g_D": u("goalie/summary",s_g,D),
 "g_D_pid": u("goalie/summary",s_pid,D),
}
for n,x in V.items():
    try:
        r=urllib.request.urlopen(urllib.request.Request(x,headers={"User-Agent":"Mozilla/5.0"}),timeout=60)
        d=json.loads(r.read().decode())
        print(n,r.status,"rows",len(d["data"]),"total",d.get("total"),json.dumps(d["data"][:1])[:250])
    except urllib.error.HTTPError as e: print(n,e.code,e.read()[:200])
    except Exception as e: print(n,"EXC",e)
