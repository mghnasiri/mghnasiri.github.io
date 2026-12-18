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
V={}
D4='gameDate<="2025-12-10 23:59:59" and gameDate>="2025-12-01" and gameTypeId=2'
D5='gameDate<="2025-12-30 23:59:59" and gameDate>="2025-12-01" and gameTypeId=2'
D6='gameDate<="2026-05-30 23:59:59" and gameDate>="2026-05-01" and gameTypeId=3'
D7='gameDate<="2026-08-30 23:59:59" and gameDate>="2026-08-01" and gameTypeId=2'
s_toi2=S(("timeOnIce","DESC"),("playerId","ASC"))
s_toi3=S(("timeOnIce","DESC"),("gamesPlayed","ASC"),("playerId","ASC"))
s_g2=S(("wins","DESC"),("savePct","DESC"),("playerId","ASC"))
s_g3=S(("wins","DESC"),("savePct","DESC"),("gamesPlayed","ASC"),("playerId","ASC"))
for lim in (50,100,1000,-1,10000): V[f"D4_lim{lim}"]=u("skater/summary",s_pts,D4,limit=lim)
V["D4_nofact"]=u("skater/summary",s_pts,D4,fact=None)
V["D4_pid_sort"]=u("skater/summary",s_pid,D4)
V["D5_lim-1"]=u("skater/summary",s_pts,D5,limit=-1)
V["D5_lim10000"]=u("skater/summary",s_pts,D5,limit=10000)
V["D6_po"]=u("skater/summary",s_pts,D6,limit=10000)
V["D7_aug"]=u("skater/summary",s_pts,D7,limit=10000)
V["toi_s2"]=u("skater/timeonice",s_toi2,D4)
V["toi_s3"]=u("skater/timeonice",s_toi3,D4)
V["toi_pts"]=u("skater/timeonice",s_pts,D4)
V["g_s2"]=u("goalie/summary",s_g2,D4)
V["g_s3"]=u("goalie/summary",s_g3,D4)
V["g_pts"]=u("goalie/summary",s_pts,D4)
V["start10000"]=u("skater/summary",s_pts,SEAS,limit=100).replace("start=0","start=10000")
for n,x in V.items():
    try:
        r=urllib.request.urlopen(urllib.request.Request(x,headers={"User-Agent":"Mozilla/5.0"}),timeout=60)
        d=json.loads(r.read().decode())
        print(n,r.status,"rows",len(d["data"]),"total",d.get("total"),json.dumps(d["data"][:1])[:250])
    except urllib.error.HTTPError as e: print(n,e.code,e.read()[:200])
    except Exception as e: print(n,"EXC",e)
