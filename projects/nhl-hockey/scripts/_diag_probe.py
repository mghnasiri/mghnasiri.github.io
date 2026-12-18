import urllib.request, urllib.parse, urllib.error, json, time
B="https://api.nhle.com/stats/rest/en"
def q(s): return urllib.parse.quote(s)
def S(*ps): return json.dumps([{"property":p,"direction":d} for p,d in ps],separators=(",",":"))
def u(rep,sort,exp,limit=100,start=0):
    return f"{B}/{rep}?isAggregate=false&isGame=true&sort={q(sort)}&start={start}&limit={limit}&cayenneExp={q(exp)}"
def get(x):
    r=urllib.request.urlopen(urllib.request.Request(x,headers={"User-Agent":"Mozilla/5.0"}),timeout=60)
    return json.loads(r.read().decode())
def W(a,b,t=2): return f'gameDate<="{b} 23:59:59" and gameDate>="{a}" and gameTypeId={t}'
pg=S(("playerId","ASC"),("gameId","ASC"))
gp=S(("gameId","ASC"),("playerId","ASC"))
V={
 "sk_pg": u("skater/summary",pg,W("2025-12-01","2025-12-10")),
 "sk_gp": u("skater/summary",gp,W("2025-12-01","2025-12-10")),
 "toi_pg": u("skater/timeonice",pg,W("2025-12-01","2025-12-10")),
 "g_pg": u("goalie/summary",pg,W("2025-12-01","2025-12-10")),
 "lim200": u("skater/summary",pg,W("2025-12-01","2025-12-10"),limit=200),
 "lim101": u("skater/summary",pg,W("2025-12-01","2025-12-10"),limit=101),
 "aug": u("skater/summary",pg,W("2026-08-01","2026-08-30")),
 "po": u("skater/summary",pg,W("2026-05-01","2026-05-30",3)),
 "cur": u("skater/summary",pg,W("2026-12-01","2026-12-17")),
}
for n,x in V.items():
    try:
        d=get(x); print(n,"200 rows",len(d["data"]),"total",d.get("total"))
    except urllib.error.HTTPError as e: print(n,e.code,e.read()[:200])
    except Exception as e: print(n,"EXC",e)
# full paginated pull of a 30-day window, check completeness
for rep in ("skater/summary","skater/timeonice","goalie/summary"):
    t=time.time(); rows=[]; start=0
    try:
        while True:
            d=get(u(rep,pg,W("2025-11-01","2025-11-30"),start=start))
            rows+=d["data"]; start+=100
            if start>=d["total"] or not d["data"]: break
        keys={(r["playerId"],r["gameId"]) for r in rows}
        print("FULL",rep,"rows",len(rows),"unique",len(keys),"total",d["total"],"secs",round(time.time()-t,1),"calls",start//100)
    except urllib.error.HTTPError as e: print("FULL",rep,e.code,e.read()[:200],"at",start)
