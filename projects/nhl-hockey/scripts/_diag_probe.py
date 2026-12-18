import urllib.request, urllib.parse, urllib.error, json
B="https://api.nhle.com/stats/rest/en"
def q(s): return urllib.parse.quote(s)
V={
 "noexp_game": f"{B}/skater/summary?isAggregate=false&isGame=true&start=0&limit=5",
 "noexp_season": f"{B}/skater/summary?isAggregate=false&isGame=false&start=0&limit=5",
 "plain": f"{B}/skater/summary?limit=5",
 "plain_exp_season": f"{B}/skater/summary?limit=5&cayenneExp={q('seasonId=20252026')}",
 "plain_exp_season_gt": f"{B}/skater/summary?limit=5&cayenneExp={q('seasonId=20252026 and gameTypeId=2')}",
 "exp_gametype": f"{B}/skater/summary?isAggregate=false&isGame=true&limit=5&cayenneExp={q('gameTypeId=2')}",
 "exp_gameid": f"{B}/skater/summary?isAggregate=false&isGame=true&limit=50&cayenneExp={q('gameId=2025020500')}",
 "exp_player": f"{B}/skater/summary?isAggregate=false&isGame=true&limit=5&cayenneExp={q('playerId=8478402 and seasonId=20252026')}",
 "factCayenne": f"{B}/skater/summary?isAggregate=false&isGame=true&limit=5&factCayenneExp={q('gamesPlayed>=1')}&cayenneExp={q('gameDate<=\"2025-12-10\" and gameDate>=\"2025-12-01\"')}",
 "date_sort": f"{B}/skater/summary?isAggregate=false&isGame=true&sort={q('[{\"property\":\"points\",\"direction\":\"DESC\"}]')}&start=0&limit=5&factCayenneExp={q('gamesPlayed>=1')}&cayenneExp={q('gameDate<=\"2025-12-10 23:59:59\" and gameDate>=\"2025-12-01\" and gameTypeId=2')}",
 "fr_lang": f"https://api.nhle.com/stats/rest/fr/skater/summary?isAggregate=false&isGame=true&limit=5&cayenneExp={q('seasonId=20252026')}",
 "season_cfg": "https://api.nhle.com/stats/rest/en/season?limit=2",
 "web_score": "https://api-web.nhle.com/v1/score/2026-12-17",
 "web_box": "https://api-web.nhle.com/v1/gamecenter/2025020500/boxscore",
}
for n,u in V.items():
    try:
        r=urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"Mozilla/5.0"}),timeout=60)
        b=r.read().decode(); d=json.loads(b)
        if isinstance(d,dict) and "data" in d: print(n,r.status,"rows",len(d["data"]),"total",d.get("total"), json.dumps(d["data"][:1])[:300])
        else: print(n,r.status,b[:300])
    except urllib.error.HTTPError as e: print(n,e.code,e.read()[:300])
    except Exception as e: print(n,"EXC",e)
